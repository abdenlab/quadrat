"""Tests for the signal sources and the dense reader over them.

The contract is that a window's answer is a function of the window
alone: the same sites and the same totals whether it is read among a
few windows or among a contig's worth, as sites or as totals, before
or after the source has crossed into a loader worker, and through
whichever reader asks. So the assertions here are of two kinds: an
array built independently of the code under test, and the bytes of one
read against the bytes of another.

A source with a live handle is the failure a worker provokes, so the
round-trip tests read first and pickle afterwards, as
``tests/test_stores.py`` does for the readers it holds.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import dataclasses
import os
import pathlib
import pickle
import warnings

import figwig
import numpy
import polars
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from quadrat import cache, dynamic, sources, stores, tables
from tests import (
    DELTA_ROWS,
    FILE_BACKED,
    NOT_A_TRACK,
    SPANS,
    TWO_CONTIGS,
    UNREADABLE_IDS,
    UNREADABLE_RECORDS,
    bigwig_bases,
    bigwig_rows,
    builders,
    coverage,
    track_rows,
    window_frame,
)

# Two channels over two contigs, with chr2 absent from channel 1, which
# is the contig-missing-from-a-channel case every reader has to answer
# as zeros rather than as an error.
CHANNEL_0 = [("chr1", 10, 1.0), ("chr1", 12, 3.0), ("chr2", 5, 2.0)]


CHANNEL_1 = [("chr1", 11, 5.0)]


# Rows sitting exactly on a window's bounds. The span is half-open, so
# the row at the start is read and the row at the end is not, and no
# row in the corpus above touches an edge of any window the suite asks
# for -- which leaves both comparisons in `TrackStore.window` free to
# move a base in either direction unnoticed.
EDGE_ROWS = [("chr1", 8, 11.0), ("chr1", 12, 3.0), ("chr1", 16, 13.0)]


# One position recorded twice, which the format does not promise and
# nothing rejects. Every reader of a track has to answer the same total
# for it.
DUPLICATE_ROWS = [("chr1", 10, 1.0), ("chr1", 10, 4.0), ("chr1", 12, 3.0)]


# Intervals a bigWig holds: a run of several bases, a single base, and
# one base on the second contig. Values are exact in ``float32``.
BIGWIG_ROWS = [("chr1", 5, 9, 2.5), ("chr1", 12, 13, 0.75), ("chr2", 3, 4, 1.0)]


# Intervals whose values are not exact in ``float32`` and do not add to
# the same number in ``float32`` as in ``float64``, a NaN interval,
# which reads as zero, and a run ending on chr1's last base.
FRACTIONAL_BIGWIG_ROWS = [
    ("chr1", 5, 9, 0.1),
    ("chr1", 12, 13, 1 / 3),
    ("chr1", 20, 60, 16777216.5),
    ("chr1", 100, 104, float("nan")),
    ("chr1", 990, 1000, 0.7),
    ("chr2", 3, 4, 1.0),
]


# The sites a caller's own source holds in memory, two channels of
# them, as ``{contig: {(channel, position): value}}``: positions on a
# window's first base and on its end, and a contig with one channel.
# Sites over a few windows, offsets and channels, many sharing a base
# and a channel, with values whose float32 sum depends on their order.
SITES = st.lists(
    st.tuples(
        st.integers(0, 3),
        st.integers(0, 9),
        st.integers(0, 2),
        st.sampled_from([0.5, 1.0, 1e8, -3.0, 16777216.0]),
    ),
    max_size=40,
)


OWN_SITES = {
    "chr1": {(0, 8): 1.5, (0, 12): 0.25, (1, 8): 4.0, (1, 29): 0.1, (1, 30): 9.0},
    "chr2": {(1, 3): 2.0},
}


# How many windows are read beside the ones a test compares, on their
# contig, so that a `TrackSource` reads the contig whole.
FILLER_READS = sources.FILTERED_READS + 1


@pytest.fixture(scope="module")
def corpus(corpus_factory):
    return corpus_factory("sources", TWO_CONTIGS, tracks=[CHANNEL_0, CHANNEL_1])


@pytest.fixture
def store(corpus):
    return sources.TrackStore(corpus.tracks)


@pytest.fixture(scope="module")
def bigwig(tmp_path_factory):
    return builders.write_bigwig(
        tmp_path_factory.mktemp("sources-bigwig") / "signal.bw",
        TWO_CONTIGS,
        BIGWIG_ROWS,
    )


@pytest.fixture(scope="module")
def fractional_bigwig(tmp_path_factory):
    return builders.write_bigwig(
        tmp_path_factory.mktemp("sources-fractional") / "signal.bw",
        TWO_CONTIGS,
        FRACTIONAL_BIGWIG_ROWS,
    )


@pytest.fixture(scope="module")
def edge_store(corpus_factory):
    corpus = corpus_factory("sources-edges", TWO_CONTIGS, tracks=[EDGE_ROWS])
    return sources.TrackStore(corpus.tracks)


@pytest.fixture(scope="module")
def duplicate_store(corpus_factory):
    corpus = corpus_factory("sources-duplicates", TWO_CONTIGS, tracks=[DUPLICATE_ROWS])
    return sources.TrackStore(corpus.tracks)


@pytest.fixture(scope="module")
def deltas(delta_track):
    """`tests.DELTA_ROWS` as a one-channel coverage track at a scale of one."""

    return delta_track()


@pytest.fixture(scope="module")
def read_tracks(tmp_path_factory):
    """Tracks on chr1 whose values are fractional, with the windows that probe each.

    ``{name: (track, windows, first, last)}``, the windows as ``(start,
    end)`` and the rows lying on ``[first, last]``:
    ``"counts"``, positions recorded several times over;
    ``"coverage"``, deltas at a scale that is no power of two; and
    ``"checkpointed"``, more deltas than two row groups hold, so a
    window read by a filter starts from a checkpoint, with windows on
    each side of the rows a checkpoint is taken at.
    """

    root = tmp_path_factory.mktemp("sources-reads")
    rng = numpy.random.default_rng(40)
    shapes = {
        "counts": (3_000, 100, 5_000, None),
        "coverage": (400, 100, 4_000, 1 / 3),
        "checkpointed": (2 * tables.ROW_GROUP_SIZE + 500, 1_000, 60_000, 0.1),
    }
    built = {}
    for name, (n_rows, first, last, scale) in shapes.items():
        positions = numpy.sort(rng.integers(first, last, n_rows))
        positions[0], positions[-1] = first, last
        values = rng.normal(size=n_rows)
        rows = [
            ("chr1", int(pos), float(value)) for pos, value in zip(positions, values)
        ]
        path = str(root / (name + ".track.parquet"))
        if scale is None:
            builders.write_track(path, rows)
        else:
            builders.write_track(path, rows, signal="coverage_deltas", scale=scale)
        marks = [int(pos) for pos in positions[:: tables.ROW_GROUP_SIZE][1:]]
        windows = probes(first, last) + [(mark - 9, mark + 9) for mark in marks]
        built[name] = (path, windows, first, last)
    return built


def probes(first, last):
    """Return windows around a contig's rows, which lie on ``[first, last]``.

    Before the first row, across it, inside, across the last and past
    it; one that starts before the contig does; and those that hold
    nothing: one ending where it starts, one ending before it, and one
    wholly before the contig.
    """

    middle = (first + last) // 2
    return [
        (-50, -10),
        (-5, first + 3),
        (first - 20, first),
        (first - 3, first + 40),
        (first, first + 1),
        (middle, middle + 64),
        (middle + 10, middle + 11),
        (last - 30, last + 25),
        (last, last + 1),
        (last + 1, last + 50),
        (middle, middle),
        (middle + 5, middle - 5),
        (0, 0),
    ]


def fillers(first, last, seed=0):
    """Return `FILLER_READS` seeded windows over a contig's rows, as ``(start, end)``."""

    rng = numpy.random.default_rng(seed)
    starts = rng.integers(first - 100, last + 100, FILLER_READS)
    return [
        (int(start), int(start + width))
        for start, width in zip(starts, rng.integers(0, 80, FILLER_READS))
    ]


def read_windows(source, windows, chrom="chr1", totals=False):
    """Return what ``source`` answers for ``(start, end)`` windows on one contig.

    ``(parts, totals)`` as `SignalSource.read` answers them, or the
    array `SignalSource.totals` answers where ``totals``.
    """

    chroms = numpy.array([chrom] * len(windows))
    starts = numpy.array([start for start, _ in windows], dtype=numpy.int64)
    ends = numpy.array([end for _, end in windows], dtype=numpy.int64)
    if totals:
        return source.totals(chroms, starts, ends)
    return source.read(chroms, starts, ends)


def site_bytes(read, n_windows=None, shift=0):
    """Return a read as bytes that are equal exactly when two reads answer the same.

    The sites of every part together, sorted by window and then by
    offset, the sort stable so sites on one base keep their order; and
    the totals. ``n_windows`` keeps the windows before it alone, which
    is how the windows of a short read are picked out of a longer one
    that began with them, and ``shift`` is added to every window, which
    is how a read of one window is placed among others.
    """

    parts, totals = read
    columns = [
        numpy.concatenate([part[column] for part in parts])
        if parts
        else numpy.zeros(0, dtype=dtype)
        for column, dtype in enumerate(sources.SITE_DTYPES)
    ]
    for column, dtype in zip(columns, sources.SITE_DTYPES):
        assert column.dtype == dtype
    index, pos, val, chan = columns
    index = index + shift
    if n_windows is not None:
        kept = index < n_windows
        index, pos, val, chan = index[kept], pos[kept], val[kept], chan[kept]
        totals = totals[:n_windows]
    order = numpy.lexsort((pos, index))
    assert totals.dtype == numpy.float64
    return tuple(column[order].tobytes() for column in (index, pos, val, chan)) + (
        totals.tobytes(),
    )


def few_and_many(source, windows, first, last):
    """Return the bytes of ``windows`` read as few and read among a contig's worth.

    Three answers, as `site_bytes` states them: the windows in one
    read; each in a read of its own, put together; and the windows as
    the first of a read of more than `sources.FILTERED_READS`.
    """

    assert len(windows) <= sources.FILTERED_READS
    together = site_bytes(read_windows(source, windows))
    alone = [read_windows(source, [window]) for window in windows]
    apart = site_bytes(
        (
            [
                (index + row, pos, val, chan)
                for row, (parts, _) in enumerate(alone)
                for index, pos, val, chan in parts
            ],
            numpy.concatenate([totals for _, totals in alone]),
        )
    )
    among = site_bytes(
        read_windows(source, windows + fillers(first, last)), n_windows=len(windows)
    )
    return together, apart, among


def dense(rows, start, end):
    """Return the dense ``chr1`` row one channel's ``(chrom, pos, value)`` rows imply."""

    out = numpy.zeros(end - start, dtype=numpy.float32)
    for chrom, pos, value in rows:
        if chrom == "chr1" and start <= pos < end:
            out[pos - start] = value
    return out


class OwnSource(sources.SignalSource):
    """A caller's own source: sites held in memory, read by walking them.

    Answers nothing but ``n_channels`` and `read`, the two a subclass
    must, so everything else it does is `sources.SignalSource`'s
    default.
    """

    def __init__(self, held, n_channels):
        self.held = held
        self.channels = n_channels

    @property
    def n_channels(self):
        return self.channels

    def read(self, chroms, starts, ends, *, threads=1):
        index_dtype, pos_dtype, val_dtype, chan_dtype = sources.SITE_DTYPES
        totals = numpy.zeros((len(starts), self.channels), dtype=numpy.float64)
        sites = []
        for row, (chrom, start, end) in enumerate(zip(chroms, starts, ends)):
            for (channel, pos), value in sorted(self.held.get(str(chrom), {}).items()):
                if start <= pos < end:
                    sites.append((row, pos - start, value, channel))
                    totals[row, channel] += numpy.float32(value)
        if not sites:
            return [], totals
        index, pos, val, chan = zip(*sites)
        return [
            (
                numpy.array(index, dtype=index_dtype),
                numpy.array(pos, dtype=pos_dtype),
                numpy.array(val, dtype=val_dtype),
                numpy.array(chan, dtype=chan_dtype),
            )
        ], totals


def own_dense(start, end, chrom="chr1"):
    """Return the dense ``(2, end - start)`` window `OWN_SITES` implies."""

    out = numpy.zeros((2, end - start), dtype=numpy.float32)
    for (channel, pos), value in OWN_SITES.get(chrom, {}).items():
        if start <= pos < end:
            out[channel, pos - start] = value
    return out


class TestSignalSource:
    """The interface every channel is read through, and what it answers by default."""

    def test_prepare_should_answer_the_source_itself(self):
        """Test what a source with nothing to prepare is read as.

        Given:
            A caller's own source that defines only its channels and
            its read.
        When:
            It is prepared against a reference.
        Then:
            It should answer itself.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)

        # Act
        prepared = source.prepare("genome.fa", verbose=True)

        # Assert
        assert prepared is source

    def test_contigs_should_answer_none_for_a_source_that_cannot_say(self):
        """Test the contigs a source names by default.

        Given:
            A caller's own source that defines only its channels and
            its read.
        When:
            It is asked which contigs it holds.
        Then:
            It should answer ``None``, which no loader refuses.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)

        # Act & assert
        assert source.contigs() is None

    def test_key_should_raise_type_error_for_a_source_that_states_none(self):
        """Test the key a source has by default.

        Given:
            A caller's own source that defines only its channels and
            its read.
        When:
            It is asked for its key.
        Then:
            It should raise `TypeError` naming the source's class, so
            nothing read from it is persisted under a key that could
            not change with it.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)

        # Act & assert
        with pytest.raises(TypeError, match="OwnSource states no key"):
            source.key()

    def test_totals_should_answer_the_totals_a_read_answers(self):
        """Test the totals of a source that does not total for itself.

        Given:
            A caller's own source that defines only its channels and
            its read, and windows on two contigs and on one it lacks.
        When:
            Their totals are asked for alone.
        Then:
            They should be the totals its read answers, bit for bit.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)
        chroms = numpy.array(["chr1", "chr1", "chr2", "chr3"])
        starts = numpy.array([0, 8, 0, 0], dtype=numpy.int64)
        ends = numpy.array([20, 30, 10, 5], dtype=numpy.int64)
        _, expected = source.read(chroms, starts, ends)

        # Act
        totals = source.totals(chroms, starts, ends)

        # Assert
        assert totals.any()
        assert totals.tobytes() == expected.tobytes()

    def test_release_should_leave_a_frozen_source_readable_and_picklable(self):
        """Test a caller's source that is a frozen value.

        Given:
            A frozen dataclass deriving from `SignalSource`.
        When:
            It is released, and pickled and read back.
        Then:
            Neither should raise, and the copy should equal the original,
            the handles a source keeps being no part of its value.
        """

        # Arrange
        source = FrozenSource("a")

        # Act
        source.release()
        copy = pickle.loads(pickle.dumps(source))

        # Assert
        assert copy == source
        assert copy.n_channels == 1


class TestTrackSource:
    """The source of one channel held in a Parquet track or a frame."""

    def test___init___should_refuse_a_bigwig(self, bigwig):
        """Test a table's source handed a bigWig.

        Given:
            A bigWig.
        When:
            A source of a track is made from it.
        Then:
            It should raise `ValueError` naming the source that reads
            one.
        """

        # Act & assert
        with pytest.raises(ValueError, match="is a bigWig, which BigWigSource reads"):
            sources.TrackSource(bigwig)

    def test___init___should_refuse_what_is_no_track(self):
        """Test a table's source handed something that is no channel.

        Given:
            An integer.
        When:
            A source of a track is made from it.
        Then:
            It should raise `TypeError` naming itself and what it got.
        """

        # Act & assert
        with pytest.raises(TypeError, match=r"TrackSource reads a channel.*Got int\."):
            sources.TrackSource(7)

    def test_n_channels_should_be_one(self, corpus):
        """Test how many channels a track is.

        Given:
            A track's source.
        When:
            Its channels are counted.
        Then:
            There should be one.
        """

        # Act & assert
        assert sources.TrackSource(corpus.tracks[0]).n_channels == 1

    def test_contigs_should_answer_the_contigs_the_track_holds(self, corpus):
        """Test the contigs a track's source names.

        Given:
            A track holding rows on two contigs, and one holding rows
            on the first alone.
        When:
            Each source is asked which contigs it holds.
        Then:
            Each should name the contigs its track has rows on.
        """

        # Act
        held = [sources.TrackSource(track).contigs() for track in corpus.tracks]

        # Assert
        assert held == [{"chr1", "chr2"}, {"chr1"}]

    def test_key_should_raise_type_error_for_a_frame_held_in_memory(self):
        """Test the key of a track that is on no disk.

        Given:
            A source of an in-memory frame.
        When:
            It is asked for its key.
        Then:
            It should raise `TypeError`, a frame having nothing a key
            could be found again by.
        """

        # Arrange
        source = sources.TrackSource(builders.track_rows_frame(CHANNEL_0))

        # Act & assert
        with pytest.raises(TypeError, match="a track held in memory has no key"):
            source.key()

    @pytest.mark.parametrize("kind", ["counts", "coverage", "checkpointed"])
    def test_read_should_answer_the_same_bytes_among_few_windows_and_among_many(
        self, read_tracks, kind
    ):
        """Test that the two ways a contig is read answer one window alike.

        Given:
            A track of counts recording positions several times over,
            a track of coverage deltas, or one of more deltas than two
            row groups hold, every value fractional; and windows before
            its first row, across it, inside, across its last row, past
            it, before the contig, starting before the contig, empty
            and reversed, and on each side of a checkpoint.
        When:
            The windows are read in one read, each in a read of its
            own, and as the first of more than `FILTERED_READS` on the
            contig, which reads the contig whole.
        Then:
            All three should answer the same sites and the same totals,
            byte for byte, and some site.
        """

        # Arrange
        path, windows, first, last = read_tracks[kind]
        source = sources.TrackSource(path)

        # Act
        together, apart, among = few_and_many(source, windows, first, last)

        # Assert
        assert len(together[0]) > 0
        assert together == among
        assert apart == among

    @settings(max_examples=25, deadline=None)
    @given(
        rows=track_rows,
        windows=st.lists(
            st.tuples(st.integers(-10, 1010), st.integers(-5, 60)),
            min_size=1,
            max_size=8,
        ),
    )
    def test_read_should_answer_any_counts_the_same_among_few_windows_and_among_many(
        self, rows, windows
    ):
        """Test the two ways a contig is read over any counts.

        Given:
            Any rows over one contig, duplicates included, held in
            memory, and up to eight windows of any start and any width,
            including none and less than none.
        When:
            The windows are read in one read, each in a read of its
            own, and as the first of more than `FILTERED_READS`.
        Then:
            All three should answer the same bytes.
        """

        # Arrange
        source = sources.TrackSource(
            builders.track_rows_frame([("chr1", pos, value) for pos, value in rows])
        )
        windows = [(start, start + width) for start, width in windows]

        # Act
        together, apart, among = few_and_many(source, windows, 0, 999)

        # Assert
        assert together == among
        assert apart == among

    @settings(FILE_BACKED, max_examples=15)
    @given(
        rows=track_rows,
        scale=st.sampled_from([1.0, 0.1, 1 / 3, -0.5]),
        windows=st.lists(
            st.tuples(st.integers(-10, 1010), st.integers(-5, 60)),
            min_size=1,
            max_size=8,
        ),
    )
    def test_read_should_answer_any_coverage_the_same_among_few_windows_and_among_many(
        self, tmp_path, rows, scale, windows
    ):
        """Test the two ways a contig is read over any coverage deltas.

        Given:
            Any deltas over one contig, fractional and repeated on a
            position, written at a scale that may be no power of two,
            and up to eight windows of any start and any width.
        When:
            The windows are read in one read, each in a read of its
            own, and as the first of more than `FILTERED_READS`.
        Then:
            All three should answer the same bytes, although a window
            read by a filter starts from a checkpoint and one read
            with the contig from its first row.
        """

        # Arrange
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"),
            [("chr1", pos, value) for pos, value in rows],
            signal="coverage_deltas",
            scale=scale,
        )
        source = sources.TrackSource(path)
        windows = [(start, start + width) for start, width in windows]

        # Act
        together, apart, among = few_and_many(source, windows, 0, 999)

        # Assert
        assert together == among
        assert apart == among

    @pytest.mark.parametrize("kind", ["counts", "coverage", "checkpointed"])
    @pytest.mark.parametrize("many", [False, True], ids=["few", "many"])
    def test_totals_should_equal_the_totals_a_read_answers(
        self, read_tracks, kind, many
    ):
        """Test the totals a track answers without building a site.

        Given:
            A track of counts or of coverage deltas with fractional
            values, and its probing windows, alone or with enough
            beside them that the contig is read whole.
        When:
            Their totals are asked for alone.
        Then:
            They should equal the totals a read of the same windows
            answers, bit for bit, and not all be zero.
        """

        # Arrange
        path, windows, first, last = read_tracks[kind]
        source = sources.TrackSource(path)
        if many:
            windows = windows + fillers(first, last)
        _, expected = read_windows(source, windows)

        # Act
        totals = read_windows(source, windows, totals=True)

        # Assert
        assert totals.any()
        assert totals.dtype == numpy.float64 and totals.shape == (len(windows), 1)
        assert totals.tobytes() == expected.tobytes()

    @pytest.mark.parametrize("kind", ["counts", "checkpointed"])
    def test_read_should_answer_the_same_after_a_pickle_round_trip(
        self, read_tracks, kind
    ):
        """Test that a track's source survives the crossing into a worker.

        Given:
            A source of counts, or of coverage long enough to hold
            checkpoints, that has already read its windows, so its
            plans and checkpoints are built.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer the same bytes.
        """

        # Arrange
        path, windows, _, _ = read_tracks[kind]
        source = sources.TrackSource(path)
        expected = site_bytes(read_windows(source, windows))

        # Act
        restored = pickle.loads(pickle.dumps(source))

        # Assert
        assert site_bytes(read_windows(restored, windows)) == expected

    @pytest.mark.parametrize("kind", ["counts", "checkpointed"])
    def test_release_should_leave_a_source_reading_the_same(self, read_tracks, kind):
        """Test that a source opens again what it was told to drop.

        Given:
            A track of counts, or a track of coverage long enough to
            hold checkpoints, as a source that has read a few windows.
        When:
            It is released and the windows are read again.
        Then:
            It should answer the same bytes.
        """

        # Arrange
        path, windows, _, _ = read_tracks[kind]
        source = sources.TrackSource(path)
        expected = site_bytes(read_windows(source, windows))

        # Act
        source.release()
        again = site_bytes(read_windows(source, windows))

        # Assert
        assert again == expected

    @pytest.mark.parametrize("kind", ["counts", "coverage", "checkpointed"])
    @pytest.mark.parametrize("many", [False, True], ids=["few", "many"])
    def test_sites_should_equal_the_sites_a_read_answers(self, read_tracks, kind, many):
        """Test the sites a track answers without totalling.

        Given:
            A track of counts or of coverage deltas with fractional
            values, and its probing windows, alone or with enough
            beside them that the contig is read whole.
        When:
            Their sites are asked for alone.
        Then:
            They should be the sites a read of the same windows
            answers, byte for byte, and not none.
        """

        # Arrange
        path, windows, first, last = read_tracks[kind]
        source = sources.TrackSource(path)
        if many:
            windows = windows + fillers(first, last)
        expected, totals = read_windows(source, windows)
        chroms = numpy.array(["chr1"] * len(windows))
        starts = numpy.array([start for start, _ in windows], dtype=numpy.int64)
        ends = numpy.array([end for _, end in windows], dtype=numpy.int64)

        # Act
        parts = source.sites(chroms, starts, ends)

        # Assert
        assert sum(len(part[0]) for part in parts) > 0
        assert site_bytes((parts, totals)) == site_bytes((expected, totals))


class TestBigWigSource:
    """The source of one channel held in a bigWig."""

    def test___init___should_refuse_a_table(self, corpus):
        """Test a bigWig's source handed a track.

        Given:
            A track directory.
        When:
            A source of a bigWig is made from it.
        Then:
            It should raise `ValueError` naming the source that reads
            one.
        """

        # Act & assert
        with pytest.raises(ValueError, match="is not a bigWig; TrackSource reads"):
            sources.BigWigSource(corpus.tracks[0])

    def test___init___should_refuse_what_is_no_path(self):
        """Test a bigWig's source handed something that is no path.

        Given:
            An integer.
        When:
            A source of a bigWig is made from it.
        Then:
            It should raise `TypeError` naming itself and what it got.
        """

        # Act & assert
        with pytest.raises(TypeError, match=r"BigWigSource reads a channel.*Got int\."):
            sources.BigWigSource(7)

    def test_contigs_should_answer_the_contigs_holding_data(self, tmp_path):
        """Test the contigs a bigWig's source names.

        Given:
            A bigWig naming two contigs and holding an interval on the
            first alone.
        When:
            Its source is asked which contigs it holds.
        Then:
            It should name the first alone.
        """

        # Arrange
        path = builders.write_bigwig(
            tmp_path / "s.bw", TWO_CONTIGS, [("chr1", 5, 9, 2.5)]
        )

        # Act & assert
        assert sources.BigWigSource(path).contigs() == {"chr1"}

    def test_contigs_should_answer_no_contig_for_a_bigwig_holding_no_data(
        self, tmp_path
    ):
        """Test the contigs of a bigWig that names contigs and holds no interval.

        Given:
            A bigWig naming both contigs and holding no interval, which
            figwig writes with no data index.
        When:
            Its source is asked which contigs it holds.
        Then:
            It should answer an empty set, rather than raise for the
            index the file does not have.
        """

        # Arrange
        path = builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])

        # Act & assert
        assert sources.BigWigSource(path).contigs() == set()

    def test_read_should_answer_no_site_for_a_bigwig_holding_no_data(self, tmp_path):
        """Test a read of a bigWig that names contigs and holds no interval.

        Given:
            A bigWig naming both contigs and holding no interval.
        When:
            Windows on both contigs are read, as sites and as totals.
        Then:
            It should answer no site and a total of zero for every
            window, which every reader reads as zeros.
        """

        # Arrange
        source = sources.BigWigSource(
            builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])
        )
        chroms = numpy.array(["chr1", "chr2"])
        starts = numpy.array([0, 3], dtype=numpy.int64)
        ends = numpy.array([10, 9], dtype=numpy.int64)

        # Act
        parts, totals = source.read(chroms, starts, ends)
        alone = source.totals(chroms, starts, ends)

        # Assert
        assert parts == []
        assert totals.tolist() == [[0.0], [0.0]]
        assert alone.tolist() == [[0.0], [0.0]]

    def test_read_should_answer_the_dense_values_as_sites_and_their_float64_sums(
        self, fractional_bigwig
    ):
        """Test a bigWig's sites and totals against its dense read.

        Given:
            A bigWig of values that are not exact in ``float32``, a
            NaN interval among them, and windows of several widths on
            two contigs: inside the intervals, across them, starting
            before the contig, running past its end, on a contig the
            file does not name, and empty.
        When:
            Every window is read through a store over the bigWig's
            source, which scatters its sites, and the windows' totals
            are read in one read.
        Then:
            Each window should hold the bytes `stores.bigwig_windows`
            reads dense for it, zero where that yields nothing, and
            each total should be the window's dense values added in
            ``float64``.
        """

        # Arrange
        windows = [
            ("chr1", 0, 20),
            ("chr1", -7, 13),
            ("chr1", 4, 9),
            ("chr1", 10, 70),
            ("chr1", 95, 110),
            ("chr1", 980, 1030),
            ("chr1", 1200, 1210),
            ("chr1", 30, 30),
            ("chr2", 0, 20),
            ("chr2", 490, 510),
            ("chr3", 0, 20),
        ]
        chroms = numpy.array([chrom for chrom, _, _ in windows])
        starts = numpy.array([start for _, start, _ in windows], dtype=numpy.int64)
        ends = numpy.array([end for _, _, end in windows], dtype=numpy.int64)
        reader = figwig.BigWigReader(fractional_bigwig)
        expected = [
            numpy.zeros(end - start, dtype=numpy.float32) for _, start, end in windows
        ]
        for chrom in sorted(set(chroms.tolist())):
            for chunk, values in stores.bigwig_windows(
                reader, chrom, numpy.flatnonzero(chroms == chrom), starts, ends
            ):
                for row, value in zip(chunk.tolist(), values):
                    expected[row] = value.copy()
        source = sources.BigWigSource(fractional_bigwig)
        store = sources.TrackStore([source])

        # Act
        scattered = [store.window(*window).numpy()[0] for window in windows]
        _, totals = source.read(chroms, starts, ends)

        # Assert
        assert sum(int(numpy.count_nonzero(window)) for window in expected) > 60
        for window, dense_window in zip(scattered, expected):
            assert window.tobytes() == dense_window.tobytes()
        assert (
            totals.tobytes()
            == numpy.array(
                [[window.sum(dtype=numpy.float64)] for window in expected]
            ).tobytes()
        )

    @pytest.mark.parametrize("threads", [1, 4])
    def test_totals_should_equal_the_totals_a_read_answers(
        self, fractional_bigwig, threads
    ):
        """Test the totals a bigWig answers without building a site.

        Given:
            A bigWig of values that are not exact in ``float32``, and
            windows of several widths across its intervals, before its
            contig and past it.
        When:
            Their totals are asked for alone, on one thread or four.
        Then:
            They should equal the totals a read of the same windows
            answers, bit for bit, and not all be zero.
        """

        # Arrange
        source = sources.BigWigSource(fractional_bigwig)
        windows = probes(5, 999) + [(0, 70), (10, 80), (950, 1020)]
        _, expected = read_windows(source, windows)

        # Act
        chroms = numpy.array(["chr1"] * len(windows))
        starts = numpy.array([start for start, _ in windows], dtype=numpy.int64)
        ends = numpy.array([end for _, end in windows], dtype=numpy.int64)
        totals = source.totals(chroms, starts, ends, threads=threads)

        # Assert
        assert totals.any()
        assert totals.dtype == numpy.float64 and totals.shape == (len(windows), 1)
        assert totals.tobytes() == expected.tobytes()

    def test_read_should_answer_the_same_after_a_pickle_round_trip(
        self, fractional_bigwig
    ):
        """Test that a bigWig's source survives the crossing into a worker.

        Given:
            A bigWig's source that has already read its windows, so its
            reader is open.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer the same bytes.
        """

        # Arrange
        source = sources.BigWigSource(fractional_bigwig)
        windows = probes(5, 999)
        expected = site_bytes(read_windows(source, windows))

        # Act
        restored = pickle.loads(pickle.dumps(source))

        # Assert
        assert len(expected[0]) > 0
        assert site_bytes(read_windows(restored, windows)) == expected

    def test_release_should_leave_a_source_reading_the_same(self, fractional_bigwig):
        """Test that a source opens again what it was told to drop.

        Given:
            A bigWig, as a source that has read a few windows.
        When:
            It is released and the windows are read again.
        Then:
            It should answer the same bytes.
        """

        # Arrange
        source, windows = sources.BigWigSource(fractional_bigwig), probes(5, 999)
        expected = site_bytes(read_windows(source, windows))

        # Act
        source.release()
        again = site_bytes(read_windows(source, windows))

        # Assert
        assert again == expected

    def test_release_should_drop_the_reader_a_bigwig_source_opened(self, mocker, bigwig):
        """Test that a released source keeps no handle.

        Given:
            A bigWig's source that has read a window, so its reader is
            open.
        When:
            It is released and two more windows are read.
        Then:
            It should open the bigWig again, once.
        """

        # Arrange
        source = sources.BigWigSource(bigwig)
        read_windows(source, [(0, 20)])
        opened = mocker.spy(figwig, "BigWigReader")

        # Act
        source.release()
        read_windows(source, [(0, 20)])
        read_windows(source, [(4, 9)])

        # Assert
        assert opened.call_count == 1

    @pytest.mark.parametrize("threads", [1, 4])
    def test_sites_should_equal_the_sites_a_read_answers(
        self, fractional_bigwig, threads
    ):
        """Test the sites a bigWig answers without totalling.

        Given:
            A bigWig of values that are not exact in ``float32``, and
            windows of several widths across its intervals, before its
            contig and past it.
        When:
            Their sites are asked for alone, on one thread or four.
        Then:
            They should be the sites a read of the same windows
            answers, byte for byte, and not none.
        """

        # Arrange
        source = sources.BigWigSource(fractional_bigwig)
        windows = probes(5, 999) + [(0, 70), (10, 80), (950, 1020)]
        expected, totals = read_windows(source, windows)
        chroms = numpy.array(["chr1"] * len(windows))
        starts = numpy.array([start for start, _ in windows], dtype=numpy.int64)
        ends = numpy.array([end for _, end in windows], dtype=numpy.int64)

        # Act
        parts = source.sites(chroms, starts, ends, threads=threads)

        # Assert
        assert sum(len(part[0]) for part in parts) > 0
        assert site_bytes((parts, totals)) == site_bytes((expected, totals))


class TestSourceStack:
    """Several sources read as one, their channels end to end."""

    def test_n_channels_should_count_every_sources_channels(self, corpus, bigwig):
        """Test the channels a stack answers.

        Given:
            A stack of a source of two channels, a track and a bigWig.
        When:
            Its channels are counted.
        Then:
            There should be four.
        """

        # Arrange
        stack = sources.SourceStack(
            [
                OwnSource(OWN_SITES, 2),
                sources.TrackSource(corpus.tracks[0]),
                sources.BigWigSource(bigwig),
            ]
        )

        # Act & assert
        assert stack.n_channels == 4

    @pytest.mark.parametrize(
        ("kinds", "expected"),
        [
            (("bigwig", "coverage"), True),
            (("bigwig", "counts"), False),
            (("own", "bigwig"), False),
            ((), True),
        ],
        ids=["all-distinct", "counts-among-them", "own-among-them", "no-source"],
    )
    def test_distinct_should_hold_only_where_every_source_is_distinct(
        self, corpus, bigwig, deltas, kinds, expected
    ):
        """Test whether a stack's sites are distinct.

        Given:
            A stack of a bigWig and a track of coverage, both of which
            answer one site a base; of a bigWig and a track of counts,
            which may record a position twice; of a bigWig and a
            caller's own source, which says nothing; or of nothing.
        When:
            It is asked whether its sites are distinct.
        Then:
            It should say so only where every source does.
        """

        # Arrange
        made = {
            "bigwig": lambda: sources.BigWigSource(bigwig),
            "coverage": lambda: sources.TrackSource(deltas),
            "counts": lambda: sources.TrackSource(corpus.tracks[0]),
            "own": lambda: OwnSource(OWN_SITES, 2),
        }
        stack = sources.SourceStack([made[kind]() for kind in kinds])

        # Act & assert
        assert stack.distinct is expected

    def test_contigs_should_answer_every_contig_any_source_holds(self, tmp_path, corpus):
        """Test the contigs a stack names.

        Given:
            A stack of a track holding chr1 alone and a bigWig holding
            chr2 alone.
        When:
            It is asked which contigs it holds.
        Then:
            It should name both.
        """

        # Arrange
        path = builders.write_bigwig(
            tmp_path / "s.bw", TWO_CONTIGS, [("chr2", 3, 4, 1.0)]
        )
        stack = sources.SourceStack(
            [sources.TrackSource(corpus.tracks[1]), sources.BigWigSource(path)]
        )

        # Act & assert
        assert stack.contigs() == {"chr1", "chr2"}

    def test_contigs_should_answer_none_where_any_source_cannot_say(self, corpus):
        """Test the contigs of a stack holding a source that names none.

        Given:
            A stack of a track and a caller's own source, which answers
            ``None`` for its contigs.
        When:
            It is asked which contigs it holds.
        Then:
            It should answer ``None``, rather than the track's contigs
            as though they were all of them.
        """

        # Arrange
        stack = sources.SourceStack(
            [sources.TrackSource(corpus.tracks[0]), OwnSource(OWN_SITES, 2)]
        )

        # Act & assert
        assert stack.contigs() is None

    def test_key_should_frame_every_sources_key_in_order(self, corpus, bigwig):
        """Test the key of a stack against the keys of what it holds.

        Given:
            A stack of a track, a bigWig and a stack of the same two.
        When:
            Its key is asked.
        Then:
            It should answer each source's key, framed by its length,
            in channel order, a stack inside it counting as the sources
            it holds.
        """

        # Arrange
        track = sources.TrackSource(corpus.tracks[0])
        wig = sources.BigWigSource(bigwig)
        stack = sources.SourceStack([track, wig, sources.SourceStack([track, wig])])

        # Act
        key = stack.key()

        # Assert
        framed = sources.framed_key(track.key()) + sources.framed_key(wig.key())
        assert key == framed + framed

    def test_key_should_raise_type_error_where_a_source_states_none(self, corpus):
        """Test the key of a stack holding a source that has none.

        Given:
            A stack of a track and a caller's own source, which states
            no key.
        When:
            It is asked for its key.
        Then:
            It should raise `TypeError`, as that source does.
        """

        # Arrange
        stack = sources.SourceStack(
            [sources.TrackSource(corpus.tracks[0]), OwnSource(OWN_SITES, 2)]
        )

        # Act & assert
        with pytest.raises(TypeError, match="OwnSource states no key"):
            stack.key()

    def test_read_should_lay_each_sources_channels_after_those_before_it(
        self, corpus, bigwig
    ):
        """Test the channels and totals a stack's read answers.

        Given:
            A stack of a caller's own source of two channels, a track
            and a bigWig, and windows on two contigs and on one none of
            them holds.
        When:
            The windows are read through the stack.
        Then:
            Its sites should be every source's own, each source's
            channels counted on from those of the sources before it,
            and its totals every source's side by side in that order.
        """

        # Arrange
        stacked = [
            OwnSource(OWN_SITES, 2),
            sources.TrackSource(corpus.tracks[0]),
            sources.BigWigSource(bigwig),
        ]
        chroms = numpy.array(["chr1", "chr1", "chr2", "chr3"])
        starts = numpy.array([0, 8, 0, 0], dtype=numpy.int64)
        ends = numpy.array([20, 30, 10, 5], dtype=numpy.int64)
        alone = [source.read(chroms, starts, ends) for source in stacked]
        expected = set()
        for first, (parts, _) in zip((0, 2, 3), alone):
            for index, pos, val, chan in parts:
                expected |= set(
                    zip(
                        index.tolist(),
                        pos.tolist(),
                        val.tolist(),
                        (chan + first).tolist(),
                    )
                )

        # Act
        parts, totals = sources.SourceStack(stacked).read(chroms, starts, ends)

        # Assert
        sites = [
            site
            for index, pos, val, chan in parts
            for site in zip(index.tolist(), pos.tolist(), val.tolist(), chan.tolist())
        ]
        assert {chan for _, _, _, chan in sites} == {0, 1, 2, 3}
        assert len(sites) == len(expected) and set(sites) == expected
        assert all(
            tuple(column.dtype for column in part) == sources.SITE_DTYPES
            for part in parts
        )
        assert totals.dtype == numpy.float64 and totals.shape == (4, 4)
        assert (
            totals.tobytes()
            == numpy.concatenate([total for _, total in alone], axis=1).tobytes()
        )

    def test_totals_should_answer_each_sources_totals_side_by_side(self, corpus, bigwig):
        """Test the totals a stack answers alone.

        Given:
            A stack of a caller's own source of two channels, a track
            and a bigWig, and windows on two contigs.
        When:
            Their totals are asked for alone.
        Then:
            They should be the totals the stack's read answers, bit for
            bit: one column a channel, in channel order.
        """

        # Arrange
        stack = sources.SourceStack(
            [
                OwnSource(OWN_SITES, 2),
                sources.TrackSource(corpus.tracks[0]),
                sources.BigWigSource(bigwig),
            ]
        )
        chroms = numpy.array(["chr1", "chr1", "chr2"])
        starts = numpy.array([0, 8, 0], dtype=numpy.int64)
        ends = numpy.array([20, 30, 10], dtype=numpy.int64)
        _, expected = stack.read(chroms, starts, ends)

        # Act
        totals = stack.totals(chroms, starts, ends)

        # Assert
        assert totals.shape == (3, 4) and (totals != 0).any(axis=0).all()
        assert totals.tobytes() == expected.tobytes()

    def test_read_should_answer_an_empty_request_with_no_window(self):
        """Test a stack asked for no window at all.

        Given:
            A stack of two sources.
        When:
            It is read, and its sites and totals asked, for no window.
        Then:
            Each should answer no site and totals of no row and two
            channels, as one source answers an empty request.
        """

        # Arrange
        stack = sources.SourceStack(
            [sources.TrackSource(repeated_counts()) for _ in range(2)]
        )
        nothing = (numpy.array([], dtype=str), [], [])

        # Act
        parts, totals = stack.read(*nothing)

        # Assert
        assert parts == []
        assert totals.shape == (0, 2)
        assert stack.sites(*nothing) == []
        assert stack.totals(*nothing).shape == (0, 2)

    def test_prepare_should_prepare_every_source_it_holds(self):
        """Test that a stack hands the reference on to its sources.

        Given:
            A stack of two sources whose ``prepare`` answers another
            source.
        When:
            The stack is prepared.
        Then:
            It should answer a stack of what each source's ``prepare``
            answered, each called once with the reference and
            ``verbose``.
        """

        # Arrange
        held = [PreparedElsewhere(), PreparedElsewhere()]

        # Act
        prepared = sources.SourceStack(held).prepare("ref.fa", verbose=True)

        # Assert
        assert isinstance(prepared, sources.SourceStack)
        assert [source.calls for source in held] == [[("ref.fa", True)]] * 2
        assert all(
            isinstance(source, sources.TrackSource) for source in prepared.sources
        )

    def test_members_should_pair_each_source_with_its_first_channel(self):
        """Test where each source's channels begin in a stack.

        Given:
            A stack of a two-channel stack and a single source.
        When:
            Its members are asked.
        Then:
            It should pair the first with channel ``0`` and the second
            with channel ``2``.
        """

        # Arrange
        single = sources.TrackSource(repeated_counts())
        pair = sources.SourceStack([single, single])

        # Act
        members = sources.SourceStack([pair, single]).members()

        # Assert
        assert members == [(0, pair), (2, single)]

    def test_sites_should_answer_the_sites_a_read_answers(self, corpus, bigwig):
        """Test the sites a stack answers without totalling.

        Given:
            A stack of a track of counts and a bigWig, and windows on
            both contigs.
        When:
            Their sites are asked for alone.
        Then:
            They should be the sites a read of the same windows
            answers, byte for byte, and not none.
        """

        # Arrange
        stack = sources.SourceStack(
            [sources.TrackSource(corpus.tracks[0]), sources.BigWigSource(bigwig)]
        )
        chroms = numpy.array(["chr1", "chr2", "chr1"])
        starts = numpy.array([0, 0, 100], dtype=numpy.int64)
        ends = numpy.array([200, 300, 400], dtype=numpy.int64)
        expected, totals = stack.read(chroms, starts, ends)

        # Act
        parts = stack.sites(chroms, starts, ends)

        # Assert
        assert sum(len(part[0]) for part in parts) > 0
        assert site_bytes((parts, totals)) == site_bytes((expected, totals))

    def test_release_should_release_every_source_it_holds(self, mocker):
        """Test that releasing a stack reaches what it holds.

        Given:
            A stack of two sources.
        When:
            It is released.
        Then:
            Each source it holds should be released once.
        """

        # Arrange
        held = [OwnSource(OWN_SITES, 2), OwnSource(OWN_SITES, 2)]
        released = [mocker.spy(source, "release") for source in held]
        stack = sources.SourceStack(held)

        # Act
        stack.release()

        # Assert
        assert [spy.call_count for spy in released] == [1, 1]


@pytest.mark.parametrize("shape", ["directory", "single_file", "eager", "lazy"])
def test_as_source_should_answer_a_track_source_for_every_shape_a_track_takes(
    tmp_path, shape
):
    """Test the four shapes a table of counts is read from.

    Given:
        One track's rows as a directory, as a single Parquet file, and
        as an eager and a lazy polars frame.
    When:
        Each is read as a source, and a window on each contig read
        from it.
    Then:
        All four should answer a `TrackSource` of counts with no scale
        that reads the rows' values at their offsets, because a caller
        should not have to care which shape it was handed -- and the
        in-memory shapes are what let a caller go from alignments to
        tensors with no track on disk.
    """

    # Arrange
    rows = [("chr1", 5, 2.0), ("chr2", 7, 3.0)]
    frame = builders.track_rows_frame(rows)
    if shape == "directory":
        channel = str(tmp_path / "t.track.parquet")
        builders.write_track(channel, rows)
    elif shape == "single_file":
        channel = str(tmp_path / "flat.parquet")
        frame.write_parquet(channel)
    else:
        channel = frame if shape == "eager" else frame.lazy()

    # Act
    source = sources.as_source(channel)
    parts, totals = source.read(
        numpy.array(["chr1", "chr2"]), numpy.array([0, 4]), numpy.array([10, 10])
    )

    # Assert
    assert isinstance(source, sources.TrackSource)
    assert (source.signal, source.scale) == ("counts", None)
    index, pos, val, chan = (
        numpy.concatenate(column).tolist() for column in zip(*parts)
    )
    assert sorted(zip(index, pos, val, chan)) == [(0, 5, 2.0, 0), (1, 3, 3.0, 0)]
    assert totals.tolist() == [[2.0], [3.0]]


def test_as_source_should_answer_a_signal_source_unchanged():
    """Test a channel that is already a source.

    Given:
        A caller's own source.
    When:
        It is read as a source.
    Then:
        It should be answered as it is, the very object.
    """

    # Arrange
    source = OwnSource(OWN_SITES, 2)

    # Act & assert
    assert sources.as_source(source) is source


def test_as_source_should_refuse_a_shape_that_is_no_channel():
    """Test a value that is none of the shapes a channel takes.

    Given:
        An integer.
    When:
        It is read as a source.
    Then:
        It should refuse, naming the suffix and the shapes it accepts,
        a source and a bigWig among them, so a caller is told what to
        pass rather than what went wrong inside.
    """

    # Act & assert
    with pytest.raises(
        TypeError,
        match=(
            r"as_source reads a channel: a signal source, a \.track\.parquet "
            r"directory, a single Parquet file, a bigWig, or an in-memory "
            r"polars frame with chrom, pos and value columns\. Got int\."
        ),
    ):
        sources.as_source(7)


@pytest.mark.parametrize("name", ["mistyped.parquet", "mistyped.track.parquet"])
def test_as_source_should_raise_when_nothing_is_at_the_path(tmp_path, name):
    """Test a source of a path at which nothing exists.

    Given:
        A path under a single-file or a directory track's name, with
        no file or directory at it.
    When:
        It is read as a source, and nothing is read from it.
    Then:
        It should raise `FileNotFoundError` naming the path, from the
        call itself rather than from a later read.
    """

    # Arrange
    path = str(tmp_path / name)

    # Act & assert
    with pytest.raises(
        FileNotFoundError,
        match=r"{} is not a track; there is no such file or directory\.".format(
            name.replace(".", r"\.")
        ),
    ):
        sources.as_source(path)


@pytest.mark.parametrize("kind", sorted(NOT_A_TRACK))
def test_as_source_should_raise_when_the_file_is_no_track(tmp_path, kind):
    """Test a source of a file that is no track.

    Given:
        A file beginning as a big-endian bigWig does, or an empty
        file.
    When:
        It is read as a source, and nothing is read from it.
    Then:
        It should raise `ValueError` naming the path, from the call
        itself rather than from polars at a later read.
    """

    # Arrange
    path = tmp_path / "signal.bw"
    path.write_bytes(NOT_A_TRACK[kind])

    # Act & assert
    with pytest.raises(ValueError, match=r"signal\.bw is not a track"):
        sources.as_source(str(path))


def test_as_source_should_refuse_a_directory_that_does_not_verify(tmp_path):
    """Test a source of a track whose write did not finish.

    Given:
        A track directory whose record has been removed.
    When:
        It is read as a source.
    Then:
        It should refuse, because a contig whose file never landed
        would otherwise read as a contig with nothing in it.

        The per-contig readers do not verify, deliberately: the source
        verifies once when it is made, and they are reached through it.
    """

    # Arrange
    path = str(tmp_path / "t.track.parquet")
    builders.write_track(path, [("chr1", 5, 2.0)])
    os.remove(tables.manifest_path(path))

    # Act & assert
    with pytest.raises(ValueError, match="cannot be verified complete"):
        sources.as_source(path)


@pytest.mark.parametrize("fields, message", UNREADABLE_RECORDS, ids=UNREADABLE_IDS)
def test_as_source_should_refuse_a_track_whose_signal_it_cannot_read(
    tmp_path, fields, message
):
    """Test a source of a complete track no reader here can read.

    Given:
        A complete track whose record names a signal no reader knows,
        or a known signal at the other's version.
    When:
        It is read as a source.
    Then:
        It should raise `ValueError` naming what is wrong with the
        record, rather than hand back rows whose meaning it cannot say.
    """

    # Arrange
    path = builders.write_track(str(tmp_path / "t.track.parquet"), [("chr1", 5, 2.0)])
    builders.relabel_track(path, **fields)

    # Act & assert
    with pytest.raises(ValueError, match=message):
        sources.as_source(path)


def test_as_source_should_answer_the_signal_and_scale_of_a_coverage_track(tmp_path):
    """Test that a track of coverage deltas is read as one, and says so.

    Given:
        A track of coverage deltas recorded at a scale of ``0.1``.
    When:
        It is read as a source, and a window over its spans read
        from it.
    Then:
        It should answer a `TrackSource` stating the signal and the
        scale, whose sites are the coverage the deltas sum to, scaled,
        rather than the deltas, so nothing reads the rows as counts.
    """

    # Arrange
    path = builders.write_track(
        str(tmp_path / "d.track.parquet"),
        DELTA_ROWS,
        signal="coverage_deltas",
        scale=0.1,
    )

    # Act
    source = sources.as_source(path)
    window = sources.TrackStore([source]).window("chr1", 0, 40).numpy()[0]

    # Assert
    assert isinstance(source, sources.TrackSource)
    assert (source.signal, source.scale) == ("coverage_deltas", 0.1)
    numpy.testing.assert_array_equal(
        window, (coverage(SPANS, 0, 40) * 0.1).astype(numpy.float32)
    )


def test_as_source_should_answer_a_bigwig_source_for_a_bigwig(bigwig):
    """Test that a bigWig is told from a table by what it holds.

    Given:
        A bigWig.
    When:
        It is read as a source.
    Then:
        It should answer a `BigWigSource` in place of a track's, so
        it is read by window through figwig rather than as rows.
    """

    # Act
    source = sources.as_source(bigwig)

    # Assert
    assert isinstance(source, sources.BigWigSource)
    assert source.path == bigwig


def test_as_source_should_raise_value_error_for_a_bigwig_cut_short_before_its_index(
    tmp_path,
):
    """Test a bigWig whose header reads and whose data index does not.

    Given:
        A bigWig cut short where its data index begins.
    When:
        It is read as a source.
    Then:
        It should raise `ValueError` there, rather than answer a source
        that fails on the first window a build reads.
    """

    # Arrange
    path = builders.cut_bigwig_before_index(
        builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, BIGWIG_ROWS)
    )

    # Act & assert
    with pytest.raises(ValueError, match=r"s\.bw is not a bigWig that can be read"):
        sources.as_source(path)


def test_as_source_should_answer_a_bigwig_source_for_a_bigwig_holding_no_data(tmp_path):
    """Test a bigWig that names contigs and holds no interval.

    Given:
        A bigWig naming both contigs and holding no interval, which
        figwig writes with no data index.
    When:
        It is read as a source.
    Then:
        It should answer a `BigWigSource`, as for any bigWig, rather
        than raise for the index the file does not have.
    """

    # Arrange
    path = builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])

    # Act & assert
    assert isinstance(sources.as_source(path), sources.BigWigSource)


@settings(deadline=None, max_examples=100)
@given(data=st.data(), sites=SITES)
def test_site_order_should_put_sites_in_one_order_whatever_order_they_came_in(
    data, sites
):
    """Test the one order repeated sites are added in.

    Given:
        Sites over a few windows, offsets and channels, many sharing a
        base and a channel, in any order and in a shuffle of it.
    When:
        Each is ordered.
    Then:
        Both should come out ordered by window, offset, channel and
        value, as the same sequence of sites.
    """

    # Arrange
    shuffled = data.draw(st.permutations(sites))

    def arrays(rows):
        return [
            numpy.array([row[k] for row in rows], dtype=dtype)
            for k, dtype in enumerate(
                [numpy.int64, numpy.int32, numpy.int16, numpy.float32]
            )
        ]

    # Act
    ordered = []
    for rows in (sites, shuffled):
        index, pos, chan, val = arrays(rows)
        order = sources.site_order(index, pos, val, chan, 10, 3)
        ordered.append(list(zip(index[order], pos[order], chan[order], val[order])))

    # Assert
    expected = sorted(
        (int(i), int(p), int(c), float(numpy.float32(v))) for i, p, c, v in sites
    )
    for each in ordered:
        assert [(int(i), int(p), int(c), float(v)) for i, p, c, v in each] == expected


def test_by_contig_should_split_windows_by_contig_in_name_order():
    """Test how a read's windows are split by contig.

    Given:
        Five windows on ``chr2``, ``chr1``, ``chr2``, ``chr10`` and
        ``chr1``, and no windows at all.
    When:
        Each is split by contig.
    Then:
        The first should pair each contig, in name order, with the
        ascending places of its windows; the second answer nothing.
    """

    # Act
    split = sources.by_contig(["chr2", "chr1", "chr2", "chr10", "chr1"])
    nothing = sources.by_contig(numpy.array([], dtype=str))

    # Assert
    assert [(chrom, rows.tolist()) for chrom, rows in split] == [
        ("chr1", [1, 4]),
        ("chr10", [3]),
        ("chr2", [0, 2]),
    ]
    assert nothing == []


def test_count_sites_should_place_each_row_inside_a_window_at_its_offset():
    """Test the sites a contig's counts put in its windows.

    Given:
        Counts at four positions, and two windows: one holding two of
        them, its end on a third, and one holding the first.
    When:
        Their sites are taken as channel ``1``.
    Then:
        Each row inside a window should be a site at its offset from
        the window's start, in window order, at `SITE_DTYPES`; the row
        on an end should be none.
    """

    # Arrange
    read = (
        numpy.array([5, 10, 12, 13], dtype=numpy.int64),
        numpy.array([1.0, 2.0, 3.0, 4.0], dtype=numpy.float64),
    )
    starts = numpy.array([8, 0], dtype=numpy.int64)
    ends = numpy.array([13, 6], dtype=numpy.int64)

    # Act
    index, pos, val, chan = sources.count_sites(
        read, numpy.array([0, 1]), starts, ends, 1
    )

    # Assert
    assert [array.dtype for array in (index, pos, val, chan)] == [
        numpy.dtype(dtype) for dtype in sources.SITE_DTYPES
    ]
    assert index.tolist() == [0, 0, 1]
    assert pos.tolist() == [2, 4, 5]
    assert val.tolist() == [2.0, 3.0, 1.0]
    assert chan.tolist() == [1, 1, 1]


def test_coverage_sites_should_answer_the_coverage_at_every_base_where_it_is_not_zero():
    """Test the sites a contig's coverage deltas put in a window.

    Given:
        The deltas of three spans, overlapping and abutting, and a
        window reaching past where the coverage returns to zero.
    When:
        Its sites are taken.
    Then:
        Scattered by offset they should be the coverage the spans
        imply, and no site should hold zero.
    """

    # Arrange
    read = (
        numpy.array([row[1] for row in DELTA_ROWS], dtype=numpy.int64),
        numpy.array([row[2] for row in DELTA_ROWS], dtype=numpy.float64),
    )
    starts = numpy.array([8], dtype=numpy.int64)
    ends = numpy.array([40], dtype=numpy.int64)

    # Act
    index, pos, val, chan = sources.coverage_sites(
        read, 1.0, numpy.array([0]), starts, ends, 0
    )

    # Assert
    scattered = numpy.zeros(32, dtype=numpy.float32)
    scattered[pos] = val
    assert (val != 0).all()
    assert (index == 0).all() and (chan == 0).all()
    numpy.testing.assert_array_equal(
        scattered, coverage(SPANS, 8, 40, dtype=numpy.float32)
    )


@pytest.mark.parametrize(
    "signal", [tables.COUNTS, tables.COVERAGE_DELTAS], ids=["counts", "coverage"]
)
def test_rows_answer_should_add_the_sites_and_totals_of_its_rows(signal):
    """Test what rows add to a read's answer.

    Given:
        Rows of counts or of coverage deltas, two windows, an empty
        list of parts and totals of two channels.
    When:
        The rows are answered as channel ``1`` of the second and first
        windows, and again with neither parts nor totals.
    Then:
        One part should be appended, the sites `count_sites` or
        `coverage_sites` answers, and channel ``1`` of the totals set
        to what `rows_window_totals` answers, channel ``0`` untouched;
        the second call should change nothing.
    """

    # Arrange
    read = (
        numpy.array([row[1] for row in DELTA_ROWS], dtype=numpy.int64),
        numpy.array([row[2] for row in DELTA_ROWS], dtype=numpy.float64),
    )
    starts = numpy.array([0, 12], dtype=numpy.int64)
    ends = numpy.array([16, 40], dtype=numpy.int64)
    rows = numpy.array([1, 0])
    parts, totals = [], numpy.zeros((2, 2), dtype=numpy.float64)
    if signal == tables.COUNTS:
        expected = sources.count_sites(read, rows, starts, ends, 1)
    else:
        expected = sources.coverage_sites(read, 0.5, rows, starts, ends, 1)

    # Act
    sources.rows_answer(read, signal, 0.5, rows, starts, ends, 1, parts, totals)
    sources.rows_answer(read, signal, 0.5, rows, starts, ends, 1, None, None)

    # Assert
    assert len(parts) == 1
    assert [array.tobytes() for array in parts[0]] == [
        array.tobytes() for array in expected
    ]
    want = sources.rows_window_totals(read, signal, 0.5, starts[rows], ends[rows])
    assert totals[rows, 1].tobytes() == want.tobytes()
    assert not totals[:, 0].any()


def test_path_key_should_change_when_a_file_is_rewritten(tmp_path):
    """Test what a path's key changes with.

    Given:
        A single file, and a directory holding a Parquet file, each
        keyed, then that file rewritten to another size with its
        modification time set back.
    When:
        Each is keyed again.
    Then:
        Each key should differ from the first, and a key taken twice
        of an unchanged path should be the same text.
    """

    # Arrange
    single = tmp_path / "single.bw"
    single.write_bytes(b"12345")
    directory = tmp_path / "track"
    directory.mkdir()
    part = directory / "part-0.parquet"
    part.write_bytes(b"12345")
    before = {path: sources.path_key(str(path)) for path in (single, directory)}
    unchanged = {path: sources.path_key(str(path)) for path in (single, directory)}
    for path in (single, part):
        info = os.stat(path)
        path.write_bytes(b"123456")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    # Act
    after = {path: sources.path_key(str(path)) for path in (single, directory)}

    # Assert
    assert unchanged == before
    assert all(after[path] != before[path] for path in before)


@pytest.mark.parametrize(
    "collection", [list, tuple, iter], ids=["list", "tuple", "iter"]
)
def test_track_list_should_answer_an_ordered_iterable_as_a_list_in_order(collection):
    """Test what an ordered collection of tracks is normalised to.

    Given:
        Two track paths in a list, a tuple or an iterator.
    When:
        They are normalised.
    Then:
        It should answer a list holding both, in the order given.
    """

    # Act
    tracks = sources.track_list(
        "reader", "tracks", collection(["a.parquet", "b.parquet"])
    )

    # Assert
    assert tracks == ["a.parquet", "b.parquet"]


@pytest.mark.parametrize(
    "single",
    [
        "a.parquet",
        b"a.parquet",
        pathlib.Path("a.parquet"),
        builders.track_rows_frame([]),
        builders.track_rows_frame([]).lazy(),
        OwnSource(OWN_SITES, 2),
    ],
    ids=["str", "bytes", "path", "frame", "lazy", "source"],
)
def test_track_list_should_raise_type_error_for_a_single_track(single):
    """Test the refusal of one track given where a collection is taken.

    Given:
        One track, as a path of any shape, as a polars frame, eager
        or lazy, or as a source, with the function and argument it was
        given to.
    When:
        It is normalised.
    Then:
        It should raise `TypeError` naming the function and the
        argument and saying to pass a one-element list.
    """

    # Act & assert
    with pytest.raises(
        TypeError,
        match=r"^reader reads one track per channel: `signals` must be a "
        r"sequence of tracks, not a single one\. Pass a one-element list",
    ):
        sources.track_list("reader", "signals", single)


def test_track_list_should_raise_type_error_for_a_pandas_frame():
    """Test the refusal of a frame of another library given as the tracks.

    Given:
        A pandas frame carrying a track's three columns.
    When:
        It is normalised.
    Then:
        It should raise `TypeError` naming the function, the argument
        and the frame, rather than answer its column names as tracks.
    """

    # Arrange
    pandas = pytest.importorskip("pandas")
    held = pandas.DataFrame({"chrom": ["chr1"], "pos": [5], "value": [1.0]})

    # Act & assert
    with pytest.raises(
        TypeError,
        match=r"^reader reads one track per channel: `signals` must be a "
        r"sequence of tracks, and a pandas DataFrame is neither",
    ):
        sources.track_list("reader", "signals", held)


@pytest.mark.parametrize(
    "unordered",
    [
        {"a.parquet", "b.parquet"},
        frozenset(["a.parquet", "b.parquet"]),
        {"a.parquet": 0, "b.parquet": 1},
    ],
    ids=["set", "frozenset", "dict"],
)
def test_track_list_should_raise_type_error_for_an_unordered_collection(unordered):
    """Test the refusal of tracks in a collection that states no order.

    Given:
        Two track paths in a set, a frozenset, or as the keys of a
        mapping.
    When:
        They are normalised.
    Then:
        It should raise `TypeError` naming the function, the argument
        and the type, and saying the order of the tracks is the
        channel axis.
    """

    # Act & assert
    with pytest.raises(
        TypeError,
        match=r"^reader reads one track per channel, and the order of "
        r"`signals` is the channel axis: a (set|frozenset|dict) states no "
        r"order",
    ):
        sources.track_list("reader", "signals", unordered)


@settings(deadline=None, max_examples=100)
@given(
    positions=st.lists(st.integers(0, 500), max_size=60, unique=True),
    windows=st.lists(
        st.tuples(st.integers(0, 500), st.integers(0, 200)), min_size=1, max_size=20
    ),
    limit=st.integers(1, 40),
    data=st.data(),
)
def test_rows_window_totals_should_total_counts_alike_whatever_rows_a_chunk_holds(
    positions, windows, limit, data
):
    """Test that a count total does not depend on how the windows are chunked.

    Given:
        Rows of fractional counts and overlapping windows over them.
    When:
        The windows are totalled with a chunk of every row at once and
        with a chunk of a handful of rows.
    Then:
        The totals should be equal to the bit, and each the sum of the
        window's own rows in position order.
    """

    # Arrange
    positions = numpy.array(sorted(positions), dtype=numpy.int64)
    values = numpy.array(
        data.draw(
            st.lists(
                st.floats(-1e6, 1e6, allow_nan=False),
                min_size=len(positions),
                max_size=len(positions),
            )
        ),
        dtype=numpy.float64,
    )
    starts = numpy.array([start for start, _ in windows], dtype=numpy.int64)
    ends = starts + numpy.array([width for _, width in windows], dtype=numpy.int64)
    expected = numpy.zeros(len(starts), dtype=numpy.float64)
    for window, (lo, hi) in enumerate(zip(starts, ends)):
        # One addition after another, as `sum` no longer adds floats.
        for value in values[(positions >= lo) & (positions < hi)]:
            expected[window] += value

    # Act
    whole = sources.rows_window_totals(
        (positions, values), tables.COUNTS, 1.0, starts, ends
    )
    chunked = sources.rows_window_totals(
        (positions, values), tables.COUNTS, 1.0, starts, ends, chunk_rows=limit
    )

    # Assert
    assert whole.tobytes() == chunked.tobytes()
    assert whole.tobytes() == expected.tobytes()


def test_file_stamp_should_answer_the_size_and_modification_time(tmp_path):
    """Test the text a key holds for a file it does not hash.

    Given:
        A file of five bytes.
    When:
        Its stamp is taken.
    Then:
        It should be the size and the nanosecond modification time,
        colon-separated.
    """

    # Arrange
    path = tmp_path / "f"
    path.write_bytes(b"12345")
    info = os.stat(path)

    # Act
    stamp = sources.file_stamp(str(path))

    # Assert
    assert stamp == "5:{}".format(info.st_mtime_ns)


def test_file_stamp_should_change_with_the_size(tmp_path):
    """Test that a rewritten file stamps differently.

    Given:
        A file of five bytes, stamped, then rewritten with six and its
        modification time set back to what it was.
    When:
        It is stamped again.
    Then:
        The two stamps should differ.
    """

    # Arrange
    path = tmp_path / "f"
    path.write_bytes(b"12345")
    info = os.stat(path)
    before = sources.file_stamp(str(path))
    path.write_bytes(b"123456")
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

    # Act
    after = sources.file_stamp(str(path))

    # Assert
    assert after != before


def test_file_stamp_should_raise_file_not_found_error_for_a_missing_file(tmp_path):
    """Test the refusal of a file that does not exist.

    Given:
        A path with nothing at it.
    When:
        Its stamp is taken.
    Then:
        It should raise `FileNotFoundError`.
    """

    # Act & assert
    with pytest.raises(FileNotFoundError):
        sources.file_stamp(str(tmp_path / "absent"))


@pytest.mark.parametrize("single", ["source", "path", "set", "mapping"])
def test_as_sources_should_raise_type_error_for_what_states_no_channel_order(
    corpus, single
):
    """Test the arguments a reading of a channel set as sources does not take.

    Given:
        A single source, a single path, a set of paths, or a mapping
        of paths, where one entry a channel is wanted.
    When:
        It is read as a list of sources.
    Then:
        It should raise `TypeError` naming the caller and the
        argument: a single channel because it is written as a list of
        one, and a set or a mapping because neither states the order
        that is the channel axis.
    """

    # Arrange
    tracks, message = {
        "source": (OwnSource(OWN_SITES, 2), "not a single one"),
        "path": (corpus.tracks[0], "not a single one"),
        "set": (set(corpus.tracks), "a set states no order"),
        "mapping": (dict(enumerate(corpus.tracks)), "a dict states no order"),
    }[single]

    # Act & assert
    with pytest.raises(TypeError, match="reader reads one track.*`signals`.*" + message):
        sources.as_sources("reader", "signals", tracks)


def test_as_sources_should_answer_a_source_per_entry_in_order(corpus, bigwig):
    """Test a channel set read as sources.

    Given:
        A tuple of a track's path, a bigWig's path, a frame and a
        caller's own source.
    When:
        It is read as a list of sources.
    Then:
        It should answer one source an entry, in the order given: a
        track's, a bigWig's, a track's, and the caller's own, itself.
    """

    # Arrange
    own = OwnSource(OWN_SITES, 2)
    tracks = (corpus.tracks[0], bigwig, builders.track_rows_frame(CHANNEL_1), own)

    # Act
    read = sources.as_sources("reader", "signals", tracks)

    # Assert
    assert [type(source) for source in read] == [
        sources.TrackSource,
        sources.BigWigSource,
        sources.TrackSource,
        OwnSource,
    ]
    assert read[3] is own


class PreparedElsewhere(sources.SignalSource):
    """A one-channel source whose `prepare` answers a track source, recording each call."""

    def __init__(self):
        self.calls = []

    @property
    def n_channels(self):
        return 1

    def prepare(self, sequences, *, verbose=False):
        self.calls.append((sequences, verbose))
        return sources.TrackSource(repeated_counts())


def repeated_counts():
    """A frame of counts recording one position three times, with a `float32` sum that depends on order."""

    return polars.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "pos": [5, 5, 5, 7],
            "value": [16777216.0, 1.0, 1.0, 2.0],
        }
    )


def test_framed_key_should_keep_one_key_from_running_into_the_next():
    """Test what framing buys where several keys are folded together.

    Given:
        Two pairs of keys that are the same text laid end to end.
    When:
        Each key is framed and the pair joined.
    Then:
        The two pairs should give different text.
    """

    # Act
    first = "".join(sources.framed_key(key) for key in ("run1", "0-ctl"))
    second = "".join(sources.framed_key(key) for key in ("run10", "-ctl"))

    # Assert
    assert first != second
    assert sources.framed_key("ab") == "2:ab"


def test_leaves_should_open_up_stacks_and_leave_their_subclasses_whole():
    """Test which sources a stack is read as.

    Given:
        A source, a stack of two inside a stack, and a subclass of a
        stack.
    When:
        Their leaves are asked.
    Then:
        It should answer the source, then the nested stack's two
        sources, then the subclass itself, in channel order; and the
        subclass should key as the sources it holds.
    """

    # Arrange
    single = sources.TrackSource(repeated_counts())
    nested = sources.SourceStack([sources.SourceStack([single, single])])
    halved = HalvedStack([KeyedFrame()])

    # Act
    found = sources.leaves([single, nested, halved])

    # Assert
    assert found == [single, single, single, halved]
    assert halved.key() == sources.framed_key(KeyedFrame().key())


class HalvedStack(sources.SourceStack):
    """A stack that answers half of what its sources total."""

    def totals(self, chroms, starts, ends, *, threads=1):
        return super().totals(chroms, starts, ends, threads=threads) / 2


class KeyedFrame(sources.TrackSource):
    """A track held in memory that states a key."""

    def __init__(self):
        super().__init__(repeated_counts())

    def key(self):
        return "frame"


@dataclasses.dataclass(frozen=True)
class FrozenSource(sources.SignalSource):
    """A one-channel source that is a frozen value."""

    name: str

    @property
    def n_channels(self):
        return 1


class TestTrackStore:
    """The dense signal reader over one track per channel."""

    def test___init___should_refuse_a_single_path(self, corpus):
        """Test the refusal of one track where a channel set is wanted.

        Given:
            One track, passed as a bare path.
        When:
            A store is built from it.
        Then:
            It should raise `TypeError` saying so and showing the
            one-channel form, rather than iterating the path into its
            characters and verifying each as a track.
        """

        # Act & assert
        with pytest.raises(TypeError, match="not a single path"):
            sources.TrackStore(corpus.tracks[0])

    def test___init___should_refuse_a_source_that_is_not_a_path(self, corpus):
        """Test the refusal of a channel that is no kind of path.

        Given:
            A channel set holding one real track and one wrong type.
        When:
            A store is built from it.
        Then:
            It should raise `TypeError` naming the channel's index, so
            a caller with sixty-eight channels is told which one.
        """

        # Act & assert
        with pytest.raises(TypeError, match="source 1 must be a str"):
            sources.TrackStore([corpus.tracks[0], 42])

    def test___init___should_refuse_an_unverifiable_track(self, tmp_path, corpus):
        """Test that an incomplete channel is refused up front.

        Given:
            A channel set holding a track whose record is missing.
        When:
            A store is built from it.
        Then:
            It should raise rather than build, because a truncated
            channel reads as a contig with no signal and is otherwise
            indistinguishable from one that is genuinely empty.

        Verified once here rather than per read: the per-read path runs
        once per contig per channel, and the answer cannot change
        mid-epoch.
        """

        # Arrange
        root = str(tmp_path / "partial.track.parquet")
        builders.write_track(root, CHANNEL_0)
        os.remove(tables.manifest_path(root))

        # Act & assert
        with pytest.raises(ValueError, match="cannot be verified complete"):
            sources.TrackStore([corpus.tracks[0], root])

    def test___init___should_raise_when_a_source_file_is_no_track(
        self, tmp_path, corpus
    ):
        """Test that a channel that is no track is refused at construction.

        Given:
            A channel set holding one real track and a file beginning
            as a big-endian bigWig does.
        When:
            A store is built from it.
        Then:
            It should raise `ValueError` naming the file, rather than
            build and fail at the first read in polars' words.
        """

        # Arrange
        path = tmp_path / "signal.bw"
        path.write_bytes(NOT_A_TRACK["big_endian_bigwig"])

        # Act & assert
        with pytest.raises(ValueError, match=r"signal\.bw is not a track"):
            sources.TrackStore([corpus.tracks[0], str(path)])

    def test___init___should_raise_when_a_source_is_missing(self, tmp_path, corpus):
        """Test that a channel at which nothing exists is refused at construction.

        Given:
            A channel set holding one real track and a path at which
            nothing exists.
        When:
            A store is built from it.
        Then:
            It should raise `ValueError` naming the path, as
            `quadrat.require_complete` refuses a missing track.
        """

        # Act & assert
        with pytest.raises(ValueError, match=r"absent\.parquet is not a track; there"):
            sources.TrackStore([corpus.tracks[0], str(tmp_path / "absent.parquet")])

    def test___init___should_accept_a_single_file_track(self, tmp_path):
        """Test that a real single-file track passes the content test.

        Given:
            A single-file track holding one position on ``chr1``.
        When:
            A store is built from it and a window over that position
            read.
        Then:
            It should answer the position's value there and zero
            elsewhere.
        """

        # Arrange
        path = builders.write_flat_track(tmp_path / "flat.parquet", [("chr1", 5, 2.0)])

        # Act
        window = sources.TrackStore([path]).window("chr1", 0, 8)

        # Assert
        assert window.numpy().tolist() == [[0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]]

    def test___init___should_accept_a_signal_source(self, corpus):
        """Test a store over a source given as one, beside a path.

        Given:
            A caller's own source of two channels, and a track's path
            after it.
        When:
            A store is built from the two and a window read.
        Then:
            It should read three channels: the source's two at the
            sites it answers, and the track's after them.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)

        # Act
        store = sources.TrackStore([source, corpus.tracks[0]])
        window = store.window("chr1", 8, 16).numpy()

        # Assert
        assert store.n_channels == 3
        numpy.testing.assert_array_equal(window[:2], own_dense(8, 16))
        numpy.testing.assert_array_equal(window[2], dense(CHANNEL_0, 8, 16))

    @pytest.mark.parametrize("fields, message", UNREADABLE_RECORDS, ids=UNREADABLE_IDS)
    def test___init___should_refuse_a_track_whose_signal_it_cannot_read(
        self, tmp_path, corpus, fields, message
    ):
        """Test that a channel no reader here can read is refused up front.

        Given:
            A channel set holding a complete track whose record names a
            signal no reader knows, or a known signal at the other's
            version.
        When:
            A store is built from it.
        Then:
            It should raise `ValueError` naming what is wrong with the
            record, rather than read its rows as some signal they may
            not be.
        """

        # Arrange
        root = builders.write_track(str(tmp_path / "t.track.parquet"), CHANNEL_0)
        builders.relabel_track(root, **fields)

        # Act & assert
        with pytest.raises(ValueError, match=message):
            sources.TrackStore([corpus.tracks[0], root])

    @pytest.mark.parametrize(
        "rewrite",
        [
            builders.cut_bigwig_before_index,
            builders.swap_bigwig_leaves,
            builders.move_bigwig_block_past_end,
        ],
        ids=["cut-before-index", "blocks-unsorted", "block-past-end"],
    )
    def test___init___should_raise_value_error_for_a_bigwig_figwig_refuses(
        self, tmp_path, rewrite
    ):
        """Test that a store verifies a bigWig's data index on construction.

        Given:
            A bigWig cut short where its data index begins, one whose
            index blocks are out of order, or one whose block lies past
            the end of the file, each of which figwig refuses on its
            first read.
        When:
            A store is built from it.
        Then:
            It should raise `ValueError` there, with the rest of the
            verification, rather than on some later window.
        """

        # Arrange
        path = rewrite(
            builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, BIGWIG_ROWS)
        )

        # Act & assert
        with pytest.raises(ValueError, match=r"s\.bw is not a bigWig that can be read"):
            sources.TrackStore([path])

    def test_n_channels_should_count_the_channels(self, store):
        """Test the channel count a store reports.

        Given:
            A store over two tracks.
        When:
            Its channel count is read.
        Then:
            It should be the source count, which is the height of
            every window it answers.
        """

        # Act & assert
        assert store.n_channels == 2

    def test_window_should_place_every_channel_at_its_own_positions(self, store):
        """Test a window against the rows the tracks were built from.

        Given:
            Two channels whose recorded positions interleave inside one
            interval.
        When:
            The window is read.
        Then:
            It should be the dense array those rows imply, each
            channel's values at its own offsets and zero everywhere
            else.
        """

        # Act
        window = store.window("chr1", 8, 16).numpy()

        # Assert
        assert tuple(window.shape) == (2, 8)
        assert numpy.array_equal(window[0], dense(CHANNEL_0, 8, 16))
        assert numpy.array_equal(window[1], dense(CHANNEL_1, 8, 16))

    def test_window_should_answer_zeros_for_a_contig_a_channel_lacks(self, store):
        """Test the read of a contig one channel never recorded.

        Given:
            A contig present in channel 0 and absent from channel 1.
        When:
            A window over it is read.
        Then:
            Channel 0 should carry its values and channel 1 should be
            all zero, rather than the read failing.

        A track holds a file only for the contigs it recorded, so a
        channel with nothing on a small unplaced contig is routine and
        is not a truncated channel; that case is `require_complete`'s.
        """

        # Act
        window = store.window("chr2", 0, 8).numpy()

        # Assert
        assert numpy.array_equal(window[0], numpy.array([0, 0, 0, 0, 0, 2, 0, 0]))
        assert window[1].sum() == 0

    def test_window_should_answer_zeros_outside_every_recorded_position(self, store):
        """Test an interval no channel recorded anything in.

        Given:
            An interval well away from every recorded position.
        When:
            The window is read.
        Then:
            It should be the right shape and all zero, so an empty
            window is a shape rather than an absence.
        """

        # Act
        window = store.window("chr1", 500, 520).numpy()

        # Assert
        assert tuple(window.shape) == (2, 20)
        assert window.sum() == 0

    def test_window_should_read_a_row_sitting_on_the_windows_start(self, edge_store):
        """Test the lower bound of the span a window covers.

        Given:
            A track whose rows include one at exactly the window's
            start.
        When:
            The window is read.
        Then:
            That row should be read, at column zero, because the span
            is closed at its start.
        """

        # Act
        window = edge_store.window("chr1", 8, 16).numpy()

        # Assert
        assert window[0][0] == 11.0

    def test_window_should_omit_a_row_sitting_on_the_windows_end(self, edge_store):
        """Test the upper bound of the span a window covers.

        Given:
            A track whose rows include one at exactly the window's end.
        When:
            The window is read.
        Then:
            That row should be absent and the window should hold only
            the two rows inside it, because the span is open at its
            end -- so the row at the end belongs to the next window and
            is not counted twice.
        """

        # Act
        window = edge_store.window("chr1", 8, 16).numpy()

        # Assert
        assert numpy.array_equal(
            window[0], numpy.array([11, 0, 0, 0, 3, 0, 0, 0], dtype=numpy.float32)
        )

    def test_window_should_total_a_position_recorded_twice(self, duplicate_store):
        """Test what a duplicated position reads as.

        Given:
            A track recording one position twice, with different
            values.
        When:
            A window covering it is read.
        Then:
            That column should hold the sum of the two, because a track
            promises one value per position and a reader that keeps one
            of them drops signal without saying so.

            `window_group_sums` totals both rows too, so a reader that
            kept one would leave three readers of one track answering
            two different numbers.
        """

        # Act
        window = duplicate_store.window("chr1", 8, 16).numpy()

        # Assert
        assert window[0][2] == 5.0
        assert window[0][4] == 3.0

    def test_window_should_add_a_position_recorded_twice_in_float32(self, tmp_path):
        """Test the width a duplicated position's values are added at.

        Given:
            A track of counts recording one position twice, with two
            values whose sum in ``float32`` is not their ``float64`` sum
            narrowed.
        When:
            A window covering it is read.
        Then:
            That column should hold the two added in ``float32``, as
            `quadrat.cache.WindowSignalCache` adds the two sites, so
            the two readers answer the same bytes.
        """

        # Arrange
        first, second = 0.64, 0.27
        expected = numpy.float32(first) + numpy.float32(second)
        assert expected != numpy.float32(first + second)
        path = builders.write_track(
            str(tmp_path / "t.track.parquet"),
            [("chr1", 10, first), ("chr1", 10, second)],
        )

        # Act
        window = sources.TrackStore([path]).window("chr1", 8, 12).numpy()

        # Assert
        assert (
            window[0].tobytes()
            == numpy.array([0.0, 0.0, expected, 0.0], dtype=numpy.float32).tobytes()
        )

    def test_window_should_read_zero_past_a_span_closing_on_its_contigs_last_base(
        self, last_base_spans
    ):
        """Test a coverage read past spans that end on their contigs' last bases.

        Given:
            A ``"span"`` track of records ending on each contig's last
            base.
        When:
            A window per contig reaching 30 bases past its end is read.
        Then:
            It should equal pysam's depth inside the contig and read
            zero past it, the closing event at the contig's length
            ending the coverage there.
        """

        # Arrange
        track, depth = last_base_spans
        store = sources.TrackStore([track])

        # Act
        windows = [
            store.window(chrom, length - 40, length + 30)
            for chrom, length in TWO_CONTIGS.items()
        ]

        # Assert
        for window, (chrom, length) in zip(windows, TWO_CONTIGS.items()):
            expected = numpy.concatenate((depth[chrom][length - 40 :], numpy.zeros(30)))
            numpy.testing.assert_array_equal(window[0].numpy(), expected)

    def test_window_should_answer_the_coverage_a_channel_of_deltas_sums_to(self, deltas):
        """Test the prefix sum a channel of coverage deltas is read through.

        Given:
            A track of coverage deltas for three spans, two overlapping
            and two abutting.
        When:
            Windows are read across, inside and beyond the spans, and one
        ending before the first of them.
        Then:
            It should answer the coverage those spans imply at every
            base, built here one base at a time, rather than the deltas.
        """

        # Arrange
        store = sources.TrackStore([deltas])

        # Act
        windows = {
            bounds: store.window("chr1", *bounds).numpy()[0]
            for bounds in [(0, 40), (16, 18), (25, 33), (34, 50), (-5, 12), (0, 5)]
        }

        # Assert
        for (start, end), window in windows.items():
            numpy.testing.assert_array_equal(
                window, coverage(SPANS, start, end, dtype=numpy.float32)
            )

    def test_window_should_read_counts_and_deltas_side_by_side(self, corpus, deltas):
        """Test that each channel is read as its own manifest declares.

        Given:
            A store over a channel of counts and a channel of coverage
            deltas.
        When:
            A window is read.
        Then:
            It should answer the counts as they are and the deltas as
            the coverage they sum to.
        """

        # Arrange
        store = sources.TrackStore([corpus.tracks[0], deltas])

        # Act
        window = store.window("chr1", 8, 24).numpy()

        # Assert
        numpy.testing.assert_array_equal(window[0], dense(CHANNEL_0, 8, 24))
        numpy.testing.assert_array_equal(
            window[1], coverage(SPANS, 8, 24, dtype=numpy.float32)
        )

    def test_window_should_answer_a_bigwigs_value_at_every_base(self, bigwig):
        """Test that a bigWig channel reads its intervals base by base.

        Given:
            A store over a bigWig holding a run of four bases and a
            single base on chr1.
        When:
            A window covering both and reaching past them is read.
        Then:
            It should answer each interval's value at every base it
            covers and zero at every base none covers.
        """

        # Arrange
        store = sources.TrackStore([bigwig])

        # Act
        window = store.window("chr1", 0, 20).numpy()

        # Assert
        numpy.testing.assert_array_equal(
            window[0], dense(builders.interval_bases(BIGWIG_ROWS), 0, 20)
        )

    def test_window_should_answer_zeros_for_a_contig_a_bigwig_lacks(self, tmp_path):
        """Test a window on a contig the bigWig does not name.

        Given:
            A bigWig naming chr1 only.
        When:
            A window on chr2 is read.
        Then:
            It should answer zeros, as a track answers for a contig it
            holds no row on.
        """

        # Arrange
        path = builders.write_bigwig(
            tmp_path / "s.bw", {"chr1": 1000}, [("chr1", 5, 9, 2.5)]
        )
        store = sources.TrackStore([path])

        # Act
        window = store.window("chr2", 0, 10).numpy()

        # Assert
        assert window.tolist() == [[0.0] * 10]

    def test_window_should_read_zero_where_a_bigwig_interval_is_nan(self, tmp_path):
        """Test a bigWig interval whose value is NaN.

        Given:
            A bigWig holding a NaN interval beside a finite one.
        When:
            A window over both is read.
        Then:
            It should read zero across the NaN interval, as a dense
            read through tangermeme does, and the finite value beside
            it.
        """

        # Arrange
        path = builders.write_bigwig(
            tmp_path / "s.bw",
            TWO_CONTIGS,
            [("chr1", 2, 4, float("nan")), ("chr1", 4, 5, 3.0)],
        )
        store = sources.TrackStore([path])

        # Act
        window = store.window("chr1", 0, 6).numpy()

        # Assert
        assert window.tolist() == [[0.0, 0.0, 0.0, 0.0, 3.0, 0.0]]

    def test_window_should_read_zero_past_the_end_of_a_bigwigs_contig(self, bigwig):
        """Test a window reaching past the last base of its contig.

        Given:
            A bigWig and a window that starts inside chr2 and ends past
            its last base.
        When:
            The window is read.
        Then:
            It should read zero past the end, where figwig answers NaN.
        """

        # Arrange
        store = sources.TrackStore([bigwig])
        end = TWO_CONTIGS["chr2"]

        # Act
        window = store.window("chr2", end - 2, end + 3).numpy()

        # Assert
        assert window.tolist() == [[0.0] * 5]

    def test_window_should_read_a_bigwig_and_a_track_side_by_side(self, corpus, bigwig):
        """Test that a bigWig and a track are each read as their own kind.

        Given:
            A store over a channel of counts and a bigWig.
        When:
            A window is read.
        Then:
            It should answer the counts as they are and the bigWig's
            intervals base by base, each in its own channel.
        """

        # Arrange
        store = sources.TrackStore([corpus.tracks[0], bigwig])

        # Act
        window = store.window("chr1", 4, 16).numpy()

        # Assert
        numpy.testing.assert_array_equal(window[0], dense(CHANNEL_0, 4, 16))
        numpy.testing.assert_array_equal(
            window[1], dense(builders.interval_bases(BIGWIG_ROWS), 4, 16)
        )

    def test_window_should_answer_zeros_for_a_bigwig_holding_no_data(self, tmp_path):
        """Test a bigWig channel that holds no interval.

        Given:
            A bigWig naming both contigs and holding no interval.
        When:
            A window on chr1 is read.
        Then:
            It should answer zeros rather than raise for the data index
            the file does not have.
        """

        # Arrange
        path = builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])

        # Act
        window = sources.TrackStore([path]).window("chr1", 0, 6).numpy()

        # Assert
        assert window.tolist() == [[0.0] * 6]

    def test_window_should_answer_no_column_for_an_empty_span_on_a_bigwig(self, bigwig):
        """Test an empty window on a bigWig channel.

        Given:
            A store over a bigWig.
        When:
            A window that starts where it ends is read.
        Then:
            It should answer one channel of no column, as a track does,
            rather than ask figwig for a read of no width.
        """

        # Act
        window = sources.TrackStore([bigwig]).window("chr1", 5, 5)

        # Assert
        assert tuple(window.shape) == (1, 0)

    def test_window_should_pad_a_bigwig_before_its_contigs_first_base(self, tmp_path):
        """Test a window on a bigWig that starts before base 0.

        Given:
            A bigWig, and the counts track holding the same values.
        When:
            A window from three bases before chr1's first base is read
            from each.
        Then:
            The two should be equal, zero before base 0 and the values
            after it, rather than the bigWig raising for a start figwig
            refuses.
        """

        # Arrange
        bigwig, track = builders.write_bigwig_and_track(
            tmp_path, TWO_CONTIGS, BIGWIG_ROWS
        )

        # Act
        from_bigwig = sources.TrackStore([bigwig]).window("chr1", -3, 10).numpy()
        from_track = sources.TrackStore([track]).window("chr1", -3, 10).numpy()

        # Assert
        numpy.testing.assert_array_equal(from_bigwig, from_track)
        assert from_bigwig[0, :3].tolist() == [0.0] * 3 and from_bigwig.sum() > 0

    def test_window_should_read_zero_from_a_bigwig_wholly_past_its_contigs_end(
        self, bigwig
    ):
        """Test a window on a bigWig that starts after its contig has ended.

        Given:
            A store over a bigWig.
        When:
            A window starting ten bases past chr2's last base is read.
        Then:
            It should read zeros.
        """

        # Arrange
        end = TWO_CONTIGS["chr2"]

        # Act
        window = sources.TrackStore([bigwig]).window("chr2", end + 10, end + 20)

        # Assert
        assert window.tolist() == [[0.0] * 10]

    def test_window_should_warn_of_nothing_on_a_contig_a_bigwig_lacks(self, tmp_path):
        """Test that a contig the bigWig does not name is read without a warning.

        Given:
            A bigWig naming chr1 alone, and every warning made an error.
        When:
            A window on chr2 is read.
        Then:
            It should answer zeros without warning, the contig check
            being `quadrat.loci.require_track_contigs`'s and not a
            warning per window.
        """

        # Arrange
        path = builders.write_bigwig(
            tmp_path / "s.bw", {"chr1": 1000}, [("chr1", 5, 9, 2.5)]
        )
        store = sources.TrackStore([path])

        # Act
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            window = store.window("chr2", 0, 4)

        # Assert
        assert window.tolist() == [[0.0] * 4]

    def test_window_should_open_its_own_bigwig_reader_after_a_pickle_round_trip(
        self, mocker, bigwig
    ):
        """Test that a restored store carries no bigWig reader from the original.

        Given:
            A store whose bigWig reader has already read a window.
        When:
            It is pickled, restored, and asked for a window.
        Then:
            It should open the bigWig again, once, so a worker reads
            the data index itself rather than receiving the parent's.
        """

        # Arrange
        store = sources.TrackStore([bigwig])
        store.window("chr1", 0, 20)
        opened = mocker.spy(figwig, "BigWigReader")

        # Act
        restored = pickle.loads(pickle.dumps(store))
        restored.window("chr1", 0, 20)
        restored.window("chr2", 0, 5)

        # Assert
        assert opened.call_count == 1

    def test_window_should_answer_a_bigwig_the_same_after_a_pickle_round_trip(
        self, bigwig
    ):
        """Test that a bigWig channel survives the crossing into a worker.

        Given:
            A store over a bigWig that has already read a window.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer the same values.
        """

        # Arrange
        store = sources.TrackStore([bigwig])
        expected = store.window("chr1", 0, 20).tolist()

        # Act
        restored = pickle.loads(pickle.dumps(store))

        # Assert
        assert restored.window("chr1", 0, 20).tolist() == expected

    @settings(FILE_BACKED, max_examples=25)
    @given(
        bases=bigwig_bases(199, 30),
        bounds=st.tuples(st.integers(0, 200), st.integers(0, 200)),
    )
    def test_window_should_equal_the_values_any_bigwig_holds(
        self, tmp_path_factory, bases, bounds
    ):
        """Test a bigWig channel against the values it was written with.

        Given:
            A bigWig holding any non-zero ``float32`` values in runs of
            one or more bases of chr1, and any window over them.
        When:
            The window is read.
        Then:
            It should equal the values written, base by base, and zero
            where none was.
        """

        # Arrange
        rows = bigwig_rows(bases)
        path = builders.write_bigwig(
            tmp_path_factory.mktemp("bw") / "s.bw", TWO_CONTIGS, rows
        )
        start, end = min(bounds), max(bounds)

        # Act
        window = sources.TrackStore([path]).window("chr1", start, end).numpy()

        # Assert
        numpy.testing.assert_array_equal(
            window[0], dense(builders.interval_bases(rows), start, end)
        )

    def test_window_should_answer_the_same_coverage_after_a_pickle_round_trip(
        self, deltas
    ):
        """Test that a channel of deltas survives the crossing into a worker.

        Given:
            A store over coverage deltas that has already read a window,
            so its sums are built.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer the same coverage.
        """

        # Arrange
        store = sources.TrackStore([deltas])
        expected = store.window("chr1", 0, 40).tolist()

        # Act
        restored = pickle.loads(pickle.dumps(store))

        # Assert
        assert restored.window("chr1", 0, 40).tolist() == expected

    @settings(FILE_BACKED, max_examples=25)
    @given(
        spans=st.lists(
            st.tuples(st.integers(0, 999), st.integers(1, 60)), min_size=0, max_size=20
        ),
        bounds=st.tuples(st.integers(-10, 1010), st.integers(-10, 1010)),
    )
    def test_window_should_equal_the_coverage_any_spans_imply(
        self, tmp_path, spans, bounds
    ):
        """Test the coverage read against an independently built array.

        Given:
            Any spans over one contig, overlapping, nested, abutting or
            repeated, written as the boundary events a pileup writes for
            them, and any window, including one reaching past the
            contig.
        When:
            A window is read over that span.
        Then:
            It should equal the coverage those spans imply, built here
            one base at a time.
        """

        # Arrange
        start, end = min(bounds), max(bounds)
        spans = [(lo, lo + width) for lo, width in spans]
        rows = [("chr1", lo, 1.0) for lo, _ in spans]
        rows += [("chr1", hi, -1.0) for _, hi in spans]
        path = str(tmp_path / "deltas.track.parquet")
        builders.write_track(path, rows, signal="coverage_deltas")
        store = sources.TrackStore([path])

        # Act
        window = store.window("chr1", start, end).numpy()

        # Assert
        numpy.testing.assert_array_equal(
            window[0], coverage(spans, start, end, dtype=numpy.float32)
        )

    @pytest.mark.parametrize("scale", [0.1, 1 / 3])
    def test_window_should_read_coverage_exactly_zero_where_every_span_has_ended(
        self, tmp_path, scale
    ):
        """Test the scale against the prefix sum, past and inside the spans.

        Given:
            Deltas ``+3, +2, +1, -1, -3, -2`` on six positions, written
            unscaled with a scale that is not a power of two.
        When:
            A window running from before the first delta to well past
            the last is read.
        Then:
            Every base past the last delta should be exactly ``0.0``,
            and every base inside should be the coverage times the
            scale, to ``float32`` precision.
        """

        # Arrange
        positions = [10, 12, 14, 16, 18, 20]
        rows = [
            ("chr1", pos, value)
            for pos, value in zip(positions, [3.0, 2.0, 1.0, -1.0, -3.0, -2.0])
        ]
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"),
            rows,
            signal="coverage_deltas",
            scale=scale,
        )
        expected = numpy.zeros(40, dtype=numpy.float64)
        for pos, value in zip(positions, [3, 2, 1, -1, -3, -2]):
            expected[pos:] += value

        # Act
        window = sources.TrackStore([path]).window("chr1", 0, 40).numpy()[0]

        # Assert
        assert (window[20:] == 0.0).all()
        numpy.testing.assert_allclose(window, expected * scale, rtol=1e-6)

    def test_window_should_read_positive_zero_where_coverage_is_zero_at_a_negative_scale(
        self, tmp_path
    ):
        """Test the sign of the zero read where no coverage is in force.

        Given:
            A coverage track of one span, recorded at a negative scale.
        When:
            A window running from before the span to past it is read.
        Then:
            Every base outside the span should read ``+0.0``, a base
            holding no coverage being no site rather than a level of
            zero times the scale, and every base inside the scale.
        """

        # Arrange
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"),
            [("chr1", 10, 1.0), ("chr1", 20, -1.0)],
            signal="coverage_deltas",
            scale=-0.5,
        )

        # Act
        window = sources.TrackStore([path]).window("chr1", 0, 30).numpy()[0]

        # Assert
        assert (
            window.tobytes()
            == numpy.array(
                [0.0] * 10 + [-0.5] * 10 + [0.0] * 10, dtype=numpy.float32
            ).tobytes()
        )

    def test_window_should_read_coverage_across_checkpoints(self, tmp_path):
        """Test windows whose prefix runs back past several checkpoints.

        Given:
            A coverage track of 15,000 seeded spans, i.e., 30,000 delta
            rows on one contig and so several row groups' worth of
            checkpoints.
        When:
            Windows are read before, across and after checkpoint
            boundaries, and past the last span.
        Then:
            Each should equal the coverage the spans imply, built here
            with numpy.
        """

        # Arrange
        rng = numpy.random.default_rng(10)
        starts = rng.integers(0, 200_000, 15_000)
        ends = starts + rng.integers(1, 300, 15_000)
        rows = [("chr1", int(lo), 1.0) for lo in starts]
        rows += [("chr1", int(hi), -1.0) for hi in ends]
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"), rows, signal="coverage_deltas"
        )
        expected = numpy.zeros(201_000, dtype=numpy.float64)
        numpy.add.at(expected, starts, 1)
        numpy.add.at(expected, ends, -1)
        expected = numpy.cumsum(expected)
        store = sources.TrackStore([path])
        bounds = [(0, 500), (66_000, 68_000), (133_000, 133_400), (199_800, 201_000)]

        # Act
        windows = [store.window("chr1", lo, hi).numpy()[0] for lo, hi in bounds]

        # Assert
        for (lo, hi), window in zip(bounds, windows):
            numpy.testing.assert_array_equal(window, expected[lo:hi])

    def test_window_should_read_a_rewritten_contig_rather_than_rows_it_held(
        self, tmp_path
    ):
        """Test that a store holds checkpoints of a coverage contig and not its rows.

        Given:
            A coverage track of three row groups of alternating ``+1``
            and ``-1`` deltas on one contig, a store that has read a
            window in the first row group, and the contig's file then
            rewritten in place with every delta negated, which keeps
            every row group's positions and total and so every
            checkpoint the store took.
        When:
            A window in the last row group is read.
        Then:
            It should read the rewritten deltas, ``-1`` where the
            original read ``1``, because each window's deltas are read
            from the file rather than from rows the store kept.
        """

        # Arrange
        rows = [
            ("chr1", pos, 1.0 if pos % 2 == 0 else -1.0)
            for pos in range(3 * tables.ROW_GROUP_SIZE)
        ]
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"), rows, signal="coverage_deltas"
        )
        store = sources.TrackStore([path])
        store.window("chr1", 100, 104)
        builders.track_rows_frame(
            [(chrom, pos, -value) for chrom, pos, value in rows]
        ).write_parquet(
            tables.track_chrom_path(path, "chr1"),
            row_group_size=tables.ROW_GROUP_SIZE,
            statistics=True,
        )

        # Act
        window = store.window("chr1", 25_000, 25_004)

        # Assert
        assert window[0].tolist() == [-1.0, 0.0, -1.0, 0.0]

    def test_window_should_read_coverage_whose_deltas_repeat_across_a_row_group(
        self, tmp_path
    ):
        """Test checkpoints over a position recorded across a row-group boundary.

        Given:
            A coverage track recording one position more times than a
            row group holds, then a second position as many times, so
            two checkpoints fall on each.
        When:
            Windows are read before, between and after the two.
        Then:
            Each should read the coverage every delta implies: zero
            before the first, their count between, and zero after the
            second.
        """

        # Arrange
        repeats = tables.ROW_GROUP_SIZE + 5
        rows = [("chr1", 100, 1.0)] * repeats + [("chr1", 200, -1.0)] * repeats
        path = builders.write_track(
            str(tmp_path / "d.track.parquet"), rows, signal="coverage_deltas"
        )
        store = sources.TrackStore([path])

        # Act
        windows = [
            store.window("chr1", lo, hi).numpy()[0]
            for lo, hi in ((90, 110), (150, 160), (195, 205))
        ]

        # Assert
        assert windows[0].tolist() == [0.0] * 10 + [float(repeats)] * 10
        assert windows[1].tolist() == [float(repeats)] * 10
        assert windows[2].tolist() == [float(repeats)] * 5 + [0.0] * 5

    def test_window_should_refuse_a_span_that_runs_backwards(self, store):
        """Test a window whose end is before its start.

        Given:
            A span given back to front.
        When:
            The window is read.
        Then:
            It should refuse, naming this reader and the contig,
            because numpy refuses the negative width on its own and
            names neither -- in a module where every other refusal
            names both.
        """

        # Act & assert
        with pytest.raises(ValueError, match=r"TrackStore\.window.*on 'chr1'"):
            store.window("chr1", 20, 10)

    def test_window_should_answer_float32_whatever_the_file_holds(self, store):
        """Test the dtype a window carries.

        Given:
            Tracks whose values are stored as Float64, which is what
            the format writes.
        When:
            A window is read.
        Then:
            It should be ``float32``, because narrowing is free in
            memory and the format deliberately does not narrow on disk.
        """

        # Act & assert
        assert store.window("chr1", 8, 16).dtype is torch.float32

    def test_window_should_answer_the_same_after_a_pickle_round_trip(self, store):
        """Test that a store survives the crossing into a worker.

        Given:
            A store that has already read a window, so its scan plans
            are built.
        When:
            It is pickled, restored, and asked again.
        Then:
            It should answer identically, so a dataset handed to a
            worker reads what the dataset in the parent would have.

        Current polars pickles a scan plan, so this passes whether or
        not the plans are dropped. That they are dropped is the next
        test's claim, and the two are separate because only one of them
        would survive polars making a plan unpicklable again.
        """

        # Arrange
        expected = store.window("chr1", 8, 16).tolist()

        # Act
        restored = pickle.loads(pickle.dumps(store))

        # Assert
        assert restored.window("chr1", 8, 16).tolist() == expected

    def test_window_should_rebuild_its_plans_after_a_pickle_round_trip(
        self, mocker, store
    ):
        """Test that a restored store carries no plan from the original.

        Given:
            A store whose plan for a contig is already built.
        When:
            It is pickled, restored, and asked for that same contig.
        Then:
            It should build the plan again -- one new Parquet scan per
            channel -- so a parent's cache is not shipped into every
            worker for plans the worker may never ask for.

        This holds the pruning and the restore jointly, not either one:
        each is sufficient by itself, so removing one leaves this
        passing and removing both fails it. See
        ``ProcessLocalHandles``.
        """

        # Arrange
        store.window("chr1", 8, 16)
        restored = pickle.loads(pickle.dumps(store))
        scanned = mocker.spy(polars, "scan_parquet")

        # Act
        restored.window("chr1", 8, 16)

        # Assert
        assert scanned.call_count == store.n_channels

    @settings(FILE_BACKED, max_examples=25)
    @given(rows=track_rows, bounds=st.tuples(st.integers(0, 999), st.integers(0, 999)))
    def test_window_should_equal_the_dense_array_any_rows_imply(
        self, tmp_path, rows, bounds
    ):
        """Test the window read against an independently built array.

        Given:
            Any rows over one contig, including duplicate positions, and
            any span inside that contig.
        When:
            A window is read over that span.
        Then:
            It should equal the dense row those rows imply, built here
            rather than read, with duplicates summed.

        One property rather than a case per shape: the reader's whole
        contract is that it answers what the file holds at coordinates, so
        the arithmetic worth testing over a wide domain is which rows fall
        inside the span and where they land.
        """

        # Arrange
        start, end = min(bounds), max(bounds)
        path = str(tmp_path / "property.track.parquet")
        builders.write_track(path, [("chr1", pos, value) for pos, value in rows])
        store = sources.TrackStore([path])
        expected = numpy.zeros(end - start, dtype=numpy.float64)
        for pos, value in rows:
            if start <= pos < end:
                expected[pos - start] += value
        expected = expected.astype(numpy.float32)

        # Act
        window = store.window("chr1", start, end).numpy()

        # Assert
        assert tuple(window.shape) == (1, end - start)
        assert numpy.allclose(window[0], expected, rtol=1e-5, atol=1e-5)

    def test_window_should_add_a_position_recorded_three_times_as_the_window_cache_does(
        self,
    ):
        """Test that every reader adds repeated sites in one order.

        Given:
            A track of counts recording one position three times, with
            values whose `float32` sum depends on the order they are added
            in.
        When:
            The window is read from a window cache built over the track, by
            coordinate, and from the source as it is drawn.
        Then:
            All three should answer the same bytes.
        """

        # Arrange
        windows = window_frame([("chr1", 0, 10)])
        source = sources.TrackSource(repeated_counts())

        # Act
        cached = cache.WindowSignalCache.build(windows, [source], residency="memory")
        drawn = dynamic.SourceWindows([source], ["chr1"], [0], [10])
        stored = sources.TrackStore([source])

        # Assert
        expected = cached.window(0, 0, 10).numpy().tobytes()
        assert drawn.window(0, 0, 10).numpy().tobytes() == expected
        assert stored.window("chr1", 0, 10).numpy().tobytes() == expected
