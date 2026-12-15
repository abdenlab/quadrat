"""Tests for the window cache: its grouping, totals, draws and store.

In order: the shared validators and the memory budget; the grouping,
which turns a track set and a window set into the layout, and the
pooled totals the loader's count filters weigh; the draw, which
`TestSiteReader` runs over a grouping held in memory and over a filled
`quadrat.cache.WindowSignalCache` alike, so the two holders answer
every draw the same; the cache directory, the reference hash and the
joint windows a store is found by and laid out over; and last
`TestWindowSignalCache`, the store itself: opening, resuming and
refusing one; answering what its reader answers, totals included;
serving filled windows without the alignments, the tracks or the
bigWigs they were read from; mending what a crash leaves; reading a
store it cannot write or lock; releasing its file; and one store filled
by several processes at once. A crash, and a store recording other
counts, are set up through the store's files, whose layout
`quadrat.cache.WindowSignalCache` states. Its readers and windows are
those of ``tests/test_dynamic.py``, which pins the reader it fills
from.

The contract running through all of them is that the grouped form
describes the same signal a coordinate read describes. So the central
assertion is a cross-check rather than a golden array: densify what
the grouping returns and compare it against `quadrat.sources.TrackStore`,
window by window. One path scatters each source's sites by coordinate,
the other spills and merges them by window, and agreement is a
statement about both.

`TrackStore` is the oracle, rather than a second writer of the same
layout, because two writers can share a mistake and agree on it; a
reader that never sees the layout cannot.

Two things are easy to get wrong here. A window's bounds are
half-open, and no row in the corpus above sits on an edge of any
window the rest of the suite asks for, so `EDGE_ROWS` and the two
tests over it are what keep either bound from moving a base unnoticed.
And a draw takes a jitter, a length and a mirror; each is covered
alone, and the combinations are covered by the mirroring property
among the `window` tests of `TestSiteReader`, because the mirror
absorbing the jitter a second time is a mistake no single-input
example can see.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import errno
import gc
import hashlib
import json
import multiprocessing
import os
import pathlib
import pickle
import shutil
import stat
import sys
import time

import figwig
import numpy
import polars
import pytest
import torch
from hypothesis import example, given, settings
from hypothesis import strategies as st

import quadrat
from quadrat import Aggregate, cache, dynamic, managed, sources
from quadrat.pileup import plan
from tests import (
    FILE_BACKED,
    SPANS,
    TWO_CONTIGS,
    UNREADABLE_IDS,
    UNREADABLE_RECORDS,
    WORKER_TIMEOUT,
    bigwig_bases,
    bigwig_rows,
    builders,
    coverage,
    pile_up_spans,
    quadrat_tables,
    run_child,
    window_frame,
)
from tests.test_dynamic import (
    WIDTH,
    WINDOWS,
    file_sources,
    reader_over,
    windows_over,
    write_signal_files,
)

# Channel 0 puts two rows inside one window and one on a second
# contig; channel 1 interleaves with channel 0 inside that window and
# records nothing on the second contig.
CHANNEL_0 = [("chr1", 10, 1.0), ("chr1", 12, 3.0), ("chr1", 400, 7.0), ("chr2", 5, 2.0)]


CHANNEL_1 = [("chr1", 11, 5.0)]


# Rows sitting exactly on a window's bounds. The span is half-open, so
# the row at the start is grouped and the row at the end is not, and no
# row in the channels above touches an edge of any window the suite
# asks for -- which leaves the grouping's two searches and both of
# the loader's pooled totals' free to move a base unnoticed.
EDGE_ROWS = [("chr1", 8, 11.0), ("chr1", 12, 3.0), ("chr1", 16, 13.0)]


# One position recorded twice, which the format does not promise and
# nothing rejects. Every reader of a track has to answer one total for
# it, so this is the corpus each reader is checked over.
DUPLICATE_ROWS = [("chr1", 10, 1.0), ("chr1", 10, 4.0), ("chr1", 12, 3.0)]


# Intervals a bigWig holds over both contigs: runs of several bases, a
# single base, one run abutting another, and one ending on chr1's last
# base. Values are exact in ``float32``.
BIGWIG_ROWS = [
    ("chr1", 6, 11, 1.5),
    ("chr1", 11, 12, 4.0),
    ("chr1", 300, 340, 0.25),
    ("chr1", 990, 1000, 0.5),
    ("chr2", 0, 3, 2.25),
]


@pytest.fixture(scope="module")
def corpus(corpus_factory):
    return corpus_factory(
        "cache",
        TWO_CONTIGS,
        tracks=[CHANNEL_0, CHANNEL_1],
        in_window=60,
        out_window=30,
        max_jitter=6,
    )


@pytest.fixture(scope="module")
def three_channel(corpus_factory):
    return corpus_factory(
        "cache-three",
        TWO_CONTIGS,
        tracks=[CHANNEL_0, CHANNEL_1, [("chr1", 13, 9.0)]],
    )


@pytest.fixture(scope="module")
def edges(corpus_factory):
    return corpus_factory("cache-edges", TWO_CONTIGS, tracks=[EDGE_ROWS])


@pytest.fixture(scope="module")
def duplicates(corpus_factory):
    return corpus_factory("cache-duplicates", TWO_CONTIGS, tracks=[DUPLICATE_ROWS])


# The span pileup's scale: not a power of two, so a scale applied
# before the prefix sum would leave residue where coverage has ended.
SPAN_SCALE = 1 / 3


@pytest.fixture(scope="module")
def deltas(delta_track):
    """`tests.DELTA_ROWS` as a one-channel coverage track at a scale of a half."""

    return delta_track(0.5)


@pytest.fixture(scope="module")
def span_pileup(span_corpus, pysam):
    """`tests.pile_up_spans` over the shared span corpus at `SPAN_SCALE`."""

    return pile_up_spans(span_corpus, "cache-span", pysam, SPAN_SCALE)


def span_windows(chrom_sizes, width, step):
    """Return overlapping windows tiling every contig, some reaching past its end."""

    return window_frame(
        [
            (chrom, start, start + width)
            for chrom, size in chrom_sizes.items()
            for start in range(-width // 2, size, step)
        ]
    )


# Spans over the shared corpus's first contig, as a ``"span"`` pileup
# would record them: overlapping, nested, abutting or repeated, and at
# least one, since a track with no rows has no file to read.
span_sets = st.lists(
    st.tuples(st.integers(0, 500), st.integers(1, 60)), min_size=1, max_size=12
)


def span_track(tmp_path_factory, spans):
    """Write ``(start, width)`` spans as one coverage track, and return it with the spans."""

    spans = [(lo, lo + width) for lo, width in spans]
    rows = [("chr1", lo, 1.0) for lo, _ in spans] + [
        ("chr1", hi, -1.0) for _, hi in spans
    ]
    path = builders.write_track(
        str(tmp_path_factory.mktemp("coverage-any") / "d.track.parquet"),
        rows,
        signal="coverage_deltas",
    )
    return path, spans


@pytest.fixture
def duplicate_tracks(duplicates):
    pytest.importorskip("polars_bio")
    return duplicates.tracks


@pytest.fixture
def edge_tracks(edges):
    pytest.importorskip("polars_bio")
    return edges.tracks


@pytest.fixture
def tracks(corpus):
    pytest.importorskip("polars")
    pytest.importorskip("polars_bio")
    return corpus.tracks


def shaped_track(shape, path, rows):
    """Return one channel's rows in one of the four shapes a reader takes."""

    if shape == "directory":
        return builders.write_track(str(path) + quadrat.TRACK_SUFFIX, rows)
    flat = builders.write_flat_track(str(path) + ".parquet", rows)
    if shape == "single_file":
        return flat
    eager = polars.read_parquet(flat)
    return eager if shape == "eager" else eager.lazy()


def densify(grouped, windows, columns=("sig_start", "sig_end")):
    """Return the dense array per window that a grouped result describes."""

    offsets, pos, val, chan, n_channels = grouped
    lo, hi = columns
    out = []
    for index, (start, end) in enumerate(zip(windows[lo], windows[hi])):
        window = numpy.zeros((n_channels, int(end) - int(start)), dtype=numpy.float32)
        a, b = int(offsets[index]), int(offsets[index + 1])
        numpy.add.at(window, (chan[a:b], pos[a:b]), val[a:b])
        out.append(window)
    return out


# Windows inside the shared corpus's first contig, as a locus set will
# present them: any count including none, any span including empty.
window_sets = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=600), st.integers(min_value=0, max_value=600)
    ),
    min_size=0,
    max_size=8,
)


# Windows over chr1 at two widths, starting anywhere from before its
# first base to past its last, so a read is shifted, cut by the
# contig's end, or wholly outside it.
chr1_window_frames = st.lists(
    st.tuples(st.integers(-50, 1100), st.sampled_from([7, 40])), max_size=12
).map(lambda rows: window_frame([("chr1", lo, lo + width) for lo, width in rows]))


# Windows over a few contigs in any interleaving, as rows a window
# frame is built from: any count including none.
contig_window_rows = st.lists(
    st.tuples(
        st.sampled_from(["chr1", "chr2", "chr10", "chrX"]),
        st.integers(min_value=0, max_value=600),
        st.integers(min_value=0, max_value=600),
    ),
    max_size=40,
)


def mixed_tracks(root):
    """Write one channel of each kind a grouping reads, and return them in channel order.

    Counts at distinct positions; counts recording every fourth
    position twice; coverage deltas of overlapping spans; and a bigWig
    of runs. Every value is drawn from a fixed seed, so the same root
    holds the same bytes.
    """

    rng = numpy.random.default_rng(32)
    counts = builders.scattered_rows(TWO_CONTIGS, 11)
    repeated = builders.scattered_rows(TWO_CONTIGS, 12)
    repeated = repeated + [(c, p, v + 1.0) for c, p, v in repeated[::4]]
    spans = [
        (chrom, int(lo), int(lo) + int(width))
        for chrom, size in TWO_CONTIGS.items()
        for lo, width in zip(
            rng.integers(0, size - 60, size // 20), rng.integers(1, 60, size // 20)
        )
    ]
    deltas = [(chrom, lo, 1.0) for chrom, lo, _ in spans] + [
        (chrom, hi, -1.0) for chrom, _, hi in spans
    ]
    runs = []
    for chrom, size in TWO_CONTIGS.items():
        edges = numpy.unique(rng.integers(0, size, size // 8))
        for lo, hi in zip(edges[:-1:2], edges[1::2]):
            runs.append((chrom, int(lo), int(hi), float(rng.integers(1, 9)) / 4))
    return [
        builders.write_track(str(root / "c.track.parquet"), counts),
        builders.write_track(str(root / "r.track.parquet"), repeated),
        builders.write_track(
            str(root / "d.track.parquet"), deltas, signal="coverage_deltas", scale=0.5
        ),
        builders.write_bigwig(str(root / "b.bw"), TWO_CONTIGS, runs),
    ]


def mixed_windows():
    """Return the peak and negative windows `mixed` is built over.

    Overlapping windows of two widths over both contigs, some reaching
    past either end, as peaks; wider windows at another step as
    negatives. Input bounds are seven bases wider on each side.
    """

    peaks = [
        (chrom, start, start + width)
        for width, step in ((150, 97), (40, 61))
        for chrom, size in TWO_CONTIGS.items()
        for start in range(-width // 2, size, step)
    ]
    negatives = [
        (chrom, start, start + 150)
        for chrom, size in TWO_CONTIGS.items()
        for start in range(13, size, 211)
    ]
    return bounded_windows(peaks, margin=7), bounded_windows(negatives, margin=7)


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """`mixed_tracks` written once, beside the joint windows of `mixed_windows`."""

    pytest.importorskip("polars_bio")
    root = tmp_path_factory.mktemp("cache-mixed")
    peaks, negatives = mixed_windows()
    return mixed_tracks(root), cache.joint_windows(peaks, negatives)


@pytest.fixture(scope="module")
def many_bigwigs(tmp_path_factory):
    """33 bigWig channels, one more than a group of readers holds, and the counts tracks of their values."""

    pytest.importorskip("polars_bio")
    root = tmp_path_factory.mktemp("cache-many-bigwigs")
    rows = [
        [
            ("chr1", 5 + channel, 9 + 2 * channel, 1.0 + channel),
            ("chr2", channel, channel + 1, 0.5),
        ]
        for channel in range(33)
    ]
    bigwigs = builders.write_bigwigs(root, TWO_CONTIGS, rows)
    tracks = [
        builders.write_track(
            str(root / "t{}.track.parquet".format(index)), builders.interval_bases(row)
        )
        for index, row in enumerate(rows)
    ]
    return bigwigs, tracks


def store_over(channels, sequences, directory, windows=WINDOWS):
    """Return a `quadrat.cache.WindowSignalCache` over ``windows``, opened under ``directory``."""

    return cache.WindowSignalCache.open(
        reader_over(channels, sequences, windows), str(directory)
    )


def fill_every_window(store):
    """Read every window of a store once, at a jitter of 0, and return how many."""

    for index in range(store.n_windows):
        store.window(index, 0, WIDTH)
    return store.n_windows


#: What holds a window set's sites for the draw tests: their grouping in
#: memory, or a `quadrat.cache.WindowSignalCache` filled from the sources.
HOLDERS = ("grouped", "store")


def reader_of(windows, tracks, holder="grouped", tmp_path_factory=None):
    """Return a reader of ``tracks`` over ``windows``, held as ``holder`` names: grouped, or a filled store.

    A store is made in a directory of its own from ``tmp_path_factory``,
    which pytest removes; a hypothesis test can take it, as it cannot
    take a fixture made afresh for each example.
    """

    if holder == "grouped":
        return builders.grouped(windows, tracks)
    reader = builders.source_windows(windows, tracks)
    directory = str(tmp_path_factory.mktemp("store"))
    store = cache.WindowSignalCache.open(reader, directory, scratch=True)
    store.fill()
    return store


def group_sums(
    windows, tracks, channel_group_sizes, bound_columns=("sig_start", "sig_end")
):
    """Return each window's totals pooled into channel groups, as the loader's filters weigh them.

    Read through a `quadrat.dynamic.SourceWindows` over the tracks'
    sources and pooled by `quadrat.cache.pooled_totals`, as the loader
    totals its windows.
    """

    reader = builders.source_windows(windows, tracks, bound_columns)
    return cache.pooled_totals(
        reader.totals(range(len(windows))), reader.source.sources, channel_group_sizes
    )


class SerialSource(sources.SignalSource):
    """A one-channel source that is read one at a time and holds nothing."""

    @property
    def n_channels(self):
        return 1


class ConcurrentSource(SerialSource):
    """A one-channel source that may be read beside others."""

    concurrent = True


def assert_same_arrays(left, right):
    """Assert two grouped results hold the same arrays, at the same dtypes, and channel count."""

    for a, b in zip(left[:4], right[:4]):
        assert a.dtype == b.dtype
        numpy.testing.assert_array_equal(a, b)
    assert left[4] == right[4]


@settings(deadline=None, max_examples=100)
@given(data=st.data(), size=st.integers(1, 2**40))
@pytest.mark.parametrize("kind", [int, numpy.int64], ids=["int", "int64"])
def test_require_index_should_answer_an_index_in_range_as_an_int(kind, data, size):
    """Test the range rule on the indexes it admits.

    Given:
        Any row count, and any index in ``range(size)``, as a Python
        `int` and as a numpy one.
    When:
        The index is required to index that many rows.
    Then:
        It should be answered as the same value, a Python `int`.
    """

    # Arrange
    index = data.draw(st.integers(0, size - 1))

    # Act
    answered = cache.require_index("row", kind(index), size, "the rows")

    # Assert
    assert answered == index
    assert type(answered) is int


@settings(deadline=None, max_examples=100)
@given(data=st.data(), size=st.integers(0, 2**40))
@pytest.mark.parametrize("kind", [int, numpy.int64], ids=["int", "int64"])
def test_require_index_should_refuse_an_index_out_of_range(kind, data, size):
    """Test the range rule on the indexes it refuses.

    Given:
        Any row count, and any index outside ``range(size)``, negative
        or not less than it, as a Python `int` and as a numpy one.
    When:
        The index is required to index that many rows.
    Then:
        It should raise `IndexError` naming the label, never reading a
        negative index from the end.
    """

    # Arrange
    index = data.draw(
        st.one_of(st.integers(-(2**62), -1), st.integers(size, size + 2**40))
    )

    # Act & assert
    with pytest.raises(IndexError, match="row must be in range"):
        cache.require_index("row", kind(index), size, "the rows")


@settings(deadline=None, max_examples=200)
@given(
    value=st.one_of(
        st.integers(0, 2**70),
        st.integers(0, 2**63 - 1).map(numpy.int64),
        st.integers(0, 2**31 - 1).map(numpy.int32),
    )
)
def test_require_index_should_answer_any_integer_as_an_equal_int(value):
    """Test the integer rule on every integer it admits.

    Given:
        Any non-negative Python integer, past any fixed width included,
        and any numpy ``int64`` or ``int32``.
    When:
        It is required to index more rows than any value drawn.
    Then:
        It should be answered equal, as a plain `int`.
    """

    # Act
    answered = cache.require_index("row", value, 2**71)

    # Assert
    assert answered == value
    assert type(answered) is int


@pytest.mark.parametrize("index", [True, numpy.bool_(False), 1.0, "1"], ids=repr)
def test_require_index_should_raise_type_error_when_not_an_integer(index):
    """Test the integer rule on values that are not integers.

    Given:
        A ``bool``, a numpy ``bool``, a float and a string.
    When:
        Each is required to index ten rows.
    Then:
        It should raise `TypeError` naming the label, before the range
        is tested.
    """

    # Act & assert
    with pytest.raises(TypeError, match="row must be an integer"):
        cache.require_index("row", index, 10)


def test_require_index_should_leave_the_rows_unnamed_when_of_is_none():
    """Test the refusal's message when the rows have no name.

    Given:
        A row count and no name for the rows.
    When:
        An index past the last row is required.
    Then:
        It should raise `IndexError` naming the range and the index,
        with nothing between them.
    """

    # Act & assert
    with pytest.raises(IndexError, match=r"^row must be in range\(0, 2\); got 5\.$"):
        cache.require_index("row", 5, 2)


def test_require_windows_should_accept_a_polars_frame():
    """Test the windows check on the one type it admits.

    Given:
        A polars frame of windows.
    When:
        It is required to be one.
    Then:
        It should raise nothing.
    """

    # Act & assert
    assert cache.require_windows("reader", window_frame([("chr1", 8, 16)])) is None


def test_require_windows_should_raise_type_error_naming_the_caller_and_the_type():
    """Test the windows check on a frame of another library.

    Given:
        A pandas frame of windows and the name of the function it was
        given to.
    When:
        It is required to be a polars frame.
    Then:
        It should raise `TypeError` naming that function and the type
        it got.
    """

    # Arrange
    pandas = pytest.importorskip("pandas")
    windows = pandas.DataFrame({"chrom": ["chr1"], "sig_start": [8], "sig_end": [16]})

    # Act & assert
    with pytest.raises(
        TypeError, match=r"^reader takes a polars DataFrame of windows\. Got DataFrame\."
    ):
        cache.require_windows("reader", windows)


def test_window_columns_should_group_interleaved_rows_by_contig_name():
    """Test the decomposition of a window set whose contigs alternate.

    Given:
        Five windows on ``chr2``, ``chr1``, ``chr2``, ``chr10`` and
        ``chr1``, in that row order.
    When:
        The window set is decomposed.
    Then:
        It should answer the bounds of every window as ``int64`` in row
        order, and pair ``chr1`` with rows 1 and 4, ``chr10`` with row
        3 and ``chr2`` with rows 0 and 2, in that order.
    """

    # Arrange
    windows = window_frame(
        [
            ("chr2", 0, 10),
            ("chr1", 20, 30),
            ("chr2", 40, 50),
            ("chr10", 60, 70),
            ("chr1", 80, 90),
        ]
    )

    # Act
    starts, ends, groups = cache.window_columns(windows, ("sig_start", "sig_end"))

    # Assert
    assert starts.dtype == numpy.int64 and ends.dtype == numpy.int64
    assert starts.tolist() == [0, 20, 40, 60, 80]
    assert ends.tolist() == [10, 30, 50, 70, 90]
    assert [(str(chrom), rows.tolist()) for chrom, rows in groups] == [
        ("chr1", [1, 4]),
        ("chr10", [3]),
        ("chr2", [0, 2]),
    ]


def test_window_columns_should_answer_no_groups_for_no_windows():
    """Test the decomposition of a window set with no window in it.

    Given:
        A window frame with no rows.
    When:
        The window set is decomposed.
    Then:
        It should answer empty ``int64`` bounds and no groups.
    """

    # Arrange
    windows = window_frame([])

    # Act
    starts, ends, groups = cache.window_columns(windows, ("sig_start", "sig_end"))

    # Assert
    assert starts.dtype == numpy.int64 and ends.dtype == numpy.int64
    assert (len(starts), len(ends)) == (0, 0)
    assert groups == []


@settings(max_examples=100, deadline=None)
@given(rows=contig_window_rows)
def test_window_columns_should_partition_the_rows_by_contig_for_any_window_set(rows):
    """Test the grouping's invariants over any window set.

    Given:
        Any number of windows, including none, over a few contigs in
        any interleaving.
    When:
        The window set is decomposed.
    Then:
        Every group should hold ascending row indices of windows on its
        own contig, the groups should run in ascending order of contig
        name, each contig should appear once, and together the groups
        should hold every row exactly once.
    """

    # Arrange
    windows = window_frame(rows)

    # Act
    _, _, groups = cache.window_columns(windows, ("sig_start", "sig_end"))

    # Assert
    names = [str(chrom) for chrom, _ in groups]
    assert names == sorted(set(names))
    for chrom, indices in groups:
        assert indices.tolist() == sorted(indices.tolist())
        assert all(rows[index][0] == str(chrom) for index in indices)
    held = [int(index) for _, indices in groups for index in indices]
    assert sorted(held) == list(range(len(rows)))


@pytest.mark.parametrize("world_size", [None, 1, 4])
def test_resolve_memory_budget_should_answer_a_budget_given_as_it_is(
    machine, monkeypatch, world_size
):
    """Test a budget the caller gives.

    Given:
        A budget of 3,000,000 bytes, any number of ranks, four ranks on
        this node by ``LOCAL_WORLD_SIZE``, and ``QUADRAT_MEMORY_BUDGET``
        stating 6 GiB.
    When:
        It is resolved.
    Then:
        It should answer the budget undivided, it being this process's
        own, and over the variable.
    """

    # Arrange
    machine(8, 64 * 2**30, cgroup=8 * 2**30)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("QUADRAT_MEMORY_BUDGET", "6G")

    # Act
    resolved = cache.resolve_memory_budget(3_000_000, world_size)

    # Assert
    assert resolved == 3_000_000


@pytest.mark.parametrize(
    "world_size, variables, ranks",
    [
        (None, {}, 1),
        (1, {"LOCAL_WORLD_SIZE": "4"}, 1),
        (4, {"LOCAL_WORLD_SIZE": "2", "SLURM_NTASKS_PER_NODE": "3"}, 2),
        (4, {"SLURM_NTASKS_PER_NODE": "3"}, 3),
        (4, {"SLURM_TASKS_PER_NODE": "2(x2)"}, 2),
        (7, {"SLURM_TASKS_PER_NODE": "1,2(x3)"}, 2),
        (4, {"LOCAL_WORLD_SIZE": "2x", "SLURM_NTASKS_PER_NODE": "\u0663"}, 4),
        (4, {}, 4),
        (2, {"LOCAL_WORLD_SIZE": "8"}, 2),
        (4, {"LOCAL_WORLD_SIZE": "none", "SLURM_NTASKS_PER_NODE": "0"}, 4),
    ],
)
def test_resolve_memory_budget_should_divide_the_node_budget_among_its_ranks(
    machine, monkeypatch, world_size, variables, ranks
):
    """Test the budget each rank on a node takes when none is given.

    Given:
        A pinned 8 GiB allocation, no budget, and one rank or several,
        with the ranks on this node stated by ``LOCAL_WORLD_SIZE``, by
        ``SLURM_NTASKS_PER_NODE``, by ``SLURM_TASKS_PER_NODE`` with one
        count or several, by more than one, by none, by more than the
        ranks there are, or by values that state no whole count.
    When:
        It is resolved.
    Then:
        It should answer `quadrat.pileup.plan.memory_budget` divided by
        ``LOCAL_WORLD_SIZE``, else ``SLURM_NTASKS_PER_NODE``, else the
        largest count of ``SLURM_TASKS_PER_NODE``, else the ranks there
        are, never by more than those, reading only whole ASCII counts,
        and undivided for one rank.
    """

    # Arrange
    machine(8, 64 * 2**30, cgroup=8 * 2**30)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    # Act
    resolved = cache.resolve_memory_budget(None, world_size)

    # Assert
    assert resolved == plan.memory_budget() // ranks


def test_resolve_memory_budget_should_assume_four_gib_where_no_memory_can_be_read(
    machine,
):
    """Test the budget assumed where the machine states none.

    Given:
        A machine whose memory cannot be read, no allocation, and no
        budget.
    When:
        It is resolved.
    Then:
        It should answer 4 GiB.
    """

    # Arrange
    machine(8, None)

    # Act
    resolved = cache.resolve_memory_budget()

    # Assert
    assert resolved == 4 * 2**30


@pytest.mark.parametrize(
    "memory_budget, world_size, variables, ram_bytes, line",
    [
        (
            3 * 2**30,
            None,
            {},
            64 * 2**30,
            "Memory budget: 3.00 GiB, as memory_budget gives it",
        ),
        (
            None,
            None,
            {"QUADRAT_MEMORY_BUDGET": "6G"},
            64 * 2**30,
            "Memory budget: 6.00 GiB, from QUADRAT_MEMORY_BUDGET",
        ),
        (
            None,
            2,
            {"QUADRAT_MEMORY_BUDGET": "6G", "LOCAL_WORLD_SIZE": "2"},
            64 * 2**30,
            "Memory budget: 3.00 GiB, from QUADRAT_MEMORY_BUDGET, divided among "
            "2 ranks on this node (from LOCAL_WORLD_SIZE)",
        ),
        (
            None,
            None,
            {},
            None,
            "Memory budget: 4.00 GiB, assumed, none being read",
        ),
        (
            None,
            2,
            {"QUADRAT_MEMORY_BUDGET": "6G"},
            64 * 2**30,
            "Memory budget: 3.00 GiB, from QUADRAT_MEMORY_BUDGET, divided among "
            "2 ranks on this node (assumed from world_size)",
        ),
    ],
)
def test_resolve_memory_budget_should_report_the_budget_and_its_source_when_verbose(
    machine, monkeypatch, capsys, memory_budget, world_size, variables, ram_bytes, line
):
    """Test the report of the budget and where it came from.

    Given:
        A budget given, one stated by ``QUADRAT_MEMORY_BUDGET`` for one
        rank or divided between two on this node, stated or assumed, or
        none read.
    When:
        It is resolved with ``verbose`` on.
    Then:
        It should print the budget and its source.
    """

    # Arrange
    machine(8, ram_bytes)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    # Act
    cache.resolve_memory_budget(memory_budget, world_size, verbose=True)

    # Assert
    assert capsys.readouterr().out.strip() == line


def test_resolve_memory_budget_should_report_an_allocation_as_its_source(
    machine, capsys
):
    """Test the source reported for a budget read from an allocation.

    Given:
        An 8 GiB cgroup allocation on a 64 GiB host, and no budget.
    When:
        It is resolved with ``verbose`` on.
    Then:
        It should print the budget `quadrat.pileup.plan.memory_budget`
        reads, from the allocation.
    """

    # Arrange
    machine(8, 64 * 2**30, cgroup=8 * 2**30)

    # Act
    cache.resolve_memory_budget(verbose=True)

    # Assert
    assert capsys.readouterr().out.strip() == (
        "Memory budget: {:.2f} GiB, from the allocation".format(
            plan.memory_budget() / 2**30
        )
    )


@pytest.mark.parametrize(
    "given, error, name",
    [
        (dict(memory_budget=2.5), TypeError, "memory_budget"),
        (dict(memory_budget=True), TypeError, "memory_budget"),
        (dict(memory_budget=0), ValueError, "memory_budget"),
        (dict(world_size=1.5), TypeError, "world_size"),
        (dict(world_size=0), ValueError, "world_size"),
    ],
)
def test_resolve_memory_budget_should_refuse_a_budget_or_rank_count_that_is_not_one(
    given, error, name
):
    """Test the refusal of a budget or rank count that is not one.

    Given:
        A budget or a ``world_size`` that is not an integer, or is
        below one.
    When:
        It is resolved.
    Then:
        It should raise `TypeError` or `ValueError` naming it.
    """

    # Act & assert
    with pytest.raises(error, match=name):
        cache.resolve_memory_budget(**given)


def test_group_track_should_index_its_offsets_by_window_alone(tracks):
    """Test the shape and dtype of the grouped layout.

    Given:
        Two channels and three windows, so that a count over windows
        and a count over channels cannot be mistaken for each other.
    When:
        They are grouped.
    Then:
        ``offsets`` should be one-dimensional over windows with one
        more entry than there are windows, and the three row arrays
        should carry the narrow dtypes the layout specifies.

    There is no channel axis in ``offsets``: every channel's rows for a
    window live in that window's one run, with the channel index beside
    them.

    The window count has to differ from the channel count for this to
    say anything. At two and two, both candidate lengths are three, so
    ``offsets`` sized by channel would pass a test written to rule
    exactly that out.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 395, 405)])

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, tracks)

    # Assert
    assert offsets.ndim == 1
    assert len(offsets) == len(windows) + 1
    assert offsets.dtype == numpy.int64
    assert (pos.dtype, val.dtype, chan.dtype) == (
        numpy.int32,
        numpy.float32,
        numpy.int16,
    )
    assert n_channels == 2


def test_group_track_should_densify_to_what_a_coordinate_read_returns(tracks):
    """Test the grouping against the reader, which is the whole contract.

    Given:
        Windows over both contigs, one holding rows from both channels
        and one holding rows from only the first.
    When:
        They are grouped and each window's run is scattered back into a
        dense array.
    Then:
        Every window should equal what `TrackStore` reads over the same
        interval, so the grouped form and the coordinate form describe
        one signal.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 395, 405)])
    store = sources.TrackStore(tracks)

    # Act
    dense = densify(cache.group_track(windows, tracks), windows)

    # Assert
    for index, (chrom, start, end) in enumerate(
        zip(windows["chrom"], windows["sig_start"], windows["sig_end"])
    ):
        expected = store.window(chrom, start, end).numpy()
        assert numpy.array_equal(dense[index], expected), index


def test_group_track_should_offset_positions_from_the_windows_own_start(tracks):
    """Test what ``pos`` is measured from.

    Given:
        A window starting well inside a contig, covering one known row.
    When:
        It is grouped.
    Then:
        The stored position should be the distance from the window's
        start, not the contig coordinate, so a read needs no arithmetic
        against the window it came from.
    """

    # Arrange
    windows = window_frame([("chr1", 396, 404)])

    # Act
    offsets, pos, val, chan, _ = cache.group_track(windows, tracks)

    # Assert
    assert pos.tolist() == [400 - 396]
    assert val.tolist() == [7.0]
    assert chan.tolist() == [0]


def test_group_track_should_keep_only_what_the_windows_cover(tracks):
    """Test that unwindowed rows are not read into the layout.

    Given:
        A window covering one of channel 0's three rows on a contig and
        the one row channel 1 records there.
    When:
        It is grouped.
    Then:
        It should hold those two rows alone, one from each channel,
        because keeping only what training can ask for is what makes
        the cache affordable at all.
    """

    # Arrange
    windows = window_frame([("chr1", 11, 13)])

    # Act
    offsets, pos, val, chan, _ = cache.group_track(windows, tracks)

    # Assert
    assert int(offsets[-1]) == 2
    assert sorted(zip(chan.tolist(), val.tolist())) == [(0, 3.0), (1, 5.0)]


def test_group_track_should_cover_a_window_closed_at_its_start_and_open_at_its_end(
    edge_tracks,
):
    """Test the bounds of the span a window covers.

    Given:
        A track whose rows include one at exactly a window's start and
        one at exactly its end.
    When:
        The window is grouped.
    Then:
        It should hold the row at the start and the one inside it, and
        not the row at the end, because the span is half-open -- so a
        row on a boundary belongs to one window rather than to both.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])

    # Act
    offsets, pos, val, chan, _ = cache.group_track(windows, edge_tracks)

    # Assert
    assert sorted(zip(pos.tolist(), val.tolist())) == [(0, 11.0), (4, 3.0)]
    assert int(offsets[-1]) == 2


def test_group_track_should_answer_the_same_arrays_however_the_rows_are_ordered():
    """Test that the grouped arrays are a function of the rows alone.

    Given:
        Three channels recording the same positions inside two
        overlapping windows, one of which records a position twice
        with different values, supplied once as written and once with
        every channel's rows reversed.
    When:
        Both are grouped over the same windows.
    Then:
        All four arrays should be identical, because a rebuild has to
        reproduce a cache byte for byte, and rows tied on window and
        offset -- one per channel at a shared position, two for the
        repeated one -- otherwise come out in whatever order the engine
        returned them.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    channels = [
        [("chr1", 10, 1.0), ("chr1", 12, 3.0), ("chr1", 10, 4.0), ("chr1", 14, 2.0)],
        [("chr1", 10, 5.0), ("chr1", 12, 6.0), ("chr1", 14, 9.0)],
        [("chr1", 12, 8.0), ("chr1", 10, 7.0), ("chr1", 11, 0.5)],
    ]
    windows = window_frame([("chr1", 8, 16), ("chr1", 9, 17)])

    # Act
    forward = cache.group_track(
        windows, [builders.track_rows_frame(rows) for rows in channels]
    )
    backward = cache.group_track(
        windows, [builders.track_rows_frame(rows[::-1]) for rows in channels]
    )

    # Assert
    for name, one, other in zip(("offsets", "pos", "val", "chan"), forward, backward):
        assert numpy.array_equal(one, other), name
    assert forward[4] == backward[4]


def test_group_track_should_order_each_window_by_offset_then_channel(tmp_path):
    """Test the order of a window's rows across counts and coverage.

    Given:
        Two channels of counts and a channel of coverage deltas between
        them, all recording inside one window at shared positions, with
        no position recorded twice in any channel.
    When:
        The window is grouped.
    Then:
        Its rows should be ordered by offset and then by channel, as
        the layout states, whichever kind of channel a row came from.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    coverage_channel = builders.write_track(
        str(tmp_path / "c.track.parquet"),
        [("chr1", 9, 1.0), ("chr1", 13, -1.0)],
        signal="coverage_deltas",
    )
    tracks = [
        builders.track_rows_frame([("chr1", 10, 1.0), ("chr1", 12, 3.0)]),
        coverage_channel,
        builders.track_rows_frame([("chr1", 10, 5.0), ("chr1", 12, 6.0)]),
    ]
    windows = window_frame([("chr1", 8, 16)])

    # Act
    _, pos, _, chan, _ = cache.group_track(windows, tracks)

    # Assert
    rows = list(zip(pos.tolist(), chan.tolist()))
    assert rows == sorted(rows)
    assert len(rows) == 8


# One channel's rows on the first contig: any positions, a position
# repeated allowed, every value distinct so no two rows are identical.
channel_rows = st.lists(
    st.tuples(
        st.integers(min_value=0, max_value=600),
        st.floats(width=32, allow_nan=False, allow_infinity=False),
    ),
    max_size=10,
    unique_by=lambda row: row[1],
)


# No deadline: every example plans engine queries, and how long that
# takes is not this property's concern.
@settings(deadline=None, max_examples=25)
@given(
    spans=window_sets,
    channels=st.lists(channel_rows, min_size=1, max_size=3),
    data=st.data(),
)
def test_group_track_should_answer_the_same_arrays_for_any_order_of_the_rows(
    spans, channels, data
):
    """Test that the grouped arrays are a function of the rows alone, over the domain.

    Given:
        Any window set over one contig and up to three channels of rows
        on it, a position repeated allowed, supplied once as drawn and
        once with each channel's rows in a drawn permutation.
    When:
        Both are grouped over the same windows.
    Then:
        All four arrays should be identical, because a rebuild has to
        reproduce a cache byte for byte whatever order the rows arrive
        in.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])
    drawn = [[("chr1", pos, value) for pos, value in rows] for rows in channels]
    permuted = [data.draw(st.permutations(rows)) for rows in drawn]

    # Act
    forward = cache.group_track(
        windows, [builders.track_rows_frame(rows) for rows in drawn]
    )
    shuffled = cache.group_track(
        windows, [builders.track_rows_frame(rows) for rows in permuted]
    )

    # Assert
    for name, one, other in zip(("offsets", "pos", "val", "chan"), forward, shuffled):
        assert numpy.array_equal(one, other), name


def test_group_track_should_store_a_position_once_per_window_that_covers_it(tracks):
    """Test what overlapping windows do to a shared position.

    Given:
        Two windows that both cover the same row.
    When:
        They are grouped.
    Then:
        Each window's run should carry its own copy, so a read is a
        slice of one window's rows rather than a search across windows.

    Duplication is the stated price of an addressed read, and it grows
    with how much the windows of a locus set overlap.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr1", 9, 17)])

    # Act
    offsets, pos, val, chan, _ = cache.group_track(windows, tracks)

    # Assert
    assert [int(offsets[1] - offsets[0]), int(offsets[2] - offsets[1])] == [3, 3]
    assert int(offsets[-1]) == 6
    # The rows themselves, each measured from its own window's start,
    # because the lengths above hold for any two runs of three -- with
    # every stored position zeroed, or with a copy in the wrong run,
    # which is what this test exists to rule out. Sorted, so the check
    # does not rest on the order within a run.
    runs = [
        sorted(
            zip(
                pos[int(offsets[index]) : int(offsets[index + 1])].tolist(),
                chan[int(offsets[index]) : int(offsets[index + 1])].tolist(),
                val[int(offsets[index]) : int(offsets[index + 1])].tolist(),
            )
        )
        for index in range(2)
    ]
    assert runs[0] == [(2, 0, 1.0), (3, 1, 5.0), (4, 0, 3.0)]
    assert runs[1] == [(1, 0, 1.0), (2, 1, 5.0), (3, 0, 3.0)]


def test_group_track_should_hold_an_empty_run_for_a_zero_length_window(tracks):
    """Test a window whose start and end are the same position.

    Given:
        A zero-length window between two windows that hold rows.
    When:
        They are grouped.
    Then:
        Its run should be empty and both neighbours' runs unchanged, so
        a degenerate window is a shape rather than an error or a
        shifted index for everything after it.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr1", 12, 12), ("chr1", 11, 13)])

    # Act
    offsets, _, _, _, _ = cache.group_track(windows, tracks)

    # Assert
    assert int(offsets[2] - offsets[1]) == 0
    assert int(offsets[1] - offsets[0]) == 3
    assert int(offsets[3] - offsets[2]) == 2


def test_group_track_should_hold_an_empty_run_for_a_contig_no_track_has(tracks):
    """Test a window on a contig absent from every track.

    Given:
        A window set naming a contig no track holds, beside one that
        holds rows.
    When:
        They are grouped.
    Then:
        The absent contig's run should be empty and the other's its own
        rows, because a contig with no signal is routine for the small
        unplaced ones and reads as no signal rather than as an error.
    """

    # Arrange
    windows = window_frame([("chr3", 0, 8), ("chr1", 8, 16)])

    # Act
    offsets, _, _, _, _ = cache.group_track(windows, tracks)

    # Assert
    assert int(offsets[1] - offsets[0]) == 0
    assert int(offsets[2] - offsets[1]) == 3


def test_group_track_should_read_a_track_it_is_handed_in_memory(tracks):
    """Test grouping a track that was never written to disk.

    Given:
        One track's rows as a polars frame, and the same rows on disk.
    When:
        Both are grouped over the same windows.
    Then:
        They should produce the same arrays, because the whole-table
        reader accepts an in-memory frame and that is what lets a
        caller go from alignments to tensors without writing a track.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    held = polars.read_parquet(os.path.join(tracks[0], "*.parquet"))

    # Act
    from_disk = cache.group_track(windows, [tracks[0]])
    from_memory = cache.group_track(windows, [held])

    # Assert
    for one, other in zip(from_disk[:4], from_memory[:4]):
        assert numpy.array_equal(one, other)
    assert from_disk[4] == from_memory[4]


def test_group_track_should_group_over_the_columns_bounds_names(tracks):
    """Test that the bounds parameter chooses the span.

    Given:
        One window frame carrying a wide input span and a narrow output
        span under different column names.
    When:
        It is grouped over each pair in turn.
    Then:
        The wider pair should cover rows the narrower one excludes, so
        a control can be grouped over the input window while the signal
        is grouped over the output window.
    """

    # Arrange
    polars = pytest.importorskip("polars")
    windows = polars.DataFrame(
        {
            "chrom": ["chr1"],
            "in_start": [8],
            "in_end": [16],
            "sig_start": [11],
            "sig_end": [13],
        }
    )

    # Act
    wide = cache.group_track(windows, tracks, bound_columns=("in_start", "in_end"))
    narrow = cache.group_track(windows, tracks, bound_columns=("sig_start", "sig_end"))

    # Assert
    assert int(wide[0][-1]) == 3
    assert int(narrow[0][-1]) == 2


def test_group_track_should_count_a_trailing_channel_that_recorded_nothing(corpus):
    """Test the channel count when the last channel is empty.

    Given:
        A channel set whose final channel has no rows in any window.
    When:
        It is grouped.
    Then:
        It should still report that channel, because the arrays cannot
        recover it: a channel with no rows leaves no trace in the
        channel index, so a reader would build a dense array one row
        short.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    windows = window_frame([("chr2", 0, 8)])

    # Act
    grouped = cache.group_track(windows, corpus.tracks)

    # Assert
    assert grouped[4] == 2
    assert densify(grouped, windows)[0].shape == (2, 8)


def test_group_track_should_answer_empty_arrays_for_no_windows(tracks):
    """Test the grouping of an empty window set.

    Given:
        No windows.
    When:
        They are grouped.
    Then:
        It should answer a single zero offset and three empty arrays,
        so a locus set that filtered down to nothing is a shape rather
        than an error.
    """

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(window_frame([]), tracks)

    # Assert
    assert offsets.tolist() == [0]
    assert (len(pos), len(val), len(chan)) == (0, 0, 0)
    assert n_channels == 2


def test_group_track_should_group_a_contig_only_some_channels_record(tmp_path):
    """Test a contig where one channel has rows and another has none.

    Given:
        Three channels, of which only the middle one records anything
        on the second contig, and the last records nothing anywhere.
    When:
        Windows on both contigs are grouped.
    Then:
        Every row should land under the channel that recorded it, and
        the channel count should still be three, because a channel
        that recorded nothing is still a channel the layout reserves.

    One query answers for every channel on a contig, so the parts
    with nothing in them have to be left out of it rather than joined
    as empty -- and leaving out the wrong one would silently shift
    every later channel's rows onto its neighbour.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    tracks = [
        shaped_track("directory", tmp_path / "t0", [("chr1", 10, 1.0)]),
        shaped_track(
            "directory", tmp_path / "t1", [("chr1", 11, 5.0), ("chr2", 5, 2.0)]
        ),
        shaped_track("directory", tmp_path / "t2", [("chr1", 900, 9.0)]),
    ]
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, tracks)

    # Assert
    assert n_channels == 3
    first = sorted(
        zip(
            chan[int(offsets[0]) : int(offsets[1])].tolist(),
            val[int(offsets[0]) : int(offsets[1])].tolist(),
        )
    )
    second = sorted(
        zip(
            chan[int(offsets[1]) : int(offsets[2])].tolist(),
            val[int(offsets[1]) : int(offsets[2])].tolist(),
        )
    )
    assert first == [(0, 1.0), (1, 5.0)]
    assert second == [(1, 2.0)]


@settings(FILE_BACKED, max_examples=25)
@given(spans=window_sets)
def test_group_track_should_hold_the_layout_invariants_for_any_window_set(tracks, spans):
    """Test the layout's own invariants over arbitrary window sets.

    Given:
        Any number of windows over one contig, at any spans including
        empty ones.
    When:
        They are grouped.
    Then:
        The offsets should start at zero, never decrease, and end at
        the length of each row array, and every channel index should
        be one of the channels -- because every read of this layout
        slices on those offsets and indexes a dense row by that
        channel.
    """

    # Arrange
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, tracks)

    # Assert
    assert int(offsets[0]) == 0
    assert offsets.tolist() == sorted(offsets.tolist())
    assert int(offsets[-1]) == len(pos) == len(val) == len(chan)
    assert len(offsets) == len(windows) + 1
    if len(chan):
        assert 0 <= int(chan.min()) and int(chan.max()) < n_channels


@settings(FILE_BACKED, max_examples=25)
@given(spans=window_sets)
def test_group_track_should_densify_to_the_reader_for_any_window_set(tracks, spans):
    """Test the grouping against the reader over arbitrary window sets.

    Given:
        Any number of windows over one contig, at any spans.
    When:
        Each grouped run is scattered back into a dense array.
    Then:
        Every window should equal what the coordinate reader answers
        for the same span, which is the contract the example-based
        oracle checks over five geometries and this checks over the
        domain.
    """

    # Arrange
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])
    store = sources.TrackStore(tracks)

    # Act
    dense = densify(cache.group_track(windows, tracks), windows)

    # Assert
    for index, (chrom, start, end) in enumerate(
        zip(windows["chrom"], windows["sig_start"], windows["sig_end"])
    ):
        expected = store.window(chrom, start, end).numpy()
        assert numpy.allclose(dense[index], expected, rtol=1e-5, atol=1e-5), index


def test_group_track_should_refuse_more_channels_than_the_index_holds():
    """Test the refusal of a channel set the layout cannot index.

    Given:
        More channels than an ``int16`` channel index can distinguish.
    When:
        They are grouped.
    Then:
        It should raise `ValueError` naming both counts, before reading
        anything, because the channel index would otherwise wrap and
        label rows with the wrong channel.

    Checked above the scans rather than inside one way of filling the
    layout, because the limit is the layout's: a check that lived in
    one branch would leave every other branch to wrap the index.
    """

    # Arrange
    too_many = ["unread"] * (numpy.iinfo(numpy.int16).max + 1)

    # Act & assert
    with pytest.raises(
        ValueError, match=r"more channels than .* 32768 against a limit of 32767"
    ):
        cache.group_track(window_frame([("chr1", 8, 16)]), too_many)


def test_group_track_should_allow_as_many_channels_as_the_index_holds():
    """Test the channel count the layout can just about index.

    Given:
        Exactly as many channels as an ``int16`` channel index can
        distinguish.
    When:
        They are grouped.
    Then:
        It should get past the channel limit and fail on reading the
        first track, with `FileNotFoundError` naming the missing path,
        because the largest index the layout holds is a usable channel.

    Without this the guard's comparison is unpinned in one direction:
    it can be tightened to refuse the last usable channel and the
    one-past-the-limit test above cannot tell.
    """

    # Arrange
    at_the_limit = ["unread"] * numpy.iinfo(numpy.int16).max

    # Act & assert
    with pytest.raises(FileNotFoundError, match="unread"):
        cache.group_track(window_frame([("chr1", 8, 16)]), at_the_limit)


def test_group_track_should_refuse_a_windows_frame_it_cannot_persist(tracks):
    """Test the grouping's answer for a windows frame of another library.

    Given:
        A pandas frame of windows, carrying the same three columns.
    When:
        It is grouped.
    Then:
        It should be refused by type, because grouping it succeeds and
        persisting the result does not: the entry writer needs polars
        to write the window tables, and it answers a miss rather than
        raising, so the cache would silently never persist.

    The grouping is what makes this worth refusing rather than
    leaving. A pandas frame indexes and iterates enough like a polars
    one that the arrays come out identical, so nothing downstream of
    the grouping can tell the two apart -- and the failure surfaces
    once per run, as a cache that is rebuilt every time.
    """

    # Arrange
    pandas = pytest.importorskip("pandas")
    windows = pandas.DataFrame({"chrom": ["chr1"], "sig_start": [8], "sig_end": [16]})

    # Act & assert
    with pytest.raises(TypeError, match="polars DataFrame"):
        cache.group_track(windows, tracks)


@pytest.mark.parametrize(
    "single",
    [str, os.fsencode, pathlib.Path, polars.read_parquet, polars.scan_parquet],
    ids=["str", "bytes", "path", "frame", "lazy"],
)
def test_group_track_should_raise_type_error_when_given_a_single_track(tmp_path, single):
    """Test the grouping's answer for one track where a collection is taken.

    Given:
        A single-file track, given alone as a path of any shape or as
        a frame, eager or lazy, rather than in a list.
    When:
        A window set is grouped over it.
    Then:
        It should raise `TypeError` naming the function and saying to
        pass a one-element list, rather than walk the track as a
        collection of tracks.
    """

    # Arrange
    flat = builders.write_flat_track(str(tmp_path / "flat.parquet"), CHANNEL_0)

    # Act & assert
    with pytest.raises(
        TypeError, match="group_track reads one track per channel.*one-element list"
    ):
        cache.group_track(window_frame([("chr1", 8, 16)]), single(flat))


def test_group_track_should_refuse_a_track_it_cannot_verify_complete(tmp_path):
    """Test the grouping's answer for a track that does not verify.

    Given:
        A track directory whose manifest has been removed, so the
        package cannot verify it complete.
    When:
        A window set is grouped over it.
    Then:
        It should raise, because a track missing a contig outright
        would otherwise group to a run of zeros for every window on
        that contig and say nothing.

    The refusal arrives transitively, from the reader this dispatches
    through rather than from here, so a change that moves the grouping
    onto a reader which does not verify would delete the guarantee
    with every other test still green.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    root = str(tmp_path / "partial.track.parquet")
    builders.write_track(root, [("chr1", 10, 1.0)])
    os.remove(quadrat.manifest_path(root))

    # Act & assert
    with pytest.raises(ValueError, match="cannot be verified complete"):
        cache.group_track(window_frame([("chr1", 8, 16)]), [root])


@pytest.mark.parametrize("fields, message", UNREADABLE_RECORDS, ids=UNREADABLE_IDS)
def test_group_track_should_refuse_a_track_whose_signal_it_cannot_read(
    tmp_path, fields, message
):
    """Test the grouping's answer for a complete track no reader here can read.

    Given:
        A complete track whose record names a signal no reader knows,
        or a known signal at the other's version.
    When:
        A window set is grouped over it.
    Then:
        It should raise `ValueError` naming what is wrong with the
        record, rather than group its rows as some signal they may not
        be.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    root = builders.write_track(str(tmp_path / "t.track.parquet"), [("chr1", 10, 1.0)])
    builders.relabel_track(root, **fields)

    # Act & assert
    with pytest.raises(ValueError, match=message):
        cache.group_track(window_frame([("chr1", 8, 16)]), [root])


def test_group_track_should_release_the_tables_it_registers(tracks):
    """Test that the grouping leaves nothing bound in the session.

    Given:
        A grouping over two contigs, which registers a window frame and
        a track frame for each.
    When:
        It finishes.
    Then:
        The tables bound under the package's ``quadrat_`` prefix
        should be exactly those bound before it ran, because the
        session is process-global and the next caller of a name would
        read this one's rows rather than failing.

    Checked against the prefix rather than against the names the
    grouping uses, so the assertion holds whatever names those are and
    cannot pass by looking for the wrong ones. Compared with what was
    bound before rather than with nothing, so a table another test
    left bound is not this one's failure.
    """

    # Arrange
    pb = pytest.importorskip("polars_bio")
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    before = quadrat_tables(pb)

    # Act
    cache.group_track(windows, tracks)

    # Assert
    assert quadrat_tables(pb) == before


@pytest.mark.packaging
def test_group_track_should_leave_the_multiprocessing_start_method_unchosen():
    """Test whether a grouping settles a process-global choice.

    Given:
        A fresh interpreter that has not chosen a start method.
    When:
        A window set is grouped, which runs a query through the engine.
    Then:
        The start method should still be unchosen, so a program that
        calls ``set_start_method`` after its first pileup can still
        make it.

    In a child interpreter because the start method is process-global
    and is settled once: an in-process test that bound it would decide
    the answer for every test that ran after it.

    Through a real query rather than through an import of the engine
    alone, because the bar is what binds the method and a bar is built
    per query rather than at import. ``tqdm`` builds its write lock in
    ``__new__``, before it consults ``disable``, and the default lock
    holds a `multiprocessing.RLock` -- so ``TQDM_DISABLE`` does not
    prevent this, and a `threading.RLock` installed ahead of it is
    what does.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    pytest.importorskip("giql")
    program = (
        "import multiprocessing, polars\n"
        "from quadrat import cache\n"
        "windows = polars.DataFrame("
        "{'chrom': ['chr1'], 'sig_start': [0], 'sig_end': [8]})\n"
        "rows = polars.DataFrame("
        "{'chrom': ['chr1'], 'pos': [1], 'value': [1.0]})\n"
        "cache.group_track(windows, [rows])\n"
        "print(multiprocessing.get_start_method(allow_none=True))\n"
    )

    # Act
    result = run_child([sys.executable, "-c", program], "the child interpreter failed")

    # Assert
    assert result.stdout.strip() == "None"


def test_pooled_totals_should_total_each_group_over_its_channels(tracks):
    """Test the per-group totals against the rows they come from.

    Given:
        Two channels pooled into one group, and two windows.
    When:
        The group sums are taken.
    Then:
        Each window should total every row both channels recorded
        inside it, so pooling is a sum over channels rather than a
        separate read.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])

    # Act
    totals = group_sums(windows, tracks, [2])

    # Assert
    assert totals.tolist() == [[9.0], [2.0]]


def test_pooled_totals_should_keep_the_groups_apart(tracks):
    """Test that two groups are totalled separately.

    Given:
        Two channels, each its own group.
    When:
        The group sums are taken.
    Then:
        Each column should carry only its own channel's rows, so the
        grouping decides what is pooled and nothing else does.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])

    # Act
    totals = group_sums(windows, tracks, [1, 1])

    # Assert
    assert totals.tolist() == [[4.0, 5.0]]


def test_pooled_totals_should_total_a_window_closed_at_its_start_and_open_at_its_end(
    edge_tracks,
):
    """Test the bounds of the span a total covers.

    Given:
        A track whose rows include one at exactly a window's start and
        one at exactly its end.
    When:
        The group sums are taken.
    Then:
        The total should carry the row at the start and the row inside
        it and not the row at the end, so a total covers the same
        half-open span a grouped read does.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])

    # Act
    totals = group_sums(windows, edge_tracks, [1])

    # Assert
    assert totals.tolist() == [[14.0]]


def test_pooled_totals_should_answer_an_empty_total_for_no_windows(tracks):
    """Test a locus set that filtered down to nothing.

    Given:
        An empty window set and a grouping that covers the channels.
    When:
        The group sums are taken.
    Then:
        It should answer a table with no rows and one column per group,
        so an empty locus set is a shape a caller can go on to use.

    The refusal of a wrong grouping on an empty set is the other half;
    this is the return an empty set takes when the grouping is right.
    """

    # Act
    totals = group_sums(window_frame([]), tracks, [2])

    # Assert
    assert tuple(totals.shape) == (0, 1)
    assert totals.dtype is torch.float32


def test_pooled_totals_should_pool_a_group_that_starts_past_channel_zero(
    three_channel,
):
    """Test a group whose channels do not begin at the first one.

    Given:
        Three channels pooled as one on its own and two together.
    When:
        The group sums are taken.
    Then:
        The first column should carry the first channel alone and the
        second the sum of the other two, so the channel offset a group
        starts at is read from the groups before it.

    A grouping of [2] or [1, 1] leaves this unexercised: both put every
    group's first channel where its index already is.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])

    # Act
    totals = group_sums(windows, three_channel.tracks, [1, 2])

    # Assert
    assert totals.tolist() == [[4.0, 14.0]]


@pytest.mark.parametrize("shape", ["directory", "single_file", "eager", "lazy"])
def test_pooled_totals_should_agree_with_the_grouped_runs_it_totals(tmp_path, shape):
    """Test the two public readers of a track set against each other.

    Given:
        One window set, grouped into runs and totalled per group.
    When:
        Each window's run is summed by hand and compared with its
        total.
    Then:
        They should agree, because the sparse runs and the per-window
        totals are two readings of one signal, and their agreement is a
        check neither gets from hand-written numbers alone.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    tracks = [
        shaped_track(shape, tmp_path / "t0", CHANNEL_0),
        shaped_track(shape, tmp_path / "t1", CHANNEL_1),
    ]
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 395, 405)])
    offsets, _, val, _, _ = cache.group_track(windows, tracks)

    # Act
    totals = group_sums(windows, tracks, [2])

    # Assert
    for index in range(len(windows)):
        run = val[int(offsets[index]) : int(offsets[index + 1])]
        assert totals[index][0].item() == pytest.approx(float(run.sum()))


def test_pooled_totals_should_total_a_window_the_same_however_it_was_batched(
    tracks,
):
    """Test that a window's total does not depend on its neighbours.

    Given:
        One window, totalled alone and then as a row of a larger set
        spanning both contigs.
    When:
        The two totals for it are compared.
    Then:
        They should be identical, because the total is exact and a
        locus's answer cannot depend on how the windows were batched.
    """

    # Arrange
    alone = window_frame([("chr1", 8, 16)])
    batched = window_frame([("chr2", 0, 8), ("chr1", 8, 16), ("chr1", 395, 405)])

    # Act
    one = group_sums(alone, tracks, [2])
    many = group_sums(batched, tracks, [2])

    # Assert
    assert one[0].tolist() == many[1].tolist()


def test_pooled_totals_should_total_a_position_recorded_twice(duplicate_tracks):
    """Test what a duplicated position adds to a group total.

    Given:
        A track recording one position twice, with different values,
        beside one other row in the same window.
    When:
        The group sums are taken over that window.
    Then:
        The total should carry both values of the repeated position,
        because a track promises one value per position and nothing
        rejects one that breaks the promise -- so every reader of it
        has to answer the same sum, or the readers disagree silently.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])

    # Act
    totals = group_sums(windows, duplicate_tracks, [1])

    # Assert
    assert totals.tolist() == [[8.0]]


def test_group_track_should_group_a_coverage_channel_as_its_per_base_depth(
    span_pileup,
):
    """Test the grouping of a ``"span"`` track against pysam's depth.

    Given:
        A coverage track piled up at a scale of a third, and windows
        tiling both contigs, overlapping and reaching past either end.
    When:
        They are grouped and each window densified.
    Then:
        Every window should equal pysam's per-base depth times the
        scale over its span, to ``float32`` precision, and every row
        should carry a coverage that is not zero, since a base the
        spans do not cover is not a site.
    """

    # Arrange
    track, depth = span_pileup
    windows = span_windows(TWO_CONTIGS, 150, 97)

    # Act
    grouped = cache.group_track(windows, [track])

    # Assert
    assert (grouped[2] != 0).all() and len(grouped[2])
    for index, window in enumerate(densify(grouped, windows)):
        chrom = windows["chrom"][index]
        start, end = windows["sig_start"][index], windows["sig_end"][index]
        expected = numpy.zeros(end - start)
        lo, hi = max(start, 0), min(end, TWO_CONTIGS[chrom])
        if hi > lo:
            expected[lo - start : hi - start] = depth[chrom][lo:hi]
        numpy.testing.assert_allclose(window[0], expected, rtol=1e-6)


def test_pooled_totals_should_total_a_coverage_channel_as_its_per_base_depth(
    span_pileup,
):
    """Test the totals of a ``"span"`` track against pysam's depth.

    Given:
        A coverage track piled up at a scale of a third, and windows
        tiling both contigs, overlapping and reaching past either end.
    When:
        Its windows are totalled.
    Then:
        Each total should be pysam's per-base depth summed over the
        window, times the scale, and a window past every span should
        total exactly zero.
    """

    # Arrange
    track, depth = span_pileup
    windows = span_windows(TWO_CONTIGS, 150, 97)
    expected = numpy.array(
        [
            depth[chrom][max(start, 0) : max(min(end, TWO_CONTIGS[chrom]), 0)].sum()
            for chrom, start, end in windows.iter_rows()
        ]
    )

    # Act
    totals = group_sums(windows, [track], [1]).numpy()[:, 0]

    # Assert
    numpy.testing.assert_allclose(totals, expected, rtol=1e-5)
    assert (totals[expected == 0] == 0.0).all()


@pytest.fixture(scope="module")
def bigwig_pair(tmp_path_factory):
    """A bigWig of `BIGWIG_ROWS`, and the counts track holding the same values."""

    return builders.write_bigwig_and_track(
        tmp_path_factory.mktemp("cache-bigwig"), TWO_CONTIGS, BIGWIG_ROWS
    )


def test_group_track_should_group_a_bigwig_as_the_track_of_its_values(bigwig_pair):
    """Test the grouping of a bigWig against a track holding the same values.

    Given:
        A bigWig, the counts track holding its values base by base,
        and windows of two widths tiling both contigs, overlapping and
        reaching past either end.
    When:
        Each is grouped over the windows.
    Then:
        The two should answer identical arrays, so a bigWig reaches the
        window cache as the rows its values make and nothing in the
        layout says which it came from.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    bigwig, track = bigwig_pair
    windows = polars.concat(
        [span_windows(TWO_CONTIGS, 150, 97), span_windows(TWO_CONTIGS, 40, 61)]
    )

    # Act
    from_bigwig = cache.group_track(windows, [bigwig])
    from_track = cache.group_track(windows, [track])

    # Assert
    for got, expected in zip(from_bigwig, from_track):
        numpy.testing.assert_array_equal(got, expected)


def test_group_track_should_group_a_bigwig_beside_a_track(bigwig_pair, tracks):
    """Test a bigWig channel grouped in one call with a channel of counts.

    Given:
        A channel of counts and a bigWig, and windows over both
        contigs.
    When:
        They are grouped together.
    Then:
        The arrays should equal those of the same channel of counts
        beside the track holding the bigWig's values, so each channel
        keeps its own index whichever kind it is.
    """

    # Arrange
    bigwig, track = bigwig_pair
    windows = span_windows(TWO_CONTIGS, 60, 37)

    # Act
    mixed = cache.group_track(windows, [tracks[0], bigwig])
    expected = cache.group_track(windows, [tracks[0], track])

    # Assert
    for got, want in zip(mixed, expected):
        numpy.testing.assert_array_equal(got, want)


def test_group_track_should_answer_no_rows_on_a_contig_a_bigwig_lacks(tmp_path):
    """Test windows on a contig the bigWig does not name.

    Given:
        A bigWig naming chr1 alone, and one window on each contig.
    When:
        They are grouped.
    Then:
        The chr2 window should hold no row and the chr1 window its
        values, rather than the read raising for an unknown contig.
    """

    # Arrange
    path = builders.write_bigwig(
        tmp_path / "s.bw", {"chr1": 1000}, [("chr1", 5, 7, 3.0)]
    )
    windows = window_frame([("chr1", 0, 10), ("chr2", 0, 10)])

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, [path])

    # Assert
    assert offsets.tolist() == [0, 2, 2]
    assert pos.tolist() == [5, 6] and val.tolist() == [3.0, 3.0]


@settings(FILE_BACKED, max_examples=25)
@given(bases=bigwig_bases(999, 40), windows=chr1_window_frames)
def test_group_track_should_group_any_bigwig_as_the_track_of_its_values(
    tmp_path_factory, bases, windows
):
    """Test the bigWig grouping against the track grouping over the domain.

    Given:
        A bigWig holding any non-zero ``float32`` values in runs of one or
        more bases of chr1, the counts track holding the same
        values, and any windows of two widths over chr1, starting
        anywhere from before its first base to past its last.
    When:
        Each is grouped over the windows.
    Then:
        The two should answer identical arrays.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    rows = bigwig_rows(bases)
    bigwig, track = builders.write_bigwig_and_track(
        tmp_path_factory.mktemp("bigwig-any"), TWO_CONTIGS, rows
    )

    # Act
    from_bigwig = cache.group_track(windows, [bigwig])
    from_track = cache.group_track(windows, [track])

    # Assert
    for got, expected in zip(from_bigwig, from_track):
        numpy.testing.assert_array_equal(got, expected)


@settings(FILE_BACKED, max_examples=25)
@given(bases=bigwig_bases(999, 40), windows=chr1_window_frames)
def test_group_track_should_densify_any_bigwig_to_its_values(
    tmp_path_factory, bases, windows
):
    """Test the bigWig grouping against the values written, over the domain.

    Given:
        A bigWig holding any non-zero ``float32`` values in runs of one or
        more bases of chr1, and any windows of two widths over
        chr1, starting anywhere from before its first base to past its
        last.
    When:
        The windows are grouped and each densified.
    Then:
        Every window should hold the value written at each of its bases
        on chr1, and zero at every other.
    """

    # Arrange
    rows = bigwig_rows(bases)
    bigwig = builders.write_bigwig(
        tmp_path_factory.mktemp("bigwig-dense") / "s.bw", TWO_CONTIGS, rows
    )

    # Act
    dense = densify(cache.group_track(windows, [bigwig]), windows)

    # Assert
    for index, (lo, hi) in enumerate(zip(windows["sig_start"], windows["sig_end"])):
        expected = numpy.zeros((1, hi - lo), dtype=numpy.float32)
        for pos, value in bases.items():
            if lo <= pos < hi:
                expected[0, pos - lo] = value
        numpy.testing.assert_array_equal(dense[index], expected)


@settings(FILE_BACKED, max_examples=25)
@given(bases=bigwig_bases(999, 40), windows=chr1_window_frames)
def test_pooled_totals_should_total_any_bigwig_as_its_values_sum(
    tmp_path_factory, bases, windows
):
    """Test the bigWig totals against the values written, over the domain.

    Given:
        A bigWig holding any non-zero ``float32`` values in runs of one or
        more bases of chr1, and any windows of two widths over
        chr1, starting anywhere from before its first base to past its
        last.
    When:
        The windows are totalled.
    Then:
        Each total should be the window's dense values, as written,
        summed in ``float64`` and rounded to ``float32``.

    The oracle is the values rather than a track of them, so the
    bigWig's totals are held against what was written and not against
    another reader's totals.
    """

    # Arrange
    rows = bigwig_rows(bases)
    bigwig = builders.write_bigwig(
        tmp_path_factory.mktemp("bigwig-sums") / "s.bw", TWO_CONTIGS, rows
    )
    expected = numpy.zeros((len(windows), 1), dtype=numpy.float32)
    for index, (lo, hi) in enumerate(zip(windows["sig_start"], windows["sig_end"])):
        dense = numpy.zeros(hi - lo, dtype=numpy.float32)
        for pos, value in bases.items():
            if lo <= pos < hi:
                dense[pos - lo] = value
        expected[index, 0] = dense.sum(dtype=numpy.float64)

    # Act
    totals = group_sums(windows, [bigwig], [1]).numpy()

    # Assert
    numpy.testing.assert_array_equal(totals, expected)


@pytest.fixture(scope="module")
def wide_windows(tmp_path_factory):
    """A bigWig and its track on a 2**25-base contig, and windows too wide to share a read.

    Three windows of 2**24 + 1 bases, wider than one read's budget, so
    each is read on its own, one of them starting three bases before
    the contig.
    """

    width = 2**24 + 1
    rows = [
        ("chr1", pos, float(pos % 5 + 1)) for pos in (0, 2, 99, 2**24 + 7, 2**25 - 1)
    ]
    bigwig, track = builders.write_bigwig_and_track(
        tmp_path_factory.mktemp("cache-wide"), {"chr1": 2**25}, rows
    )
    windows = window_frame(
        [
            ("chr1", -3, width - 3),
            ("chr1", 90, 90 + width),
            ("chr1", 2**24, 2**24 + width),
        ]
    )
    return bigwig, track, windows


def test_group_track_should_group_a_bigwig_read_in_several_blocks(wide_windows):
    """Test windows too wide for one read to hold more than one of them.

    Given:
        A bigWig and the counts track holding the same values on a
        2**25-base contig, and three windows each read on its own, one
        starting three bases before the contig.
    When:
        Each is grouped over the windows.
    Then:
        The arrays should be equal, so neither the split between reads
        nor the shift of a window starting before the contig moves a
        value.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    bigwig, track, windows = wide_windows

    # Act
    from_bigwig = cache.group_track(windows, [bigwig])
    from_track = cache.group_track(windows, [track])

    # Assert
    for got, expected in zip(from_bigwig, from_track):
        numpy.testing.assert_array_equal(got, expected)
    assert len(from_bigwig[1]) > 0


def test_pooled_totals_should_total_a_bigwig_read_in_several_blocks(wide_windows):
    """Test the totals of windows too wide for one read to hold more than one.

    Given:
        A bigWig and the counts track holding the same values on a
        2**25-base contig, and three windows each read on its own, one
        starting three bases before the contig.
    When:
        Each one's windows are totalled.
    Then:
        The totals should be equal and not all zero.
    """

    # Arrange
    bigwig, track, windows = wide_windows

    # Act
    from_bigwig = group_sums(windows, [bigwig], [1])
    from_track = group_sums(windows, [track], [1])

    # Assert
    assert torch.equal(from_bigwig, from_track) and float(from_bigwig.sum()) > 0


@pytest.mark.parametrize(
    ("order", "sizes"),
    [((0, 1, 2), [2, 1]), ((1, 0, 2), [1, 2]), ((0, 2, 1), [2, 1])],
    ids=["bigwig-second-in-a-pair", "bigwig-alone-first", "bigwig-alone-second"],
)
def test_pooled_totals_should_pool_a_bigwig_with_the_tracks_in_its_group(
    bigwig_pair, tracks, order, sizes
):
    """Test a bigWig channel totalled inside a group with tracks.

    Given:
        A channel of counts, a bigWig and a second channel of counts,
        in one order or another, grouped two and one or one and two,
        so the bigWig is in the first group or the second.
    When:
        The windows are totalled.
    Then:
        Each group's total should be the sum of its members' own
        totals, the bigWig's among them.
    """

    # Arrange
    bigwig, _ = bigwig_pair
    channels = [[tracks[0], bigwig, tracks[1]][index] for index in order]
    windows = span_windows(TWO_CONTIGS, 60, 37)
    alone = [group_sums(windows, [c], [1])[:, 0] for c in channels]

    # Act
    totals = group_sums(windows, channels, sizes)

    # Assert
    first = sizes[0]
    assert torch.equal(totals[:, 0], sum(alone[:first]))
    assert torch.equal(totals[:, 1], sum(alone[first:]))


def test_pooled_totals_should_sum_a_bigwig_window_in_float64(tmp_path):
    """Test that a bigWig window's values are summed in ``float64``.

    Given:
        A bigWig holding 2**24 at chr1's base 0 and 1.0 at bases 8 and
        16, whose sum is 16777218 in ``float64`` and 16777216 in
        ``float32``, where adding 1.0 to 2**24 rounds it away.
    When:
        The window ``[0, 24)`` is totalled.
    Then:
        The total should be 16777218.
    """

    # Arrange
    bigwig = builders.write_bigwig(
        tmp_path / "s.bw",
        TWO_CONTIGS,
        [("chr1", 0, float(2**24)), ("chr1", 8, 1.0), ("chr1", 16, 1.0)],
    )

    # Act
    totals = group_sums(window_frame([("chr1", 0, 24)]), [bigwig], [1])

    # Assert
    assert totals.tolist() == [[16777218.0]]


def test_pooled_totals_should_add_bigwig_channels_in_channel_order(tmp_path):
    """Test that bigWig channels pooled in one group are added in channel order.

    Given:
        Three bigWig channels pooled in one group, holding 1e16, -1e16
        and 1 at one base, whose ``float64`` sum is 1 in channel order
        and 0 in any order that adds 1 before the two cancel.
    When:
        A window over that base is totalled.
    Then:
        The total should be 1.
    """

    # Arrange
    bigwigs = builders.write_bigwigs(
        tmp_path, TWO_CONTIGS, [[("chr1", 7, value)] for value in (1e16, -1e16, 1.0)]
    )

    # Act
    totals = group_sums(window_frame([("chr1", 0, 20)]), bigwigs, [3])

    # Assert
    assert totals.tolist() == [[1.0]]


def skipped_windows():
    """Return windows a bigWig read skips, and two that repeat one another.

    Empty, ending at chr1's first base, wholly before it, two repeats
    of one window, and one on a contig no test bigWig names.
    """

    return window_frame(
        [
            ("chr1", 5, 5),
            ("chr1", -20, 0),
            ("chr1", -20, -5),
            ("chr1", 6, 12),
            ("chr1", 6, 12),
            ("chr3", 0, 10),
        ]
    )


def test_group_track_should_hold_nothing_for_a_bigwig_window_that_reads_nothing(
    bigwig_pair,
):
    """Test the windows a bigWig read skips, against the track of its values.

    Given:
        A bigWig and the counts track holding the same values, and
        windows that are empty, end at or before chr1's first base,
        repeat one another, or lie on a contig neither names.
    When:
        Each is grouped over the windows.
    Then:
        The arrays should be equal, and every window but the two
        repeats should hold no row.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    bigwig, track = bigwig_pair
    windows = skipped_windows()

    # Act
    from_bigwig = cache.group_track(windows, [bigwig])
    from_track = cache.group_track(windows, [track])

    # Assert
    for got, expected in zip(from_bigwig, from_track):
        numpy.testing.assert_array_equal(got, expected)
    held = numpy.diff(from_bigwig[0]) > 0
    assert held.tolist() == [False, False, False, True, True, False]


def test_pooled_totals_should_total_zero_for_a_bigwig_window_that_reads_nothing(
    bigwig_pair,
):
    """Test the totals of the windows a bigWig read skips.

    Given:
        A bigWig and the counts track holding the same values, and
        windows that are empty, end at or before chr1's first base,
        repeat one another, or lie on a contig neither names.
    When:
        Each one's windows are totalled.
    Then:
        The totals should be equal, and zero for every window but the
        two repeats.
    """

    # Arrange
    bigwig, track = bigwig_pair
    windows = skipped_windows()

    # Act
    from_bigwig = group_sums(windows, [bigwig], [1])
    from_track = group_sums(windows, [track], [1])

    # Assert
    assert torch.equal(from_bigwig, from_track)
    assert (from_bigwig[:, 0] != 0).tolist() == [False, False, False, True, True, False]


def test_group_track_should_keep_a_bigwigs_negative_zero_as_a_site(tmp_path):
    """Test that a site is a base whose value has any bit set.

    Given:
        A bigWig, written with NaN as its missing value, holding
        ``-0.0``, ``0.0`` and ``1.0`` at three bases.
    When:
        A window over them is grouped.
    Then:
        The ``-0.0`` and the ``1.0`` should be sites and the ``0.0``
        not, so a scattered window holds the bytes a dense read does.
    """

    # Arrange
    path = builders.write_bigwig(
        tmp_path / "s.bw",
        TWO_CONTIGS,
        [("chr1", 5, -0.0), ("chr1", 6, 0.0), ("chr1", 7, 1.0)],
        missing=float("nan"),
    )
    windows = window_frame([("chr1", 0, 10)])

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, [path])

    # Assert
    assert pos.tolist() == [5, 7]
    assert val.view(numpy.uint32).tolist() == [0x80000000, 0x3F800000]


def test_group_track_should_hold_nothing_for_a_bigwig_holding_no_data(tmp_path):
    """Test a bigWig that names contigs and holds no interval.

    Given:
        A bigWig naming both contigs and holding no interval, which
        figwig writes with no data index.
    When:
        Windows over both contigs are grouped.
    Then:
        No window should hold a row, rather than the read raising for
        the index the file lacks.
    """

    # Arrange
    path = builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])
    windows = span_windows(TWO_CONTIGS, 60, 97)

    # Act
    offsets, pos, val, chan, n_channels = cache.group_track(windows, [path])

    # Assert
    assert int(offsets[-1]) == 0 and n_channels == 1


def test_pooled_totals_should_total_zero_for_a_bigwig_holding_no_data(tmp_path):
    """Test the totals of a bigWig that names contigs and holds no interval.

    Given:
        A bigWig naming both contigs and holding no interval.
    When:
        Windows over both contigs are totalled.
    Then:
        Every total should be zero, rather than the read raising for
        the index the file lacks.
    """

    # Arrange
    path = builders.write_bigwig(tmp_path / "s.bw", TWO_CONTIGS, [])
    windows = span_windows(TWO_CONTIGS, 60, 97)

    # Act
    totals = group_sums(windows, [path], [1])

    # Assert
    assert float(totals.abs().sum()) == 0.0


def test_pooled_totals_should_total_a_bigwig_as_the_track_of_its_values(
    bigwig_pair,
):
    """Test the totals of a bigWig against a track holding the same values.

    Given:
        A bigWig, the counts track holding its values base by base,
        and windows tiling both contigs, overlapping and reaching past
        either end.
    When:
        Each one's windows are totalled.
    Then:
        The totals should be identical, so the count filters and the
        outlier mask keep the same windows whichever the signal is.
    """

    # Arrange
    bigwig, track = bigwig_pair
    windows = span_windows(TWO_CONTIGS, 150, 97)

    # Act
    from_bigwig = group_sums(windows, [bigwig], [1]).numpy()
    from_track = group_sums(windows, [track], [1]).numpy()

    # Assert
    numpy.testing.assert_array_equal(from_bigwig, from_track)
    assert from_bigwig.sum() > 0


def last_base_windows():
    """Return one window per contig, from 40 bases before its end to 30 past it."""

    return window_frame(
        [(chrom, length - 40, length + 30) for chrom, length in TWO_CONTIGS.items()]
    )


def test_group_track_should_end_coverage_at_a_span_closing_on_its_contigs_last_base(
    last_base_spans,
):
    """Test the grouping of spans that end on their contigs' last bases.

    Given:
        A ``"span"`` track of records ending on each contig's last
        base, and a window per contig reaching 30 bases past its end.
    When:
        The windows are grouped and densified.
    Then:
        Each should equal pysam's depth inside the contig and read zero
        past it, so no site lies past a contig's end.
    """

    # Arrange
    track, depth = last_base_spans
    windows = last_base_windows()

    # Act
    dense = densify(cache.group_track(windows, [track]), windows)

    # Assert
    for index, (chrom, length) in enumerate(TWO_CONTIGS.items()):
        expected = numpy.concatenate((depth[chrom][length - 40 :], numpy.zeros(30)))
        numpy.testing.assert_array_equal(dense[index][0], expected)


def test_pooled_totals_should_end_coverage_at_a_span_closing_on_its_contigs_last_base(
    last_base_spans,
):
    """Test the totals of spans that end on their contigs' last bases.

    Given:
        A ``"span"`` track of records ending on each contig's last
        base, and a window per contig reaching 30 bases past its end.
    When:
        The windows are totalled.
    Then:
        Each total should be pysam's depth summed over the part of the
        window inside its contig, with nothing past the end counted.
    """

    # Arrange
    track, depth = last_base_spans
    windows = last_base_windows()

    # Act
    totals = group_sums(windows, [track], [1]).numpy()[:, 0]

    # Assert
    expected = [
        depth[chrom][length - 40 :].sum() for chrom, length in TWO_CONTIGS.items()
    ]
    assert totals.tolist() == expected


def test_group_track_should_group_counts_and_coverage_channels_side_by_side(
    corpus, deltas
):
    """Test a channel set mixing the two signals.

    Given:
        A channel of counts and a channel of coverage deltas at a scale
        of a half.
    When:
        Windows across both are grouped and densified.
    Then:
        The counts should read as their values and the coverage as the
        spans' per-base coverage times the half, each in its own
        channel.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    windows = window_frame([("chr1", 5, 40), ("chr1", 18, 22), ("chr2", 0, 10)])

    # Act
    dense = densify(cache.group_track(windows, [corpus.tracks[0], deltas]), windows)

    # Assert
    store = sources.TrackStore([corpus.tracks[0], deltas])
    for index, (chrom, start, end) in enumerate(windows.iter_rows()):
        numpy.testing.assert_array_equal(
            dense[index], store.window(chrom, start, end).numpy()
        )
    numpy.testing.assert_array_equal(dense[0][1], coverage(SPANS, 5, 40) * 0.5)


def test_pooled_totals_should_total_counts_and_coverage_channels_side_by_side(
    corpus, deltas
):
    """Test the totals of a channel set mixing the two signals.

    Given:
        A channel of counts and a channel of coverage deltas at a scale
        of a half, each its own group.
    When:
        Windows across both are totalled.
    Then:
        The counts group should total the values recorded inside each
        window and the coverage group the spans' coverage over it times
        the half.
    """

    # Arrange
    windows = window_frame([("chr1", 5, 40), ("chr1", 18, 22), ("chr2", 0, 10)])

    # Act
    totals = group_sums(windows, [corpus.tracks[0], deltas], [1, 1])

    # Assert
    assert totals[:, 0].tolist() == [4.0, 0.0, 2.0]
    assert totals[:, 1].tolist() == [
        coverage(SPANS, 5, 40).sum() * 0.5,
        coverage(SPANS, 18, 22).sum() * 0.5,
        0.0,
    ]


@settings(FILE_BACKED, max_examples=25)
@given(spans=span_sets, bounds=window_sets)
def test_group_track_should_densify_coverage_to_the_spans_for_any_window_set(
    tmp_path_factory, spans, bounds
):
    """Test the coverage grouping against independently built coverage.

    Given:
        Any spans over one contig, written as the boundary events a
        pileup writes, and any window set over that contig, empty
        windows included.
    When:
        They are grouped and each window densified.
    Then:
        Every window should equal the coverage the spans imply, built
        here one base at a time.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    path, spans = span_track(tmp_path_factory, spans)
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in bounds])

    # Act
    dense = densify(cache.group_track(windows, [path]), windows)

    # Assert
    for index, (_, start, end) in enumerate(windows.iter_rows()):
        numpy.testing.assert_array_equal(dense[index][0], coverage(spans, start, end))


@settings(FILE_BACKED, max_examples=25)
@given(spans=span_sets, bounds=window_sets)
def test_pooled_totals_should_total_coverage_to_the_spans_for_any_window_set(
    tmp_path_factory, spans, bounds
):
    """Test the coverage totals against independently built coverage.

    Given:
        Any spans over one contig, written as the boundary events a
        pileup writes, and any window set over that contig, empty
        windows included.
    When:
        Its windows are totalled.
    Then:
        Every total should be the sum of the coverage the spans imply
        over the window, built here one base at a time.
    """

    # Arrange
    path, spans = span_track(tmp_path_factory, spans)
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in bounds])

    # Act
    totals = group_sums(windows, [path], [1]).numpy()[:, 0]

    # Assert
    for index, (_, start, end) in enumerate(windows.iter_rows()):
        assert totals[index] == coverage(spans, start, end).sum()


def test_pooled_totals_should_refuse_a_track_it_cannot_verify_complete(tmp_path):
    """Test the group totals' answer for a track that does not verify.

    Given:
        A track directory whose manifest has been removed, so the
        package cannot verify it complete.
    When:
        Its windows are totalled.
    Then:
        It should raise, for the reason the grouping raises: a total
        taken over a track that may be missing a contig is a plausible
        number with nothing wrong on its face.

    The two readers of a track have to accept the same thing, and a
    total of zero for a contig whose rows were never written is the
    failure that makes it matter.
    """

    # Arrange
    root = str(tmp_path / "partial.track.parquet")
    builders.write_track(root, [("chr1", 10, 1.0)])
    os.remove(quadrat.manifest_path(root))

    # Act & assert
    with pytest.raises(ValueError, match="cannot be verified complete"):
        group_sums(window_frame([("chr1", 8, 16)]), [root], [1])


@pytest.mark.parametrize("fields, message", UNREADABLE_RECORDS, ids=UNREADABLE_IDS)
def test_pooled_totals_should_refuse_a_track_whose_signal_it_cannot_read(
    tmp_path, fields, message
):
    """Test the group totals' answer for a complete track no reader here can read.

    Given:
        A complete track whose record names a signal no reader knows,
        or a known signal at the other's version.
    When:
        Its windows are totalled.
    Then:
        It should raise `ValueError` naming what is wrong with the
        record, rather than total its rows as some signal they may not
        be.
    """

    # Arrange
    root = builders.write_track(str(tmp_path / "t.track.parquet"), [("chr1", 10, 1.0)])
    builders.relabel_track(root, **fields)

    # Act & assert
    with pytest.raises(ValueError, match=message):
        group_sums(window_frame([("chr1", 8, 16)]), [root], [1])


@settings(max_examples=25, deadline=None)
@example(budget=1, channels=[0, 1, 2, 3])
@example(budget=500, channels=[0, 1, 2, 3])
@example(budget=5000, channels=[3, 2, 1, 0])
@given(
    budget=st.integers(1, 10**6),
    channels=st.lists(st.integers(0, 3), min_size=1, max_size=4, unique=True),
)
def test_group_track_should_answer_the_same_arrays_for_any_budget_and_channels(
    mixed, budget, channels
):
    """Test the grouping's independence of its budget over any choice of channels.

    Given:
        Any budget from one byte, which splits the grouping into many
        runs and blocks, to a megabyte, which leaves a contig whole, and
        any non-empty selection of a channel of each kind, in any order.
    When:
        They are grouped within that budget and within the default.
    Then:
        Both should answer the same arrays, value for value and dtype
        for dtype.
    """

    # Arrange
    tracks, joint = mixed
    chosen = [tracks[channel] for channel in channels]

    # Act
    bounded = cache.group_track(joint, chosen, budget=budget)
    unbounded = cache.group_track(joint, chosen)

    # Assert
    assert_same_arrays(bounded, unbounded)


def test_group_track_should_leave_nothing_in_the_scratch_directory_it_is_given(
    mixed, tmp_path
):
    """Test where the grouping works and what it leaves there.

    Given:
        An empty directory named as the scratch directory.
    When:
        A channel of each kind is grouped there.
    Then:
        It should answer the arrays, and leave the directory empty.
    """

    # Arrange
    tracks, joint = mixed

    # Act
    grouped = cache.group_track(joint, tracks, scratch_dir=str(tmp_path))

    # Assert
    assert len(grouped[1]) > 0
    assert list(tmp_path.iterdir()) == []


def test_group_track_should_leave_nothing_in_its_scratch_directory_when_a_bigwig_cannot_be_read(
    tmp_path,
):
    """Test what a grouping that fails leaves in the scratch directory it is given.

    Given:
        Two bigWig channels, the second with its data block zeroed, and
        an empty directory named as the scratch directory.
    When:
        They are grouped there over a window on the block.
    Then:
        It should raise `ValueError` naming the file, and leave the
        directory empty.
    """

    # Arrange
    root = tmp_path / "bigwigs"
    root.mkdir()
    bigwigs = builders.write_bigwigs_with_an_unreadable_block(root, TWO_CONTIGS, 2)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Act & assert
    with pytest.raises(ValueError, match=r"t1\.bw"):
        cache.group_track(
            window_frame([("chr1", 0, 20)]), bigwigs, scratch_dir=str(scratch)
        )
    assert list(scratch.iterdir()) == []


def test_group_track_should_raise_os_error_when_its_scratch_directory_cannot_be_made(
    mixed, tmp_path
):
    """Test a scratch directory named where none can be made.

    Given:
        A scratch directory named under a regular file, where no
        directory can be made.
    When:
        A channel of each kind is grouped there.
    Then:
        It should raise `OSError`, so the directory named is the one the
        grouping works in.
    """

    # Arrange
    tracks, joint = mixed
    blocker = tmp_path / "file"
    blocker.write_bytes(b"")

    # Act & assert
    with pytest.raises(OSError):
        cache.group_track(joint, tracks, scratch_dir=str(blocker / "scratch"))


def test_pooled_totals_should_add_bigwig_channels_in_channel_order_across_groups(
    tmp_path,
):
    """Test the order totals are added in across a group of readers.

    Given:
        33 bigWig channels in one totalling group, read as two groups of
        readers (32 and 1), the last three holding 1e16, -1e16 and 1 at
        one base, so the 1 is the second group of readers' one channel,
        and the rest a value only on the other contig; their ``float64``
        sum is 1 in channel order and 0 in any order that adds 1 before
        the two cancel.
    When:
        A window over that base is totalled.
    Then:
        The total should be 1.
    """

    # Arrange
    values = [None] * 30 + [1e16, -1e16, 1.0]
    bigwigs = builders.write_bigwigs(
        tmp_path,
        TWO_CONTIGS,
        [
            [("chr2", 0, 1.0)] if value is None else [("chr1", 7, value)]
            for value in values
        ],
    )

    # Act
    totals = group_sums(window_frame([("chr1", 0, 20)]), bigwigs, [33])

    # Assert
    assert totals.tolist() == [[1.0]]


def test_pooled_totals_should_add_bigwig_channels_before_the_other_channels(
    tmp_path,
):
    """Test the order a window's totals are added in when channel kinds are mixed.

    Given:
        A channel of counts holding 1 at one base, then two bigWig
        channels holding 1e16 and -1e16 there, in one totalling group;
        their ``float64`` sum is 0 in channel order and 1 where the
        bigWigs are added first.
    When:
        A window over that base is totalled.
    Then:
        The total should be 1: the bigWig channels in channel order,
        then the others.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    counts = builders.write_track(str(tmp_path / "c.track.parquet"), [("chr1", 7, 1.0)])
    bigwigs = builders.write_bigwigs(
        tmp_path, TWO_CONTIGS, [[("chr1", 7, 1e16)], [("chr1", 7, -1e16)]]
    )

    # Act
    totals = group_sums(window_frame([("chr1", 0, 20)]), [counts, *bigwigs], [3])

    # Assert
    assert totals.tolist() == [[1.0]]


def test_pooled_totals_should_add_concurrent_sources_before_the_others():
    """Test the one order a group's channels are added in.

    Given:
        Three channels in one group whose totals add to different
        values in different orders, the last a source that sets
        ``concurrent``; and the same totals from three sources that do
        not.
    When:
        Each is pooled.
    Then:
        The concurrent source's channel should be added first and the
        others after it in channel order, which gives another total
        than plain channel order does.
    """

    # Arrange
    totals = numpy.array([[1e16, 1.0, -1e16]], dtype=numpy.float64)
    last_concurrent = [SerialSource(), SerialSource(), ConcurrentSource()]
    none_concurrent = [SerialSource(), SerialSource(), SerialSource()]

    # Act
    pooled = cache.pooled_totals(totals, last_concurrent, [3])
    in_channel_order = cache.pooled_totals(totals, none_concurrent, [3])

    # Assert
    assert pooled.dtype == torch.float32
    assert pooled.tolist() == [[1.0]]
    assert in_channel_order.tolist() == [[0.0]]


def test_pooled_totals_should_refuse_sizes_that_miss_a_channel():
    """Test that pooling refuses a grouping that does not cover the channels.

    Given:
        Totals of two channels and group sizes summing to three.
    When:
        They are pooled.
    Then:
        It should raise `ValueError`.
    """

    # Arrange
    totals = numpy.zeros((1, 2), dtype=numpy.float64)

    # Act & assert
    with pytest.raises(ValueError, match="sums to 3"):
        cache.pooled_totals(totals, [SerialSource(), SerialSource()], [3])


def test_group_track_should_group_a_source_as_the_track_it_reads(tracks):
    """Test that a source and the shorthand for it group alike.

    Given:
        Tracks given as paths, as sources, and as one stack of them.
    When:
        Each is grouped over the same windows.
    Then:
        All three should produce the same arrays and the same channel
        count.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    read = [sources.as_source(track) for track in tracks]

    # Act
    by_path = cache.group_track(windows, tracks)
    by_source = cache.group_track(windows, read)
    by_stack = cache.group_track(windows, [sources.SourceStack(read)])

    # Assert
    for grouped in (by_source, by_stack):
        assert grouped[4] == by_path[4]
        for mine, theirs in zip(grouped[:4], by_path[:4]):
            assert mine.tobytes() == theirs.tobytes()


def test_group_track_should_count_a_wide_sources_channels_against_the_limit(tracks):
    """Test the channel limit where a source makes several channels.

    Given:
        A list of stacks, fewer entries than the channel index holds
        and more channels than it does.
    When:
        They are grouped.
    Then:
        It should raise `ValueError` naming the limit.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    stack = sources.SourceStack([sources.as_source(track) for track in tracks])
    limit = numpy.iinfo(numpy.int16).max

    # Act & assert
    with pytest.raises(ValueError, match="more channels than"):
        cache.group_track(windows, [stack] * (limit // 2 + 1))


def test_group_track_should_group_more_bigwigs_than_one_group_of_readers(
    many_bigwigs, machine, mocker
):
    """Test a grouping of more bigWig channels than are read in one group.

    Given:
        33 bigWig channels, and the counts tracks holding their values,
        on a machine of sixteen CPUs, where several channels are read at
        once, the first channel's reads made to finish last.
    When:
        Each set is grouped over windows on both contigs.
    Then:
        The two should answer the same arrays.
    """

    # Arrange
    machine(16, 64 * 2**30)
    bigwigs, tracks = many_bigwigs
    windows = span_windows(TWO_CONTIGS, 60, 37)
    real = figwig.BigWigReader.read

    def read(reader, *args, **kwargs):
        # The first channel's reads finish last, so its sites join their
        # contig's run after every other channel's.
        if reader.path.endswith("t0.bw"):
            time.sleep(0.05)
        return real(reader, *args, **kwargs)

    mocker.patch.object(figwig.BigWigReader, "read", read)

    # Act
    from_bigwigs = cache.group_track(windows, bigwigs)
    from_tracks = cache.group_track(windows, tracks)

    # Assert
    assert len(from_bigwigs[1]) > 0
    assert_same_arrays(from_bigwigs, from_tracks)


@pytest.mark.parametrize("budget", [True, 2.5, "1"])
def test_group_track_should_raise_type_error_for_a_budget_that_is_not_an_integer(
    mixed, budget
):
    """Test the refusal of a budget of the wrong type.

    Given:
        A bool, a float or a string as the budget.
    When:
        The channels are grouped.
    Then:
        It should raise `TypeError` naming ``budget``.
    """

    # Arrange
    tracks, joint = mixed

    # Act & assert
    with pytest.raises(TypeError, match="budget"):
        cache.group_track(joint, tracks, budget=budget)


@pytest.mark.parametrize("budget", [0, -1])
def test_group_track_should_raise_value_error_for_a_budget_below_one(mixed, budget):
    """Test the refusal of a budget of no bytes.

    Given:
        A budget of zero or less.
    When:
        The channels are grouped.
    Then:
        It should raise `ValueError` naming ``budget``.
    """

    # Arrange
    tracks, joint = mixed

    # Act & assert
    with pytest.raises(ValueError, match="budget"):
        cache.group_track(joint, tracks, budget=budget)


def test_group_track_should_group_a_bigwig_alike_whole_and_in_blocks_of_one_window(
    mixed,
):
    """Test one bigWig channel grouped in one block a contig and in many.

    Given:
        The bigWig channel of ``mixed`` alone, whose sites on a contig
        are one run at any budget, so its every block is drawn from one
        run.
    When:
        It is grouped at the default budget, a block a contig, and
        within one byte, a block a window.
    Then:
        Both should answer the same arrays.
    """

    # Arrange
    tracks, joint = mixed

    # Act
    whole = cache.group_track(joint, tracks[3:])
    split = cache.group_track(joint, tracks[3:], budget=1)

    # Assert
    assert_same_arrays(whole, split)
    assert len(whole[1]) > 0


def test_pooled_totals_should_total_more_bigwigs_than_one_group_of_readers(
    many_bigwigs,
):
    """Test totals over more bigWig channels than are read in one group.

    Given:
        33 bigWig channels, and the counts tracks holding their values.
    When:
        Each set is totalled over windows on both contigs, in groups of
        one channel, and of every channel.
    Then:
        The two should answer the same totals.
    """

    # Arrange
    bigwigs, tracks = many_bigwigs
    windows = span_windows(TWO_CONTIGS, 60, 37)

    # Act
    from_bigwigs = [group_sums(windows, bigwigs, sizes) for sizes in ([1] * 33, [33])]
    from_tracks = [group_sums(windows, tracks, sizes) for sizes in ([1] * 33, [33])]

    # Assert
    for bigwig_totals, track_totals in zip(from_bigwigs, from_tracks):
        assert torch.equal(bigwig_totals, track_totals)
    assert from_bigwigs[1].sum() > 0


def test_make_scratch_dir_should_make_an_empty_directory_where_named(tmp_path):
    """Test a scratch directory made under a named root.

    Given:
        A named scratch root and a prefix.
    When:
        A scratch directory is made.
    Then:
        It should be an empty directory under that root whose name
        starts with the prefix.
    """

    # Act
    made = cache.make_scratch_dir("quadrat-x-", str(tmp_path))

    # Assert
    assert os.path.dirname(made) == str(tmp_path)
    assert os.path.basename(made).startswith("quadrat-x-")
    assert os.listdir(made) == []


def test_make_scratch_dir_should_follow_the_environment_when_unnamed(
    tmp_path, monkeypatch
):
    """Test the scratch root a caller names nothing for.

    Given:
        No scratch root, and ``QUADRAT_SCRATCH_DIR`` set.
    When:
        A scratch directory is made.
    Then:
        It should sit under the directory the variable names.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(tmp_path))

    # Act
    made = cache.make_scratch_dir("quadrat-x-")

    # Assert
    assert os.path.dirname(made) == str(tmp_path)


class TestSiteReader:
    """Draws read through `quadrat.cache.SiteReader`, from a grouping held in memory and from a filled `quadrat.cache.WindowSignalCache`."""

    @pytest.mark.parametrize("holder", HOLDERS)
    def test_window_should_read_back_what_a_coordinate_read_returns(
        self, tracks, holder, tmp_path_factory
    ):
        """Test the cache against the reader, over every window.

        Given:
            A cache built for three windows, in each holder: grouped in memory or a filled store.
        When:
            Each window is read at no jitter.
        Then:
            It should equal what `TrackStore` reads over the same
            interval, so the cache and a coordinate read describe one
            signal whichever holder holds the arrays.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 396, 404)])
        store = sources.TrackStore(tracks)

        # Act
        built = reader_of(windows, tracks, holder, tmp_path_factory)

        # Assert
        for index, (chrom, start, end) in enumerate(
            zip(windows["chrom"], windows["sig_start"], windows["sig_end"])
        ):
            expected = store.window(chrom, start, end).numpy()
            read = built.window(index, 0, int(end) - int(start)).numpy()
            assert numpy.array_equal(read, expected), index

    @pytest.mark.parametrize("holder", HOLDERS)
    def test_window_should_match_the_store_at_every_jitter(
        self, corpus, tracks, holder, tmp_path_factory
    ):
        """Test every draw the corpus's geometry admits against the reader.

        Given:
            A window around every recorded row, each spanning the
            corpus's output window plus its jitter bound on both sides,
            cached in each holder: grouped in memory or a filled store.
        When:
            Every window is drawn at every jitter from zero to twice the
            bound, at the output window's length.
        Then:
            Each draw should equal what `TrackStore` reads over the span
            that jitter selects, so the shift a sampler applies lands
            every row where a coordinate read puts it.
        """

        # Arrange
        length, bound = corpus.out_window, corpus.max_jitter
        span = length + 2 * bound
        rows = [
            (chrom, pos)
            for channel in (CHANNEL_0, CHANNEL_1)
            for chrom, pos, _ in channel
        ]
        starts = sorted({(chrom, max(0, pos - span // 2)) for chrom, pos in rows})
        windows = window_frame([(chrom, start, start + span) for chrom, start in starts])
        store = sources.TrackStore(tracks)
        built = reader_of(windows, tracks, holder, tmp_path_factory)

        # Act
        draws = {
            (index, jitter): built.window(index, jitter, length).numpy()
            for index in range(len(starts))
            for jitter in range(2 * bound + 1)
        }

        # Assert
        for (index, jitter), drawn in draws.items():
            chrom, start = starts[index]
            expected = store.window(chrom, start + jitter, start + jitter + length)
            assert numpy.array_equal(drawn, expected.numpy()), (index, jitter)

    def test_window_should_total_a_position_recorded_twice(self, duplicate_tracks):
        """Test what a duplicated position reads as in a draw.

        Given:
            A cache over a track recording one position twice, with
            different values.
        When:
            The window covering it is drawn.
        Then:
            That column should hold the sum of the two, because a track
            promises one value per position and nothing rejects one
            that breaks the promise -- so every reader of it has to
            answer the same sum, or the readers disagree silently.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), duplicate_tracks, "grouped")

        # Act
        drawn = built.window(0, 0, 8).numpy()

        # Assert
        assert drawn[0][2] == 5.0

    def test_window_should_shift_the_draw_by_the_jitter(self, tracks):
        """Test what the jitter offset does to a read.

        Given:
            A cache over one window with rows at known offsets.
        When:
            The window is read at a jitter of two.
        Then:
            Every row should move two columns toward the start, because
            the jitter is the draw's displacement within the window
            rather than a second coordinate to search by.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        read = built.window(0, 2, 8).numpy()

        # Assert
        assert read[0].tolist() == [1.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert read[1].tolist() == [0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def test_window_should_drop_a_row_the_jitter_moves_before_the_start(self, tracks):
        """Test a draw jittered past the low edge.

        Given:
            A cache whose window holds a row two columns in.
        When:
            It is read at a jitter of three, moving that row before the
            start.
        Then:
            That row should be dropped and the rest kept, so a draw
            near a contig edge reads as zeros there rather than raising
            or wrapping.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        read = built.window(0, 3, 8).numpy()

        # Assert
        assert read[0].tolist() == [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        assert read[1].tolist() == [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def test_window_should_drop_a_row_that_falls_past_the_length(self, tracks):
        """Test a draw shorter than the window it was grouped over.

        Given:
            A cache grouped over an eight-base window.
        When:
            Three bases of it are read.
        Then:
            Only the rows inside those three should appear, so the
            length asked for bounds the answer rather than the span the
            grouping used.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        read = built.window(0, 0, 3).numpy()

        # Assert
        assert tuple(read.shape) == (2, 3)
        assert read[0].tolist() == [0.0, 0.0, 1.0]
        assert read[1].sum() == 0

    def test_window_should_mirror_the_draw_when_reverse_complemented(self, tracks):
        """Test the mirrored read against gathering and flipping.

        Given:
            A cache over one window.
        When:
            The draw is read mirrored, and read plainly and flipped.
        Then:
            The two should agree, so applying the mirror during the
            scatter is the same answer as the two passes over the dense
            tensor it replaces.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        mirrored = built.window(0, 0, 8, reverse_complement=True).numpy()

        # Assert
        plain = built.window(0, 0, 8).numpy()
        assert numpy.array_equal(mirrored, numpy.flip(plain, axis=1))

    def test_window_should_mirror_a_jittered_draw_about_the_length(self, tracks):
        """Test the jitter and the mirror applied to one draw together.

        Given:
            A cache over one window and a non-zero jitter.
        When:
            The draw is read mirrored at that jitter, and read plainly
            at that jitter and flipped afterwards.
        Then:
            The two should agree, because the mirror is taken after the
            shift rather than mixed into it.

        Each of the two is covered alone, and a mirror that absorbed
        the jitter a second time would pass every test that sets only
        one of them.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        mirrored = built.window(0, 2, 8, reverse_complement=True).numpy()
        flipped = numpy.flip(built.window(0, 2, 8).numpy(), axis=1)

        # Assert
        assert numpy.array_equal(mirrored, flipped)

    def test_window_should_mirror_about_the_length_it_was_asked_for(self, tracks):
        """Test a mirrored draw whose length is not the grouped span.

        Given:
            A cache grouped over an eight-base window.
        When:
            A mirrored draw is read at twice that length.
        Then:
            It should be mirrored about the length asked for, so a draw
            padded past the span it was grouped over still reads as the
            reverse of the plain draw.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        mirrored = built.window(0, 0, 16, reverse_complement=True).numpy()
        flipped = numpy.flip(built.window(0, 0, 16).numpy(), axis=1)

        # Assert
        assert numpy.array_equal(mirrored, flipped)

    def test_window_should_permute_the_channels_of_a_mirrored_draw(self, tracks):
        """Test the channel permutation a mirror applies.

        Given:
            A cache over two channels and a permutation swapping them.
        When:
            The draw is read mirrored with that permutation.
        Then:
            It should equal flipping the plain read and then swapping
            its rows, because a stranded pair exchanges roles under
            reverse-complement while the positions mirror.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")
        swap = numpy.array([1, 0])

        # Act
        mirrored = built.window(0, 0, 8, reverse_complement=True, perm=swap).numpy()

        # Assert
        plain = numpy.flip(built.window(0, 0, 8).numpy(), axis=1)
        assert numpy.array_equal(mirrored, plain[swap])

    def test_window_should_apply_a_permutation_that_is_not_an_involution(
        self, three_channel
    ):
        """Test a permutation that is not its own inverse.

        Given:
            Three channels and a three-cycle permutation.
        When:
            The draw is read mirrored with it.
        Then:
            Each channel's row should land where the permutation sends
            it rather than where its inverse would, which a swap of two
            channels cannot distinguish.
        """

        # Arrange
        pytest.importorskip("polars_bio")
        built = reader_of(
            window_frame([("chr1", 8, 16)]), three_channel.tracks, "grouped"
        )
        cycle = numpy.array([1, 2, 0])

        # Act
        mirrored = built.window(0, 0, 8, reverse_complement=True, perm=cycle).numpy()

        # Assert
        plain = numpy.flip(built.window(0, 0, 8).numpy(), axis=1)
        assert numpy.array_equal(mirrored[cycle], plain)

    @pytest.mark.parametrize(
        "perm",
        [[1, 1], [-1, 0], [0, 1, 2], [0], [2, 0]],
        ids=["repeated", "negative", "too_long", "too_short", "out_of_range"],
    )
    def test_window_should_refuse_a_perm_that_is_not_a_permutation(self, tracks, perm):
        """Test what a mirrored draw does with a permutation it cannot use.

        Given:
            A cache over two channels, and a channel mapping that is
            not a permutation of its channels.
        When:
            A mirrored draw is read with it.
        Then:
            It should refuse, because every one of these otherwise
            answers a draw: a repeated entry sums two channels onto one
            row and leaves another empty, a negative entry indexes from
            the end, a long one is ignored, and only an entry past the
            last channel raises anything at all -- from numpy, naming
            nothing.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act & assert
        with pytest.raises(ValueError, match="permutation"):
            built.window(0, 0, 8, reverse_complement=True, perm=perm)

    def test_window_should_leave_the_channels_alone_for_an_unmirrored_draw(self, tracks):
        """Test what a permutation does without a mirror.

        Given:
            A cache over two channels and a permutation swapping them.
        When:
            An unmirrored draw is read with it.
        Then:
            The channels should be left alone, because the permutation
            is what a mirror applies and not a channel reordering of
            its own.
        """

        # Arrange
        built = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")
        swap = numpy.array([1, 0])

        # Act
        plain = built.window(0, 0, 8).numpy()
        permuted = built.window(0, 0, 8, perm=swap).numpy()

        # Assert
        assert numpy.array_equal(plain, permuted)

    def test_window_should_answer_zeros_for_a_window_holding_nothing(self, tracks):
        """Test a window no channel recorded a position in.

        Given:
            A cache whose window set includes one window with no rows
            in any channel.
        When:
            That window is read.
        Then:
            It should be the full shape and all zero, because a window
            near a contig edge is routine and a read of it must be a
            shape rather than a refusal.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16), ("chr1", 500, 520)])
        built = reader_of(windows, tracks, "grouped")

        # Act
        empty = built.window(1, 0, 20).numpy()

        # Assert
        assert tuple(empty.shape) == (2, 20)
        assert empty.sum() == 0

    @pytest.mark.parametrize("holder", HOLDERS)
    @pytest.mark.parametrize("index", [-1, -2, -3, 2])
    def test_window_should_refuse_an_index_outside_its_windows(
        self, tracks, holder, index, tmp_path_factory
    ):
        """Test a draw from a window the cache was not built for.

        Given:
            A cache built for two windows, grouped in memory or a filled store.
        When:
            A window is read at a negative index, or one past the last.
        Then:
            It should raise `IndexError` naming the range.
        """

        # Arrange
        built = reader_of(
            window_frame([("chr1", 8, 16), ("chr1", 20, 28)]),
            tracks,
            holder,
            tmp_path_factory,
        )

        # Act & assert
        with pytest.raises(IndexError, match=r"range\(0, 2\).*got {}\.".format(index)):
            built.window(index, 0, 8)

    @pytest.mark.parametrize(
        "index",
        [
            1.0,
            0.5,
            -0.5,
            True,
            numpy.array([1]),
            torch.tensor(1),
            torch.tensor([1]),
        ],
        ids=repr,
    )
    def test_window_should_refuse_an_index_that_is_not_an_integer(self, tracks, index):
        """Test a draw at an index that is not an integer.

        Given:
            A cache built for two windows.
        When:
            A window is read at a float, a `bool`, a one-element array,
            or a tensor of either shape.
        Then:
            It should raise `TypeError` naming the index, rather than a
            range complaint, an error from numpy naming nothing, or a
            read of window ``1``.
        """

        # Arrange
        built = reader_of(
            window_frame([("chr1", 8, 16), ("chr1", 20, 28)]), tracks, "grouped"
        )

        # Act & assert
        with pytest.raises(TypeError, match="index must be an integer"):
            built.window(index, 0, 8)

    @pytest.mark.parametrize(
        "jitter, length",
        [(1.5, 4), (True, 4), (0, 4.0)],
    )
    def test_window_should_raise_for_a_jitter_or_length_that_is_not_an_integer(
        self, jitter, length
    ):
        """Test that a draw's jitter and length are refused rather than truncated.

        Given:
            A cache of one window.
        When:
            A window is drawn with a float or bool jitter, or a float length.
        Then:
            It should raise `TypeError`.
        """

        # Arrange
        reader = builders.grouped_reader(
            (
                numpy.array([0, 1], dtype=numpy.int64),
                numpy.array([1], dtype=numpy.int32),
                numpy.array([1.0], dtype=numpy.float32),
                numpy.array([0], dtype=numpy.int16),
                1,
            )
        )

        # Act & assert
        with pytest.raises(TypeError):
            reader.window(0, jitter, length)

    def test_windows_should_raise_when_its_draw_arguments_differ_in_count(self):
        """Test that a fetch's draws must match in count.

        Given:
            A cache over three windows.
        When:
            ``windows`` is asked for two windows with one jitter.
        Then:
            It should raise `ValueError` naming the counts, rather than
            answer one draw.
        """

        # Arrange
        made = builders.grouped_reader(builders.empty_grouped(3))

        # Act & assert
        with pytest.raises(ValueError, match="2 indices, 1 jitters"):
            made.windows([0, 1], [0], 4, [False, False])

    @pytest.mark.parametrize("index", [numpy.int64(1), numpy.uint8(1)], ids=repr)
    def test_window_should_read_a_numpy_integer_index(self, tracks, index):
        """Test a draw at an index that is an integer but not a Python `int`.

        Given:
            A cache built for two windows, the second holding signal.
        When:
            The second window is read at a numpy integer.
        Then:
            It should answer what ``window(1)`` answers, which is not
            the empty run a misread index would give.
        """

        # Arrange
        built = reader_of(
            window_frame([("chr1", 20, 28), ("chr1", 8, 16)]), tracks, "grouped"
        )
        expected = built.window(1, 0, 8)
        assert expected.abs().sum() > 0

        # Act
        read = built.window(index, 0, 8)

        # Assert
        assert torch.equal(read, expected)

    def test_window_should_answer_a_draw_the_caller_may_write_to(
        self, tracks, tmp_path_factory
    ):
        """Test whether a draw aliases the arrays behind it.

        Given:
            A mapped cache and a draw read from it.
        When:
            The draw is written to in place and the same draw read
            again.
        Then:
            The second read should be unchanged, because a worker
            normalising a batch in place must not corrupt a mapping
            every other worker shares.
        """

        # Arrange
        built = reader_of(
            window_frame([("chr1", 8, 16)]), tracks, "store", tmp_path_factory
        )
        first = built.window(0, 0, 8)
        expected = first.numpy().copy()

        # Act
        first += 99.0

        # Assert
        assert numpy.array_equal(built.window(0, 0, 8).numpy(), expected)

    @settings(FILE_BACKED, max_examples=25)
    @given(spans=window_sets, holder=st.sampled_from(HOLDERS))
    def test_window_should_answer_the_same_after_a_pickle_round_trip(
        self, tracks, spans, holder, tmp_path_factory
    ):
        """Test the crossing a spawned worker makes, over the domain.

        Given:
            Any window set over one contig, cached in either holder,
            with every window already read so a mapped cache's arrays
            are open.
        When:
            The cache is pickled, restored, and every window read again.
        Then:
            Each draw and the counts should be identical, because under
            spawn a worker holds only what the pickle carried, whichever
            holder holds the arrays.
        """

        # Arrange
        windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])
        built = reader_of(windows, tracks, holder, tmp_path_factory)
        lengths = [
            max(1, int(end) - int(start))
            for start, end in zip(windows["sig_start"], windows["sig_end"])
        ]
        expected = [
            built.window(index, 0, length).numpy()
            for index, length in enumerate(lengths)
        ]

        # Act
        restored = pickle.loads(pickle.dumps(built))

        # Assert
        assert restored.n_channels == built.n_channels
        for index, length in enumerate(lengths):
            read = restored.window(index, 0, length).numpy()
            assert numpy.array_equal(read, expected[index]), index

    @settings(FILE_BACKED, max_examples=25)
    @given(
        jitter=st.integers(min_value=-8, max_value=8),
        length=st.integers(min_value=1, max_value=16),
        mirrored=st.booleans(),
    )
    def test_window_should_mirror_any_draw_it_can_answer_plainly(
        self, tracks, jitter, length, mirrored
    ):
        """Test the draw arithmetic as one invariant over its three inputs.

        Given:
            Any jitter within the window, any length up to twice the span,
            and either mirror setting, over one cache held in memory.
        When:
            The draw is read.
        Then:
            A mirrored draw should equal the plain draw flipped, and no
            draw should carry more non-zero entries than the window
            holds rows, so the three inputs compose rather than
            interacting.

        The example-based tests cover each input alone and the jitter
        and mirror together; this covers the domain, which is where an
        off-by-one in the mirror at an odd length would live.
        """

        # Arrange
        held = reader_of(window_frame([("chr1", 8, 16)]), tracks, "grouped")

        # Act
        drawn = held.window(0, jitter, length, reverse_complement=mirrored).numpy()
        plain = held.window(0, jitter, length).numpy()

        # Assert
        assert tuple(drawn.shape) == (2, length)
        if mirrored:
            assert numpy.array_equal(drawn, numpy.flip(plain, axis=1))
        assert numpy.count_nonzero(drawn) <= len(held.arrays[1])


def test_default_cache_dir_should_follow_the_environment_on_every_call(monkeypatch):
    """Test that the cache directory is read per call, not once.

    Given:
        A cache directory named in the environment, then renamed.
    When:
        The default is asked for after each.
    Then:
        It should follow, so a process that sets the variable after
        importing this package is not left pointed at the real user
        cache.

    The suite's own guard rests on this: it assigns the variable before
    anything imports the package, and a reader that resolved once at
    import would have already answered.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_CACHE_DIR", "/tmp/first")

    # Act
    first = cache.default_cache_dir()
    monkeypatch.setenv("QUADRAT_CACHE_DIR", "/tmp/second")
    second = cache.default_cache_dir()

    # Assert
    assert first == os.path.join("/tmp/first", "windows")
    assert second == os.path.join("/tmp/second", "windows")


def test_default_cache_dir_should_put_each_kind_in_a_directory_of_its_own(monkeypatch):
    """Test that window entries and managed track entries share a root.

    Given:
        A cache directory named in the environment.
    When:
        The default is asked for windows and for tracks.
    Then:
        Each should be a directory of its own, named for its kind,
        under that root.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_CACHE_DIR", "/tmp/root")

    # Act & assert
    assert cache.default_cache_dir("windows") == os.path.join("/tmp/root", "windows")
    assert cache.default_cache_dir("tracks") == os.path.join("/tmp/root", "tracks")


def test_default_cache_dir_should_raise_value_error_for_an_unknown_kind():
    """Test the refusal of a kind of entry this package does not persist.

    Given:
        A kind that is neither ``"windows"`` nor ``"tracks"``.
    When:
        The default is asked for it.
    Then:
        It should raise `ValueError` naming the two kinds.
    """

    # Act & assert
    with pytest.raises(ValueError, match="'windows', 'tracks'"):
        cache.default_cache_dir("bigwigs")


@pytest.mark.parametrize("kind", ["windows", "tracks"])
def test_default_cache_dir_should_fall_back_to_the_xdg_convention(monkeypatch, kind):
    """Test where entries go with no variable of our own set.

    Given:
        No ``QUADRAT_CACHE_DIR`` and an ``XDG_CACHE_HOME``, for window
        entries and for managed track entries.
    When:
        The default is asked for.
    Then:
        It should sit under the XDG directory, named for this package
        and then for the kind, so caching works with no configuration
        and relocating the whole user cache relocates this too.
    """

    # Arrange
    monkeypatch.delenv("QUADRAT_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", "/tmp/xdg")

    # Act & assert
    assert cache.default_cache_dir(kind) == os.path.join("/tmp/xdg", "quadrat", kind)


@pytest.mark.parametrize("kind", ["windows", "tracks"])
def test_default_cache_dir_should_fall_back_to_a_home_relative_default(
    monkeypatch, kind
):
    """Test where entries go with nothing in the environment at all.

    Given:
        Neither the package's variable nor the XDG one set, and a home
        directory of its own, for window entries and for managed track
        entries.
    When:
        The default is asked for.
    Then:
        It should sit under that home directory, because caching has to
        need no configuration -- this is the tier a first run lands in.
    """

    # Arrange
    monkeypatch.delenv("QUADRAT_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", "/home/someone")

    # Act
    resolved = cache.default_cache_dir(kind)

    # Assert
    assert resolved == os.path.join("/home/someone", ".cache", "quadrat", kind)


@pytest.mark.parametrize("variable", ["QUADRAT_CACHE_DIR", "XDG_CACHE_HOME"])
def test_default_cache_dir_should_expand_a_home_relative_variable(monkeypatch, variable):
    """Test the spelling a shell would hand either variable.

    Given:
        A tilde-relative path in one of the two variables.
    When:
        The default is asked for.
    Then:
        It should expand to the home directory, because a variable set
        by hand carries whatever a shell does not expand for it.
    """

    # Arrange
    monkeypatch.delenv("QUADRAT_CACHE_DIR", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", "/home/someone")
    monkeypatch.setenv(variable, "~/elsewhere")

    # Act
    resolved = cache.default_cache_dir()

    # Assert
    assert resolved.startswith("/home/someone/elsewhere")


def test_default_cache_dir_should_ignore_a_variable_set_to_nothing(monkeypatch):
    """Test a variable exported with an empty value.

    Given:
        The package's variable set to the empty string and an XDG
        directory set properly.
    When:
        The default is asked for.
    Then:
        It should fall through to the XDG directory, because an empty
        variable names no directory -- and an export with nothing after
        the equals sign is the ordinary way to get one.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_CACHE_DIR", "")
    monkeypatch.setenv("XDG_CACHE_HOME", "/xdg")

    # Act
    resolved = cache.default_cache_dir()

    # Assert
    assert resolved == os.path.join("/xdg", "quadrat", "windows")


def test_hash_reference_should_index_a_reference_before_hashing_it(tmp_path):
    """Test that a reference with no index is indexed first.

    Given:
        A reference with no index.
    When:
        It is folded into a digest, and then into a second.
    Then:
        An index should exist beside it, and the two digests should be
        equal.
    """

    # Arrange
    fasta = tmp_path / "ref.fa"
    fasta.write_text(">chr1\nACGTACGT\n")
    digests = [hashlib.sha256(), hashlib.sha256()]

    # Act
    for digest in digests:
        cache.hash_reference(digest, str(fasta))

    # Assert
    assert (tmp_path / "ref.fa.fai").is_file()
    assert digests[0].hexdigest() == digests[1].hexdigest()


def test_hash_reference_should_ignore_the_sequence(tmp_path):
    """Test that a key follows a reference's index and not its sequence.

    Given:
        An indexed reference, and then the same reference rewritten to
        other bases of the same lengths and line widths, so its index
        is unchanged.
    When:
        Each is folded into a fresh digest.
    Then:
        The two digests should be equal.
    """

    # Arrange
    fasta = tmp_path / "ref.fa"
    fasta.write_text(">chr1\nACGTACGT\n")
    cache.hash_reference(hashlib.sha256(), str(fasta))
    digests = []

    # Act
    for residues in ("ACGTACGT", "TTTTTTTT"):
        fasta.write_text(">chr1\n{}\n".format(residues))
        digest = hashlib.sha256()
        cache.hash_reference(digest, str(fasta))
        digests.append(digest.hexdigest())

    # Assert
    assert digests[0] == digests[1]


def test_hash_reference_should_change_with_the_contigs(tmp_path):
    """Test that a reference with other contigs keys differently.

    Given:
        Two references at one path, the second with a longer contig.
    When:
        Each is folded into a fresh digest, its stale index removed
        between them.
    Then:
        The two digests should differ.
    """

    # Arrange
    fasta = tmp_path / "ref.fa"
    digests = []

    # Act
    for residues in ("ACGT", "ACGTACGT"):
        fasta.write_text(">chr1\n{}\n".format(residues))
        if (tmp_path / "ref.fa.fai").exists():
            (tmp_path / "ref.fa.fai").unlink()
        hashed = hashlib.sha256()
        cache.hash_reference(hashed, str(fasta))
        digests.append(hashed.hexdigest())

    # Assert
    assert digests[0] != digests[1]


def bounded_windows(rows, margin=4):
    """Return a window frame carrying both bound pairs a cache is built over.

    Each row's ``(chrom, start, end)`` is its output window, and its
    input window is ``margin`` wider on both sides.
    """

    return window_frame(rows).with_columns(
        (polars.col("sig_start") - margin).alias("in_start"),
        (polars.col("sig_end") + margin).alias("in_end"),
    )


def test_joint_windows_should_put_the_peaks_first_and_the_negatives_after():
    """Test the row order of the one window set a cache is built over.

    Given:
        Two peak windows and three negative windows.
    When:
        They are joined.
    Then:
        The frame should hold the peaks in their order and then the
        negatives in theirs.
    """

    # Arrange
    peaks = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    negatives = window_frame([("chr1", 100, 108), ("chr1", 200, 208), ("chr2", 40, 48)])

    # Act
    joint = cache.joint_windows(peaks, negatives)

    # Assert
    assert joint.rows() == peaks.rows() + negatives.rows()
    assert joint.schema == peaks.schema


class TestWindowSignalCache:
    """Tests of `quadrat.cache.WindowSignalCache`, the store over a `quadrat.dynamic.SourceWindows`."""

    def test_open_should_resume_a_store_another_reader_filled(self, pairs, tmp_path):
        """Test that a store is found again under its key and keeps what it holds.

        Given:
            A store under a key with two windows read.
        When:
            The store is opened again under the same key.
        Then:
            It should be the same directory, holding the two records and no
            more.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        first = store_over(channels, pairs.fasta, tmp_path)
        first.window(0, 0, 240)
        first.window(3, 0, 240)
        size = os.path.getsize(os.path.join(first.root, "sites.bin"))

        # Act
        second = store_over(channels, pairs.fasta, tmp_path)
        second.window(0, 0, 240)
        second.window(3, 0, 240)

        # Assert
        assert second.root == first.root
        assert os.path.getsize(os.path.join(second.root, "sites.bin")) == size
        index = numpy.load(os.path.join(second.root, "index.npy"))
        assert (index > 0).sum() == 2

    def test_read_should_answer_read_only_arrays_whether_or_not_it_held_the_window(
        self, tmp_path
    ):
        """Test the arrays a read answers, before and after the store holds the window.

        Given:
            A scratch store over a track held in memory, holding no
            window yet.
        When:
            A window is read, which reads it from the source and keeps
            it, and read again, which slices the store.
        Then:
            Every array either read answers should be read-only.
        """

        # Arrange
        frame = builders.track_rows_frame([("chr1", 5, 1.0), ("chr1", 7, 2.0)])
        store = cache.WindowSignalCache.open(
            windows_over([sources.TrackSource(frame)]), str(tmp_path), scratch=True
        )

        # Act
        read = store.read([0]) + store.read([0])

        # Assert
        arrays = [array for sites, totals in read for array in (*sites, totals)]
        assert not any(array.flags.writeable for array in arrays)

    def test_totals_should_take_its_windows_as_any_iterable(self, tmp_path):
        """Test the totals of windows named by an iterator.

        Given:
            A scratch store over a track held in memory.
        When:
            Two windows' totals are taken as an iterator names them.
        Then:
            They should equal the totals taken as a list names them.
        """

        # Arrange
        frame = builders.track_rows_frame([("chr1", 5, 1.0), ("chr1", 190, 2.0)])
        store = cache.WindowSignalCache.open(
            windows_over([sources.TrackSource(frame)]), str(tmp_path), scratch=True
        )

        # Act
        totals = store.totals(iter([0, 1]))

        # Assert
        assert totals.tobytes() == store.totals([0, 1]).tobytes()

    def test_open_should_raise_for_a_reader_whose_source_has_no_key(self, tmp_path):
        """Test that a store cannot be filed for a source with no key.

        Given:
            A reader over a `TrackSource` of an in-memory frame, which has
            no key.
        When:
            A store of its windows is opened.
        Then:
            It should raise `TypeError`, and make no store.
        """

        # Arrange
        frame = builders.track_rows_frame([("chr1", 5, 1.0)])
        reader = windows_over([sources.TrackSource(frame)])

        # Act & assert
        with pytest.raises(TypeError, match="has no key"):
            cache.WindowSignalCache.open(reader, str(tmp_path / "stores"))
        assert not (tmp_path / "stores").exists()

    def test_open_should_keep_a_source_with_no_key_in_a_scratch_store(self, tmp_path):
        """Test that a scratch store holds a source with no key.

        Given:
            A reader over a `TrackSource` of an in-memory frame, which has
            no key.
        When:
            A scratch store of its windows is opened twice under one
            directory, and a window is read twice from the first.
        Then:
            Each store should be under a name of its own in that
            directory, and the first should keep the window and answer
            what the reader answers.
        """

        # Arrange
        frame = builders.track_rows_frame([("chr1", 5, 1.0), ("chr1", 7, 2.0)])
        reader = windows_over([sources.TrackSource(frame)])

        # Act
        store = cache.WindowSignalCache.open(reader, str(tmp_path), scratch=True)
        other = cache.WindowSignalCache.open(reader, str(tmp_path), scratch=True)
        first = store.window(0, 0, WIDTH)
        second = store.window(0, 0, WIDTH)

        # Assert
        assert os.path.dirname(store.root) == str(tmp_path)
        assert os.path.dirname(other.root) == str(tmp_path)
        assert store.root != other.root
        assert store.n_filled() == 1
        assert torch.equal(first, reader.window(0, 0, WIDTH))
        assert torch.equal(second, first)

    def test_open_should_raise_for_a_store_recording_other_counts(self, pairs, tmp_path):
        """Test that a store whose record disagrees with its reader is refused.

        Given:
            A store of six windows, its record then rewritten to count five.
        When:
            The same reader opens it again.
        Then:
            It should raise `ValueError` naming the store's directory.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        record = os.path.join(store.root, "store.json")
        with open(record) as handle:
            meta = json.load(handle)
        with open(record, "w") as handle:
            json.dump(dict(meta, n_windows=5), handle)

        # Act & assert
        with pytest.raises(ValueError, match="remove the directory"):
            store_over(channels, pairs.fasta, tmp_path)

    def test_open_should_remove_a_stale_staging_directory(self, pairs, tmp_path):
        """Test that a staging directory a killed process left is removed.

        Given:
            A store's name, its store then removed, and a staging sibling
            of that name two hours old and one just made.
        When:
            The store is opened.
        Then:
            The old one should be gone and the new one kept.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        made = store_over(channels, pairs.fasta, tmp_path)
        key = os.path.basename(made.root)
        shutil.rmtree(made.root)
        old, fresh = tmp_path / (key + ".staging-old"), tmp_path / (key + ".staging-new")
        old.mkdir()
        fresh.mkdir()
        hours_ago = time.time() - 7200
        os.utime(old, (hours_ago, hours_ago))

        # Act
        store_over(channels, pairs.fasta, tmp_path)

        # Assert
        assert not old.exists()
        assert fresh.exists()

    @pytest.mark.parametrize("scale", [1.0, 1 / 3, -2.5])
    def test_read_should_answer_the_totals_it_kept(self, pairs, tmp_path, scale):
        """Test the totals a store keeps against the reader's, to the bit.

        Given:
            A stranded channel of counts and an unstranded one of
            coverage over a copy of an alignment, at a whole, a
            fractional or a negative scale, and a store with every window
            read once.
        When:
            The store is opened again, the copy and its index deleted,
            and every window read from the store.
        Then:
            Each window's totals should be the reader's, byte for byte.
        """

        # Arrange
        copy = str(tmp_path / "copy.bam")
        shutil.copyfile(pairs.bams[0], copy)
        shutil.copyfile(pairs.bams[0] + ".bai", copy + ".bai")
        channels = [
            managed.Alignments(copy, Aggregate(unstranded=False, scale_factor=scale)),
            managed.Alignments(
                copy, Aggregate(position="span", unstranded=True, scale_factor=scale)
            ),
        ]
        rows = range(len(WINDOWS))
        store_over(channels, pairs.fasta, tmp_path / "stores").read(rows)
        expected = [
            totals for _, totals in reader_over(channels, pairs.fasta).read(rows)
        ]
        reopened = store_over(channels, pairs.fasta, tmp_path / "stores")
        os.remove(copy)
        os.remove(copy + ".bai")

        # Act
        actual = [totals for _, totals in reopened.read(rows)]

        # Assert
        assert [totals.tobytes() for totals in actual] == [
            totals.tobytes() for totals in expected
        ]

    @settings(FILE_BACKED, max_examples=40)
    @given(
        draws=st.lists(
            st.tuples(
                st.integers(0, len(WINDOWS) - 1),
                st.integers(0, 40),
                st.integers(1, 200),
                st.booleans(),
            ),
            min_size=1,
            max_size=12,
        )
    )
    def test_window_should_answer_what_source_windows_answers(
        self, pairs, tmp_path_factory, draws
    ):
        """Test a store's reads against the reader it fills from.

        Given:
            A fresh store over stranded channels, and any sequence of draws
            at any jitter, length and orientation, some of one window.
        When:
            Each draw is read from the store.
        Then:
            Each should hold the bytes the reader answers for it, whether
            the draw filled its window or found it filled.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams, Aggregate(unstranded=False))]
        store = store_over(channels, pairs.fasta, tmp_path_factory.mktemp("store"))
        reader = reader_over(channels, pairs.fasta)
        perm = numpy.array([1, 0])

        # Act
        actual = [
            store.window(index, jitter, length, mirrored, perm if mirrored else None)
            for index, jitter, length, mirrored in draws
        ]

        # Assert
        for (index, jitter, length, mirrored), read in zip(draws, actual):
            want = reader.window(
                index, jitter, length, mirrored, perm if mirrored else None
            )
            assert read.numpy().tobytes() == want.numpy().tobytes()

    def test_window_should_serve_a_filled_window_without_its_alignments(
        self, pairs, tmp_path
    ):
        """Test that a filled window is read from the store alone.

        Given:
            A store over a copy of an alignment, every window read once,
            at several jitters, plain and mirrored.
        When:
            The copy and its index are deleted and every draw made again
            through the store, reopened.
        Then:
            Each draw should equal the first.
        """

        # Arrange
        copy = str(tmp_path / "copy.bam")
        shutil.copyfile(pairs.bams[0], copy)
        shutil.copyfile(pairs.bams[0] + ".bai", copy + ".bai")
        shutil.copyfile(pairs.fasta, str(tmp_path / "genome.fa"))
        channels = [managed.Alignments(copy)]
        store = store_over(channels, str(tmp_path / "genome.fa"), tmp_path / "stores")
        draws = [
            (index, jitter, mirrored)
            for index in range(len(WINDOWS))
            for jitter in (0, 17, 40)
            for mirrored in (False, True)
        ]
        first = [
            store.window(index, jitter, 200, mirrored)
            for index, jitter, mirrored in draws
        ]
        reopened = cache.WindowSignalCache(store.reader, store.root, store.key)
        os.remove(copy)
        os.remove(copy + ".bai")

        # Act
        again = [
            reopened.window(index, jitter, 200, mirrored)
            for index, jitter, mirrored in draws
        ]

        # Assert
        for left, right in zip(first, again):
            assert torch.equal(left, right)

    def test_window_should_serve_a_filled_window_without_its_tracks_or_bigwigs(
        self, tmp_path
    ):
        """Test that a filled window of tracks and bigWigs is read from the store alone.

        Given:
            A store over a track of counts, a bigWig and a track of
            coverage deltas written for it, every window read once, at
            several jitters, plain and mirrored.
        When:
            The files are deleted and every draw made again through the
            store, reopened.
        Then:
            Each draw should equal the first.
        """

        # Arrange
        files = write_signal_files(tmp_path / "signal")
        paths = [files[kind] for kind in ("counts", "bigwig", "coverage")]
        store = cache.WindowSignalCache.open(
            windows_over(file_sources(paths)), str(tmp_path / "stores")
        )
        draws = [
            (index, jitter, mirrored)
            for index in range(len(WINDOWS))
            for jitter in (0, 17, 40)
            for mirrored in (False, True)
        ]
        first = [
            store.window(index, jitter, 200, mirrored)
            for index, jitter, mirrored in draws
        ]
        reopened = cache.WindowSignalCache(store.reader, store.root, store.key)
        shutil.rmtree(tmp_path / "signal")

        # Act
        again = [
            reopened.window(index, jitter, 200, mirrored)
            for index, jitter, mirrored in draws
        ]

        # Assert
        assert any(read.any() for read in first)
        for left, right in zip(first, again):
            assert torch.equal(left, right)

    def test_window_should_serve_a_full_store_without_scanning_the_alignments(
        self, pairs, tmp_path
    ):
        """Test that a store holding every window never reads the alignments again.

        Given:
            A store over a copy of an alignment with every window filled,
            and a new reader of the same windows opened on it, never read;
            then the copy and its index deleted, so any read of them, the
            reach's scan among them, would fail.
        When:
            Every window is read through the new reader.
        Then:
            Each read should equal the first reader's.
        """

        # Arrange
        copy = str(tmp_path / "copy.bam")
        shutil.copyfile(pairs.bams[0], copy)
        shutil.copyfile(pairs.bams[0] + ".bai", copy + ".bai")
        channels = [managed.Alignments(copy)]
        first = store_over(channels, pairs.fasta, tmp_path / "stores")
        expected = [first.window(index, 0, WIDTH) for index in range(len(WINDOWS))]
        second = store_over(channels, pairs.fasta, tmp_path / "stores")
        os.remove(copy)
        os.remove(copy + ".bai")

        # Act
        actual = [second.window(index, 0, WIDTH) for index in range(len(WINDOWS))]

        # Assert
        for left, right in zip(expected, actual):
            assert torch.equal(left, right)

    def test_window_should_read_a_window_again_when_its_record_is_cut_short(
        self, pairs, tmp_path
    ):
        """Test that a record past the end of the sites file is counted again.

        Given:
            A store with one window filled, whose sites file is then cut
            to half its length, as a crash of the host can leave it.
        When:
            The window is read again.
        Then:
            It should answer what the reader answers, and the window should
            point at a whole record appended past the cut.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        expected = store.window(1, 0, 240)
        sites = os.path.join(store.root, "sites.bin")
        cut = os.path.getsize(sites) // 2
        with open(sites, "r+b") as handle:
            handle.truncate(cut)
        reopened = cache.WindowSignalCache(store.reader, store.root, store.key)

        # Act
        actual = reopened.window(1, 0, 240)

        # Assert
        assert torch.equal(actual, expected)
        index = numpy.load(os.path.join(store.root, "index.npy"))
        assert index[1] - 1 == cut

    def test_window_should_read_the_first_window_again_over_a_zeroed_hole(
        self, pairs, tmp_path
    ):
        """Test that a hole of zeros a crash leaves is not taken for row 0's record.

        Given:
            A store whose index points the first window at a run of zero
            bytes past its last record, as a crash of the host can leave it.
        When:
            The first window is read.
        Then:
            It should answer what the reader answers.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        sites = os.path.join(store.root, "sites.bin")
        with open(sites, "ab") as handle:
            handle.write(bytes(4096))
        index = numpy.load(os.path.join(store.root, "index.npy"), mmap_mode="r+")
        index[0] = 1
        index.flush()
        del index
        expected = reader_over(channels, pairs.fasta).window(0, 0, WIDTH)

        # Act
        actual = store.window(0, 0, WIDTH)

        # Assert
        assert torch.equal(actual, expected)

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root opens a read-only file for writing",
    )
    def test_window_should_answer_from_a_store_it_cannot_write(self, pairs, tmp_path):
        """Test a store whose files are read-only.

        Given:
            A store with one window filled, its files then made read-only.
        When:
            The filled window and one it lacks are read.
        Then:
            Both should answer what the reader answers, and the store should
            be unchanged.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        store.window(0, 0, 240)
        for name in ("index.npy", "sites.bin"):
            os.chmod(os.path.join(store.root, name), stat.S_IRUSR)
        size = os.path.getsize(os.path.join(store.root, "sites.bin"))
        reopened = cache.WindowSignalCache(store.reader, store.root, store.key)
        reader = reader_over(channels, pairs.fasta)

        # Act
        actual = [reopened.window(0, 0, 240), reopened.window(5, 0, 240)]

        # Assert
        assert torch.equal(actual[0], reader.window(0, 0, 240))
        assert torch.equal(actual[1], reader.window(5, 0, 240))
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == size

    @pytest.mark.parametrize(
        "fault",
        [errno.EROFS, errno.EACCES],
        ids=["read-only-filesystem", "no-permission"],
    )
    def test_window_should_read_a_store_it_cannot_open_for_writing(
        self, pairs, tmp_path, mocker, fault
    ):
        """Test a store whose files refuse to open for writing.

        Given:
            A store with one window kept, and opening a file for writing
            then failing as on a read-only filesystem or without permission.
        When:
            A new reader of the store reads the kept window and one it lacks.
        Then:
            Both should answer what the alignments answer, and nothing
            should be appended.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store_over(channels, pairs.fasta, tmp_path).window(0, 0, WIDTH)
        store = store_over(channels, pairs.fasta, tmp_path)
        size = os.path.getsize(os.path.join(store.root, "sites.bin"))
        real_load = numpy.load

        def refusing_load(path, mmap_mode=None, **kwargs):
            if mmap_mode == "r+":
                raise OSError(fault, os.strerror(fault), path)
            return real_load(path, mmap_mode=mmap_mode, **kwargs)

        mocker.patch.object(dynamic.numpy, "load", side_effect=refusing_load)
        reader = reader_over(channels, pairs.fasta)

        # Act
        actual = [store.window(0, 0, WIDTH), store.window(5, 0, WIDTH)]

        # Assert
        assert torch.equal(actual[0], reader.window(0, 0, WIDTH))
        assert torch.equal(actual[1], reader.window(5, 0, WIDTH))
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == size

    def test_window_should_keep_nothing_on_a_filesystem_with_no_lock(
        self, pairs, tmp_path, mocker
    ):
        """Test a store on a filesystem that refuses ``flock``.

        Given:
            A fresh store, and ``flock`` failing with ``ENOLCK``.
        When:
            A window is read.
        Then:
            It should answer what the alignments answer, and nothing should
            be kept.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        mocker.patch.object(
            cache.fcntl, "flock", side_effect=OSError(errno.ENOLCK, "no locks")
        )

        # Act
        actual = store.window(2, 0, WIDTH)

        # Assert
        assert torch.equal(
            actual, reader_over(channels, pairs.fasta).window(2, 0, WIDTH)
        )
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == 0

    def test_window_should_release_its_file_when_dropped(self, pairs, tmp_path):
        """Test that a store's open file does not outlive its reader.

        Given:
            A store, read once so its file is open.
        When:
            Twenty readers of it, and a subset of each, read a window and
            are dropped and collected.
        Then:
            The process should hold as many open descriptors as before.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store_over(channels, pairs.fasta, tmp_path).window(0, 0, WIDTH)
        gc.collect()
        before = len(os.listdir("/dev/fd"))

        # Act
        for _ in range(20):
            store = store_over(channels, pairs.fasta, tmp_path)
            store.window(0, 0, WIDTH)
            store.subset([1, 0]).window(0, 0, WIDTH)
            del store
        gc.collect()

        # Assert
        assert len(os.listdir("/dev/fd")) == before

    def test_window_should_refuse_a_store_another_reader_made(self, pairs, tmp_path):
        """Test that a reader built by hand over another reader's store is refused.

        Given:
            A store of six windows, and a reader over two of them built by
            hand over the same directory.
        When:
            The hand-built reader reads a window.
        Then:
            It should raise `ValueError` naming the store, keeping nothing.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        other = reader_over(channels, pairs.fasta, WINDOWS[:2])
        stray = cache.WindowSignalCache(other, store.root, other.key())

        # Act & assert
        with pytest.raises(ValueError, match="remove the directory"):
            stray.window(0, 0, WIDTH)
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == 0

    def test_window_should_refuse_a_store_of_other_windows_of_the_same_counts(
        self, pairs, tmp_path
    ):
        """Test that a reader over other windows, as many, is refused another's store.

        Given:
            A store of six windows, and a reader over six other windows on
            the same channels built by hand over the same directory.
        When:
            The hand-built reader reads a window.
        Then:
            It should raise `ValueError` naming the store, keeping nothing.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        shifted = [(chrom, start + 10, end + 10) for chrom, start, end in WINDOWS]
        other = reader_over(channels, pairs.fasta, shifted)
        stray = cache.WindowSignalCache(other, store.root, other.key())

        # Act & assert
        with pytest.raises(ValueError, match="remove the directory"):
            stray.window(0, 0, WIDTH)
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == 0

    @pytest.mark.workers
    def test_window_should_fill_each_window_once_across_processes(self, pairs, tmp_path):
        """Test one store filled by several processes at once.

        Given:
            A fresh store, pickled into four spawned processes.
        When:
            Each process reads every window.
        Then:
            Every window should be filled, and the sites file should be the
            size of one a single process filled, one record per window.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams, Aggregate(unstranded=False))]
        store = store_over(channels, pairs.fasta, tmp_path / "shared")
        serial = store_over(channels, pairs.fasta, tmp_path / "serial")
        fill_every_window(serial)
        context = multiprocessing.get_context("spawn")

        # Act
        with context.Pool(4) as pool:
            counts = pool.map_async(fill_every_window, [store] * 4).get(WORKER_TIMEOUT)

        # Assert
        assert counts == [len(WINDOWS)] * 4
        index = numpy.load(os.path.join(store.root, "index.npy"))
        assert (index > 0).all()
        assert os.path.getsize(os.path.join(store.root, "sites.bin")) == os.path.getsize(
            os.path.join(serial.root, "sites.bin")
        )

    def test_fill_should_keep_every_window_the_store_lacks_once(self, pairs, tmp_path):
        """Test filling a store before any draw.

        Given:
            A store over six windows, two of them already read.
        When:
            It is filled, and filled again.
        Then:
            The first fill should read the four it lacked and the second
            none, every window should be held, and each window's draws
            and totals should be what its reader answers.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams, Aggregate(unstranded=False))]
        store = store_over(channels, pairs.fasta, tmp_path)
        store.window(1, 0, WIDTH)
        store.window(4, 0, WIDTH)
        reader = reader_over(channels, pairs.fasta)
        perm = numpy.array([1, 0])

        # Act
        first = store.fill()
        second = store.fill()

        # Assert
        assert (first, second) == (len(WINDOWS) - 2, 0)
        assert store.n_filled() == len(WINDOWS)
        for index in range(len(WINDOWS)):
            for jitter, mirrored in ((0, False), (7, True)):
                assert torch.equal(
                    store.window(index, jitter, WIDTH - 10, mirrored, perm),
                    reader.window(index, jitter, WIDTH - 10, mirrored, perm),
                )
        rows = list(range(len(WINDOWS)))
        assert store.totals(rows).tobytes() == reader.totals(rows).tobytes()

    def test_fill_should_keep_the_records_draws_keep(self, pairs, tmp_path):
        """Test that a filled store holds what a store filled by draws holds.

        Given:
            Two stores over the same windows, under two directories.
        When:
            One is filled and every window of the other is drawn once.
        Then:
            Each window's record should be the same bytes in both.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams, Aggregate(unstranded=False))]
        filled = store_over(channels, pairs.fasta, tmp_path / "filled")
        drawn = store_over(channels, pairs.fasta, tmp_path / "drawn")

        # Act
        filled.fill(memory_budget=1)
        fill_every_window(drawn)

        # Assert
        for left, right in zip(
            filled.read(range(len(WINDOWS))), drawn.read(range(len(WINDOWS)))
        ):
            (left_sites, left_totals), (right_sites, right_totals) = left, right
            assert left_totals.tobytes() == right_totals.tobytes()
            for a, b in zip(left_sites, right_sites):
                assert a.dtype == b.dtype
                assert a.tobytes() == b.tobytes()

    def test_window_should_serve_a_record_another_reader_appended_after_it_mapped(
        self, pairs, tmp_path, mocker
    ):
        """Test that a reader maps its store again for a record appended past its map.

        Given:
            Two readers over one store, the first having mapped the store
            by reading a window, the second then reading another.
        When:
            The first reads the window the second kept.
        Then:
            It should serve it from the store, reading no source, as the
            second answered it.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        first = store_over(channels, pairs.fasta, tmp_path)
        first.window(0, 0, WIDTH)
        second = cache.WindowSignalCache(first.reader, first.root, first.key)
        expected = second.window(3, 0, WIDTH)
        read = mocker.spy(first.reader, "read")

        # Act
        actual = first.window(3, 0, WIDTH)

        # Assert
        assert read.call_count == 0
        assert torch.equal(actual, expected)

    def test_fill_should_read_nothing_from_a_store_it_cannot_write(
        self, pairs, tmp_path
    ):
        """Test filling a store whose files cannot be opened for writing.

        Given:
            A store whose index and sites files are read-only.
        When:
            It is filled.
        Then:
            It should read and keep nothing.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        store = store_over(channels, pairs.fasta, tmp_path)
        for name in ("index.npy", "sites.bin"):
            os.chmod(os.path.join(store.root, name), stat.S_IRUSR)
        reopened = cache.WindowSignalCache(store.reader, store.root, store.key)

        # Act
        read = reopened.fill()

        # Assert
        assert read == 0
        assert reopened.n_filled() == 0
