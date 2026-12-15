"""Tests for the sparse window cache: grouping, draws and persistence.

Three things in order. The grouping, which turns a track set and a
window set into the layout; the cache over that layout, which answers
a draw; and the persisted entry, which commits one and reads it back
or misses. The array writer and the counts read off the arrays come
just ahead of the cache, whose `adopt` tests arrange with them.

The contract running through all three is that the grouped form
describes the same signal a coordinate read describes. So the central
assertion is a cross-check rather than a golden array: densify what
the grouping returns and compare it against `quadrat.sources.TrackStore`,
window by window. One path scatters each source's sites by coordinate,
the other spills and merges them by window, and agreement is a
statement about both.

The store is the oracle, rather than a second writer of the same
layout, because two writers can share a mistake and agree on it; a
reader that never sees the layout cannot.

Two things are easy to get wrong here. A window's bounds are
half-open, and no row in the corpus above sits on an edge of any
window the rest of the suite asks for, so `EDGE_ROWS` and the two
tests over it are what keep either bound from moving a base unnoticed.
And a draw takes a jitter, a length and a mirror; each is covered
alone, and the combinations are covered by the mirroring property
among the `window` tests of `TestWindowSignalCache`, because the
mirror absorbing the jitter a second time is a mistake no
single-input example can see.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import builtins
import collections
import errno
import gc
import hashlib
import inspect
import json
import multiprocessing
import os
import pathlib
import pickle
import re
import shutil
import sys
import tempfile
import threading
import time
import tracemalloc
import weakref

import figwig
import numpy
import polars
import pytest
import torch
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import quadrat
from quadrat import cache, sources, stores
from quadrat.pileup import plan
from quadrat.rules import Exclusion, Jitter
from tests import (
    FILE_BACKED,
    SPANS,
    TWO_CONTIGS,
    UNREADABLE_IDS,
    UNREADABLE_RECORDS,
    bigwig_bases,
    bigwig_rows,
    builders,
    coverage,
    pile_up_spans,
    quadrat_tables,
    run_child,
    window_frame,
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
# `window_group_sums`' free to move a base unnoticed.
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


# The sha256 of every array file and of the record in the entry
# `mixed_tracks` and `mixed_windows` build: the bytes a build in any
# number of runs and blocks has to write.
PINNED_ENTRY_DIGESTS = {
    "signal/chan.npy": "a31ed4bbe3576ba9f32e697abbe13c20524a4753a3df965c547610f3d51d9b3a",
    "signal/offsets.npy": "6a18d36f9c58378d1d3390b78954a2722689aa96954ca2fa80f53242b4235348",
    "signal/pos.npy": "fd236b2709373cc3df25d40f78efb9e8eb21b64be9686454879dda6cd429b7f0",
    "signal/val.npy": "8c499f64bceff974b0e7430ded69543ebbed2c56e5abaacda8a451689690f946",
    "control/chan.npy": "605d2d3136742d7e53589674d7c40fe2e8b6f2116a797cf0c96040ca8719bb94",
    "control/offsets.npy": "ac7ce7fc1c65a44561612a201338be13cda9009a202a814279c4eab7554e01ba",
    "control/pos.npy": "8481bac9db4ee30cd37c675aaf56928682547fb62d6a1fdef577aaf05ca6e54c",
    "control/val.npy": "94e24d00c8215dd7f32cdd84f407811a5203ce2834a121db0a0a9492168add9c",
    "manifest": "5ab90d28108a30c7e7cd1d160edcdfb7cd84fc811d3957ba4cbf686639c5b095",
}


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


def unfiled_inputs(**overrides):
    """Return a key's input set that touches no file, with ``overrides`` applied.

    No tracks and no locus files, and a reference at an absolute path
    where nothing exists, which hashes as absent: so the key depends on
    the arguments alone and not on where the suite runs, and a property
    can take hundreds of keys without writing anything.
    """

    return dict(
        {
            "signals": [],
            "sequences": "/quadrat-golden-key/absent.fa",
            "peaks": [],
            "negatives": [],
        },
        **overrides,
    )


# Contig names a subset of which a key can be taken over.
contig_subsets = st.lists(
    st.sampled_from(["chr1", "chr2", "chr3", "chrX", "chrM"]), unique=True
).map(sorted)


# Channel group sizes, as a grouping argument takes them.
group_sizes = st.lists(st.integers(min_value=1, max_value=64), min_size=1, max_size=4)


# Count thresholds a key hashes: any finite float.
thresholds = st.floats(allow_nan=False, allow_infinity=False)


def inputs(root, *, peaks=(("chr1", 8, 16),), track_rows=None):
    """Return a key's full input set of a track, a reference and two locus files.

    The reference is written with its index, because the key hashes
    the index rather than the sequence, so the index the key reads is
    the one written here rather than one the key writes.
    """

    pytest.importorskip("polars")
    pytest.importorskip("pysam")
    root = str(root)
    return {
        "signals": [
            builders.write_track(
                os.path.join(root, "s0.track.parquet"),
                CHANNEL_0 if track_rows is None else track_rows,
            )
        ],
        "sequences": builders.write_fasta(
            os.path.join(root, "genome.fa"), {"chr1": 600, "chr2": 500}, index=True
        ),
        "peaks": builders.write_bed(os.path.join(root, "peaks.bed"), peaks),
        "negatives": builders.write_bed(
            os.path.join(root, "negatives.bed"), [("chr1", 100, 108)]
        ),
    }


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
    """Return the peak and negative windows the pinned entry is built over.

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


@pytest.fixture(scope="module")
def dense_enough_bigwigs(tmp_path_factory):
    """32 sparse bigWig channels holding a site every ninth base, and windows tiling their contigs."""

    sizes = {"chr1": 100_000, "chr2": 100_000}
    rows = [
        [
            (chrom, start, start + 1, 1.0 + channel)
            for chrom, size in sizes.items()
            for start in range(channel % 7, size, 9)
        ]
        for channel in range(32)
    ]
    bigwigs = builders.write_bigwigs(
        tmp_path_factory.mktemp("cache-sparse"), sizes, rows
    )
    windows = window_frame(
        [
            (chrom, start, start + 1000)
            for chrom, size in sizes.items()
            for start in range(0, size, 1000)
        ]
    )
    return bigwigs, windows


class SerialSource(sources.SignalSource):
    """A one-channel source that is read one at a time and holds nothing."""

    @property
    def n_channels(self):
        return 1


class KeyedSource(SerialSource):
    """A one-channel source stating the key it was given."""

    def __init__(self, name):
        self.name = name

    def key(self):
        return self.name


class ConcurrentSource(SerialSource):
    """A one-channel source that may be read beside others."""

    concurrent = True


#: The line `window_cache` prints for a grouping when ``verbose``.
REPORT_LINE = re.compile(
    r"Grouped the (?P<kind>\w+) channels to a budget of "
    r"(?P<budget>[\d.,]+ (?:GiB|MiB|bytes?)): "
    r"(?:channels read (?P<channels_at_once>\d+) at a time in "
    r"(?P<channel_groups>[\d,]+) groups?, )?(?P<runs>[\d,]+) runs? flushed at "
    r"(?P<run_sites>[\d,]+) sites? \((?P<spilled>[\d.]+) MiB spilled\), merged "
    r"in (?P<blocks>[\d,]+) blocks? sized to (?P<block_sites>[\d,]+) sites?"
)


def reported(printed):
    """Read each grouping's report out of what ``verbose`` printed, by kind, its counts as numbers and its budget as printed."""

    reports = {}
    for match in REPORT_LINE.finditer(printed):
        fields = match.groupdict()
        kind = fields.pop("kind")
        budget = fields.pop("budget")
        spilled = float(fields.pop("spilled"))
        reports[kind] = {
            name: None if value is None else int(value.replace(",", ""))
            for name, value in fields.items()
        }
        reports[kind].update(budget=budget, spilled=spilled)
    return reports


def residency_built(tmp_path, tracks, path, **given):
    """Return ``(signal, control)`` as `window_cache` answers them on ``path``.

    ``path`` is ``"build"`` for a keyed build into an empty cache
    directory, ``"hit"`` for the entry asked for again, and
    ``"unkeyed"`` for a build that persists nothing, made in
    ``tmp_path / "scratch"``. The tracks are both signals and controls.
    """

    peaks = bounded_windows([("chr1", 8, 16), ("chr1", 20, 28)])
    common = dict(
        windows_factory=lambda: (peaks, bounded_windows([]), None),
        signals=tracks,
        controls=tracks,
        cache_dir=str(tmp_path / "entries"),
        scratch_dir=str(tmp_path / "scratch"),
    )
    (tmp_path / "scratch").mkdir(parents=True, exist_ok=True)
    key = None if path == "unkeyed" else "rkey"
    if path == "hit":
        cache.window_cache(key, **common, residency="mapped")
    return cache.window_cache(key, **common, **given)[2:4]


def entry_digests(entry):
    """Return the sha256 of every array file under an entry's ``signal`` and ``control``, and of its record."""

    digests = {
        "{}/{}".format(kind, path.name): hashlib.sha256(path.read_bytes()).hexdigest()
        for kind in ("signal", "control")
        if (entry / kind).is_dir()
        for path in sorted((entry / kind).iterdir())
    }
    record = pathlib.Path(quadrat.manifest_path(str(entry)))
    digests["manifest"] = hashlib.sha256(record.read_bytes()).hexdigest()
    return digests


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


@pytest.mark.parametrize(
    "chosen,platform_methods,expected",
    [
        ("fork", ["fork", "spawn"], "memory"),
        ("spawn", ["fork", "spawn"], "mapped"),
        ("forkserver", ["fork", "spawn"], "mapped"),
        (None, ["fork", "spawn"], "memory"),
        (None, ["spawn", "fork"], "mapped"),
    ],
)
def test_resolve_residency_should_resolve_none_by_the_start_method(
    mocker, chosen, platform_methods, expected
):
    """Test what ``None`` resolves to.

    Given:
        A start method chosen, or none chosen on a platform whose
        default is ``fork`` or ``spawn``.
    When:
        ``None`` is resolved.
    Then:
        It should answer ``"memory"`` under ``fork``, chosen or the
        platform's default, and ``"mapped"`` under any other.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value=chosen)
    mocker.patch.object(
        multiprocessing, "get_all_start_methods", return_value=platform_methods
    )

    # Act
    resolved = cache.resolve_residency(None)

    # Assert
    assert resolved == expected


@pytest.mark.parametrize("residency", cache.RESIDENCIES)
def test_resolve_residency_should_answer_a_residency_as_given(residency):
    """Test that a named residency is kept.

    Given:
        A member of `RESIDENCIES`.
    When:
        It is resolved.
    Then:
        It should answer it unchanged.
    """

    # Act
    resolved = cache.resolve_residency(residency)

    # Assert
    assert resolved == residency


def test_resolve_residency_should_raise_value_error_for_an_unknown_residency():
    """Test the refusal of a residency that is no residency.

    Given:
        A residency outside the legal domain.
    When:
        It is resolved.
    Then:
        It should raise `ValueError` naming the legal values.
    """

    # Act & assert
    with pytest.raises(ValueError, match="residency must be one of 'memory', 'mapped'"):
        cache.resolve_residency("disk")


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
        make the choice `quadrat.cache` derives a residency from.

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


def test_window_group_sums_should_total_each_group_over_its_channels(tracks):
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
    totals = cache.window_group_sums(windows, tracks, [2])

    # Assert
    assert totals.tolist() == [[9.0], [2.0]]


def test_window_group_sums_should_keep_the_groups_apart(tracks):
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
    totals = cache.window_group_sums(windows, tracks, [1, 1])

    # Assert
    assert totals.tolist() == [[4.0, 5.0]]


def test_window_group_sums_should_total_a_window_closed_at_its_start_and_open_at_its_end(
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
    totals = cache.window_group_sums(windows, edge_tracks, [1])

    # Assert
    assert totals.tolist() == [[14.0]]


def test_window_group_sums_should_answer_an_empty_total_for_no_windows(tracks):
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
    totals = cache.window_group_sums(window_frame([]), tracks, [2])

    # Assert
    assert tuple(totals.shape) == (0, 1)
    assert totals.dtype is torch.float32


def test_window_group_sums_should_pool_a_group_that_starts_past_channel_zero(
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
    totals = cache.window_group_sums(windows, three_channel.tracks, [1, 2])

    # Assert
    assert totals.tolist() == [[4.0, 14.0]]


@pytest.mark.parametrize("shape", ["directory", "single_file", "eager", "lazy"])
def test_window_group_sums_should_agree_with_the_grouped_runs_it_totals(tmp_path, shape):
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
    totals = cache.window_group_sums(windows, tracks, [2])

    # Assert
    for index in range(len(windows)):
        run = val[int(offsets[index]) : int(offsets[index + 1])]
        assert totals[index][0].item() == pytest.approx(float(run.sum()))


def test_window_group_sums_should_total_a_window_the_same_however_it_was_batched(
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
    one = cache.window_group_sums(alone, tracks, [2])
    many = cache.window_group_sums(batched, tracks, [2])

    # Assert
    assert one[0].tolist() == many[1].tolist()


def test_window_group_sums_should_total_a_position_recorded_twice(duplicate_tracks):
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
    totals = cache.window_group_sums(windows, duplicate_tracks, [1])

    # Assert
    assert totals.tolist() == [[8.0]]


def test_window_group_sums_should_refuse_a_grouping_that_misses_a_channel(tracks):
    """Test the refusal of a grouping that does not cover the channels.

    Given:
        Two channels and a grouping summing to one.
    When:
        The group sums are taken.
    Then:
        It should raise `ValueError` naming both counts, because every
        channel belongs to exactly one group and a short grouping would
        silently drop the rest.
    """

    # Act & assert
    with pytest.raises(
        ValueError, match="channel_group_sizes sums to 1 and there are 2 tracks"
    ):
        cache.window_group_sums(window_frame([("chr1", 8, 16)]), tracks, [1])


def test_window_group_sums_should_refuse_a_wrong_grouping_with_no_windows(tracks):
    """Test that an empty window set does not excuse a wrong grouping.

    Given:
        A grouping that does not cover the channels, and no windows.
    When:
        The group sums are taken.
    Then:
        It should still raise, because an inconsistent grouping is the
        caller's mistake whether or not there is a window to apply it
        to.

    A check placed below the empty-window return would accept on an
    empty locus set the same argument it refuses on a non-empty one.
    """

    # Act & assert
    with pytest.raises(ValueError, match="channel_group_sizes sums to 1"):
        cache.window_group_sums(window_frame([]), tracks, [1])


def test_window_group_sums_should_raise_type_error_when_given_a_single_track(tracks):
    """Test the group totals' answer for one track where a collection is taken.

    Given:
        A single track path rather than a list of them.
    When:
        Its windows are totalled.
    Then:
        It should raise `TypeError` naming the function and saying to
        pass a one-element list, rather than read each character of
        the path as a track.
    """

    # Act & assert
    with pytest.raises(
        TypeError,
        match="window_group_sums reads one track per channel.*one-element list",
    ):
        cache.window_group_sums(window_frame([("chr1", 8, 16)]), tracks[0], [1])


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


def test_window_group_sums_should_total_a_coverage_channel_as_its_per_base_depth(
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
    totals = cache.window_group_sums(windows, [track], [1]).numpy()[:, 0]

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
def test_window_group_sums_should_total_any_bigwig_as_its_values_sum(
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
    totals = cache.window_group_sums(windows, [bigwig], [1]).numpy()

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


def test_window_group_sums_should_total_a_bigwig_read_in_several_blocks(wide_windows):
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
    from_bigwig = cache.window_group_sums(windows, [bigwig], [1])
    from_track = cache.window_group_sums(windows, [track], [1])

    # Assert
    assert torch.equal(from_bigwig, from_track) and float(from_bigwig.sum()) > 0


@pytest.mark.parametrize(
    ("order", "sizes"),
    [((0, 1, 2), [2, 1]), ((1, 0, 2), [1, 2]), ((0, 2, 1), [2, 1])],
    ids=["bigwig-second-in-a-pair", "bigwig-alone-first", "bigwig-alone-second"],
)
def test_window_group_sums_should_pool_a_bigwig_with_the_tracks_in_its_group(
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
    alone = [cache.window_group_sums(windows, [c], [1])[:, 0] for c in channels]

    # Act
    totals = cache.window_group_sums(windows, channels, sizes)

    # Assert
    first = sizes[0]
    assert torch.equal(totals[:, 0], sum(alone[:first]))
    assert torch.equal(totals[:, 1], sum(alone[first:]))


def test_window_group_sums_should_sum_a_bigwig_window_in_float64(tmp_path):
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
    totals = cache.window_group_sums(window_frame([("chr1", 0, 24)]), [bigwig], [1])

    # Assert
    assert totals.tolist() == [[16777218.0]]


@pytest.mark.parametrize("cores", [1, 16], ids=["serial", "pooled"])
def test_window_group_sums_should_add_bigwig_channels_in_channel_order(
    tmp_path, machine, mocker, cores
):
    """Test that bigWig channels read on a pool are added in channel order.

    Given:
        Three bigWig channels pooled in one group, holding 1e16, -1e16
        and 1 at one base, whose ``float64`` sum is 1 in channel order
        and 0 in any order that adds 1 before the two cancel, on a
        machine of one CPU, where the channels are read one after
        another, or of sixteen, where they are read on a pool, the
        first channel's read made to finish last.
    When:
        A window over that base is totalled.
    Then:
        The total should be 1 either way, and the reads should have
        overlapped on sixteen CPUs alone.
    """

    # Arrange
    machine(cores, 64 * 1024**3)
    bigwigs = builders.write_bigwigs(
        tmp_path, TWO_CONTIGS, [[("chr1", 7, value)] for value in (1e16, -1e16, 1.0)]
    )
    windows = window_frame([("chr1", 0, 20)])
    reading, most = [0], [0]
    lock = threading.Lock()
    real = figwig.BigWigReader.read

    def read(reader, *args, **kwargs):
        with lock:
            reading[0] += 1
            most[0] = max(most[0], reading[0])
        try:
            # The first channel's read finishes last, so a fold in the
            # order reads finish adds it last.
            if reader.path.endswith("t0.bw"):
                time.sleep(0.2)
            return real(reader, *args, **kwargs)
        finally:
            with lock:
                reading[0] -= 1

    mocker.patch.object(figwig.BigWigReader, "read", read)

    # Act
    totals = cache.window_group_sums(windows, bigwigs, [3])

    # Assert
    assert totals.tolist() == [[1.0]]
    assert (most[0] > 1) == (cores > 1)


@pytest.mark.parametrize("cores", [1, 16], ids=["serial", "pooled"])
def test_window_group_sums_should_raise_naming_the_bigwig_that_cannot_be_read(
    tmp_path, machine, cores
):
    """Test a bigWig channel whose data block cannot be read, among others.

    Given:
        Three bigWig channels, the second with its data block zeroed,
        read one after another or on a pool.
    When:
        A window over the block is totalled.
    Then:
        It should raise `ValueError` naming the second file.
    """

    # Arrange
    machine(cores, 64 * 1024**3)
    bigwigs = builders.write_bigwigs_with_an_unreadable_block(tmp_path, TWO_CONTIGS, 3)
    windows = window_frame([("chr1", 0, 20)])

    # Act & assert
    with pytest.raises(ValueError, match=r"t1\.bw"):
        cache.window_group_sums(windows, bigwigs, [1, 1, 1])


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


def test_window_group_sums_should_total_zero_for_a_bigwig_window_that_reads_nothing(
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
    from_bigwig = cache.window_group_sums(windows, [bigwig], [1])
    from_track = cache.window_group_sums(windows, [track], [1])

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


def test_window_group_sums_should_total_zero_for_a_bigwig_holding_no_data(tmp_path):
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
    totals = cache.window_group_sums(windows, [path], [1])

    # Assert
    assert float(totals.abs().sum()) == 0.0


def test_window_group_sums_should_total_a_bigwig_as_the_track_of_its_values(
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
    from_bigwig = cache.window_group_sums(windows, [bigwig], [1]).numpy()
    from_track = cache.window_group_sums(windows, [track], [1]).numpy()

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


def test_window_group_sums_should_end_coverage_at_a_span_closing_on_its_contigs_last_base(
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
    totals = cache.window_group_sums(windows, [track], [1]).numpy()[:, 0]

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


def test_window_group_sums_should_total_counts_and_coverage_channels_side_by_side(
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
    totals = cache.window_group_sums(windows, [corpus.tracks[0], deltas], [1, 1])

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
def test_window_group_sums_should_total_coverage_to_the_spans_for_any_window_set(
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
    totals = cache.window_group_sums(windows, [path], [1]).numpy()[:, 0]

    # Assert
    for index, (_, start, end) in enumerate(windows.iter_rows()):
        assert totals[index] == coverage(spans, start, end).sum()


def test_window_group_sums_should_refuse_a_track_it_cannot_verify_complete(tmp_path):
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
        cache.window_group_sums(window_frame([("chr1", 8, 16)]), [root], [1])


@pytest.mark.parametrize("fields, message", UNREADABLE_RECORDS, ids=UNREADABLE_IDS)
def test_window_group_sums_should_refuse_a_track_whose_signal_it_cannot_read(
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
        cache.window_group_sums(window_frame([("chr1", 8, 16)]), [root], [1])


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


def test_window_group_sums_should_add_bigwig_channels_in_channel_order_across_groups(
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
    totals = cache.window_group_sums(window_frame([("chr1", 0, 20)]), bigwigs, [33])

    # Assert
    assert totals.tolist() == [[1.0]]


def test_window_group_sums_should_add_bigwig_channels_before_the_other_channels(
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
    totals = cache.window_group_sums(
        window_frame([("chr1", 0, 20)]), [counts, *bigwigs], [3]
    )

    # Assert
    assert totals.tolist() == [[1.0]]


def test_source_totals_should_answer_each_channels_total_beside_the_others(tracks):
    """Test the per-channel totals a pooled total is made of.

    Given:
        Two tracks as sources, and two windows.
    When:
        Their totals are read.
    Then:
        It should answer one ``float64`` column per channel, in channel
        order, which pooled into one group are what
        `window_group_sums` answers.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    read = [sources.as_source(track) for track in tracks]

    # Act
    totals = cache.source_totals(windows, read)

    # Assert
    assert totals.dtype == numpy.float64
    assert totals.shape == (2, 2)
    assert totals.sum(axis=1).tolist() == [9.0, 2.0]
    assert (
        cache.pooled_totals(totals, read, [2]).tolist()
        == cache.window_group_sums(windows, tracks, [2]).tolist()
    )


def test_source_totals_should_lay_a_wide_source_over_its_own_channels(tracks):
    """Test the totals of a source of several channels beside another.

    Given:
        A stack of two tracks followed by the first track again.
    When:
        Their totals are read.
    Then:
        The stack should fill the first two columns and the single
        track the third, each as the track alone totals.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    alone = [sources.as_source(track) for track in tracks]
    wide = [sources.SourceStack(alone), alone[0]]

    # Act
    totals = cache.source_totals(windows, wide)

    # Assert
    expected = cache.source_totals(windows, alone)
    assert totals.tobytes() == expected[:, [0, 1, 0]].tobytes()


def test_source_totals_should_refuse_a_budget_below_one(tracks):
    """Test that the totals refuse a budget they cannot size reads to.

    Given:
        Sources, windows and a memory budget of zero.
    When:
        Their totals are read.
    Then:
        It should raise `ValueError`.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    read = [sources.as_source(track) for track in tracks]

    # Act & assert
    with pytest.raises(ValueError, match="memory_budget .* must be at least 1, got 0"):
        cache.source_totals(windows, read, memory_budget=0)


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


def test_window_cache_key_should_key_a_source_as_the_path_it_reads(tracks, tmp_path):
    """Test that a source and the shorthand for it key alike.

    Given:
        Tracks given as paths, and as the sources of those paths.
    When:
        Each is keyed with the same other arguments.
    Then:
        The keys should be equal, so an entry built from one is found
        by the other.
    """

    # Arrange
    reference = builders.write_fasta(str(tmp_path / "ref.fa"), {"chr1": 64, "chr2": 64})
    read = [sources.as_source(track) for track in tracks]

    # Act
    by_path = cache.window_cache_key(tracks, reference, None, None)
    by_source = cache.window_cache_key(read, reference, None, None)
    by_stack = cache.window_cache_key([sources.SourceStack(read)], reference, None, None)

    # Assert
    assert by_path == by_source == by_stack


def test_window_cache_key_should_tell_apart_keys_that_join_to_one_text(tmp_path):
    """Test that one source's key cannot run into the next's.

    Given:
        Two lists of two sources whose keys are different and join to
        the same text.
    When:
        A window cache over each is keyed.
    Then:
        The keys should differ, so neither list is served the other's
        entry.
    """

    # Arrange
    reference = builders.write_fasta(str(tmp_path / "ref.fa"), {"chr1": 64, "chr2": 64})
    first = [KeyedSource("run1"), KeyedSource("0-ctl")]
    second = [KeyedSource("run10"), KeyedSource("-ctl")]

    # Act
    keys = [
        cache.window_cache_key(named, reference, None, None) for named in (first, second)
    ]

    # Assert
    assert keys[0] != keys[1]


def test_window_cache_key_should_raise_type_error_for_a_source_with_no_key(
    tracks, tmp_path
):
    """Test that a source stating no key cannot be persisted.

    Given:
        A source that does not define ``key``.
    When:
        A window cache over it is keyed.
    Then:
        It should raise `TypeError` naming ``cache_dir=False``.
    """

    # Arrange
    reference = builders.write_fasta(str(tmp_path / "ref.fa"), {"chr1": 64, "chr2": 64})

    # Act & assert
    with pytest.raises(TypeError, match="cache_dir=False"):
        cache.window_cache_key([SerialSource()], reference, None, None)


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


def test_window_group_sums_should_total_more_bigwigs_than_one_group_of_readers(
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
    from_bigwigs = [
        cache.window_group_sums(windows, bigwigs, sizes) for sizes in ([1] * 33, [33])
    ]
    from_tracks = [
        cache.window_group_sums(windows, tracks, sizes) for sizes in ([1] * 33, [33])
    ]

    # Assert
    for bigwig_totals, track_totals in zip(from_bigwigs, from_tracks):
        assert torch.equal(bigwig_totals, track_totals)
    assert from_bigwigs[1].sum() > 0


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@example(memory_budget=1)
@given(memory_budget=st.integers(1, 4 * 2**30))
def test_window_group_sums_should_total_the_same_within_any_memory_budget(
    many_bigwigs, machine, memory_budget
):
    """Test that a memory budget changes how bigWigs are read and not what they total.

    Given:
        33 bigWig channels on a machine of eight cores, and any memory
        budget from one byte, which reads one channel at a time, up to
        4 GiB.
    When:
        They are totalled within that budget, and within 1 TiB, which
        reads eight at a time.
    Then:
        The two should answer the same totals.
    """

    # Arrange
    machine(8, 64 * 2**30)
    bigwigs, _ = many_bigwigs
    windows = span_windows(TWO_CONTIGS, 60, 37)

    # Act
    within = cache.window_group_sums(windows, bigwigs, [33], memory_budget=memory_budget)
    reference = cache.window_group_sums(windows, bigwigs, [33], memory_budget=2**40)

    # Assert
    assert torch.equal(within, reference)
    assert reference.sum() > 0


@pytest.mark.parametrize("memory_budget, error", [(2.5, TypeError), (0, ValueError)])
def test_window_group_sums_should_refuse_a_memory_budget_that_is_not_one(
    tracks, memory_budget, error
):
    """Test the refusal of a memory budget that is not one.

    Given:
        A memory budget that is not an integer, or is below one.
    When:
        Totals are asked for within it.
    Then:
        It should raise `TypeError` or `ValueError` naming
        ``memory_budget``.
    """

    # Arrange
    windows = bounded_windows([("chr1", 8, 16)])

    # Act & assert
    with pytest.raises(error, match="memory_budget"):
        cache.window_group_sums(
            windows, tracks, [len(tracks)], memory_budget=memory_budget
        )


@pytest.mark.parametrize(
    "memory_budget, variable, error",
    [(0, None, ValueError), ("x", None, TypeError), (None, "junk", ValueError)],
)
def test_window_group_sums_should_refuse_a_memory_budget_over_no_windows(
    tracks, monkeypatch, memory_budget, variable, error
):
    """Test the refusal of a budget where there is no window to total.

    Given:
        No windows, and a memory budget below one or not an integer, or
        none with ``QUADRAT_MEMORY_BUDGET`` set to text.
    When:
        Totals are asked for.
    Then:
        It should raise `ValueError` or `TypeError` as it does over
        windows, rather than answer the empty totals.
    """

    # Arrange
    if variable is not None:
        monkeypatch.setenv("QUADRAT_MEMORY_BUDGET", variable)

    # Act & assert
    with pytest.raises(error):
        cache.window_group_sums(
            bounded_windows([]), tracks, [len(tracks)], memory_budget=memory_budget
        )


def test_array_meta_should_count_windows_from_the_offsets_and_sites_from_the_rows():
    """Test the three counts read off grouped arrays.

    Given:
        Grouped arrays over three windows holding five rows across two
        channels, so no two counts coincide.
    When:
        Their counts are taken.
    Then:
        It should report two channels, three windows -- one fewer than
        the offsets -- and five sites, so a reader can size a draw
        without opening an array.
    """

    # Arrange
    arrays = (
        numpy.asarray([0, 2, 2, 5], dtype=numpy.int64),
        numpy.asarray([0, 1, 0, 1, 2], dtype=numpy.int32),
        numpy.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=numpy.float32),
        numpy.asarray([0, 1, 0, 0, 1], dtype=numpy.int16),
        2,
    )

    # Act
    meta = cache.array_meta(arrays)

    # Assert
    assert meta == {"n_channels": 2, "n_windows": 3, "n_sites": 5}


def test_array_meta_should_count_no_windows_for_an_empty_window_set():
    """Test the counts of an empty grouping.

    Given:
        The arrays an empty window set groups to: one zero offset and
        no rows, over two channels.
    When:
        Their counts are taken.
    Then:
        It should report no windows and no sites and keep the channel
        count, so an entry for a locus set that filtered down to
        nothing records a shape rather than a negative count.
    """

    # Arrange
    arrays = (
        numpy.zeros(1, dtype=numpy.int64),
        numpy.zeros(0, dtype=numpy.int32),
        numpy.zeros(0, dtype=numpy.float32),
        numpy.zeros(0, dtype=numpy.int16),
        2,
    )

    # Act
    meta = cache.array_meta(arrays)

    # Assert
    assert meta == {"n_channels": 2, "n_windows": 0, "n_sites": 0}


def test_write_cache_arrays_should_write_the_four_the_layout_names(tmp_path, tracks):
    """Test the files a grouped result is written as.

    Given:
        A grouped window set and an empty directory.
    When:
        Its arrays are written there.
    Then:
        The four names the layout is read back by should be there as
        ``.npy`` files and nothing else, because a reader and an
        entry's record both assume exactly that set.
    """

    # Arrange
    grouped = cache.group_track(window_frame([("chr1", 8, 16)]), tracks)
    root = str(tmp_path / "arrays")
    os.makedirs(root)

    # Act
    cache.write_cache_arrays(root, *grouped[:4])

    # Assert
    assert sorted(os.listdir(root)) == sorted(
        name + ".npy" for name in ("offsets", "pos", "val", "chan")
    )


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


class TestWindowSignalCache:
    """The grouped cache, read by draw."""

    @pytest.mark.parametrize(
        ("arrays", "message"),
        [
            (([0, 3], [0, 1, 2], [1.0, 2.0], [0, 0, 0], 2), "one length"),
            (([0, 3], [0, 1, 2], [1.0, 2.0, 3.0], [0, 0], 2), "one length"),
            (([1, 3], [0, 1, 2], [1.0, 2.0, 3.0], [0, 0, 0], 2), "offsets must"),
            (([0, 2], [0, 1, 2], [1.0, 2.0, 3.0], [0, 0, 0], 2), "offsets must"),
            (([0, 2, 1, 3], [0, 1, 2], [1.0, 2.0, 3.0], [0, 0, 0], 2), "offsets must"),
            (([0, 3], [0, 1, 2], [1.0, 2.0, 3.0], [-1, 1, 1], 2), "chan must"),
            (([0, 3], [0, 1, 2], [1.0, 2.0, 3.0], [0, 1, 2], 2), "chan must"),
        ],
        ids=[
            "short_val",
            "short_chan",
            "offsets_not_from_zero",
            "offsets_short_of_the_rows",
            "offsets_decreasing",
            "negative_channel",
            "channel_past_the_count",
        ],
    )
    def test_from_arrays_should_refuse_arrays_a_draw_cannot_read(self, arrays, message):
        """Test the refusal of hand-assembled arrays that are inconsistent.

        Given:
            Five grouped values that break one cross-member invariant:
            unequal lengths, offsets that do not run non-decreasing
            from zero to the row count, or a channel outside the count.
        When:
            A cache is made from them.
        Then:
            It should raise `ValueError` naming the invariant, rather
            than answering a draw with signal on the wrong row.
        """

        # Arrange
        offsets, pos, val, chan, n_channels = arrays
        grouped = (
            numpy.asarray(offsets, dtype=numpy.int64),
            numpy.asarray(pos, dtype=numpy.int32),
            numpy.asarray(val, dtype=numpy.float32),
            numpy.asarray(chan, dtype=numpy.int16),
            n_channels,
        )

        # Act & assert
        with pytest.raises(ValueError, match=message):
            cache.WindowSignalCache.from_arrays(grouped, residency="memory")

    def test_from_arrays_should_put_its_scratch_under_the_scratch_variable(
        self, monkeypatch, tmp_path, tracks
    ):
        """Test where a scratch cache goes when only the environment names a place.

        Given:
            ``QUADRAT_SCRATCH_DIR`` naming a directory, and no scratch
            directory passed.
        When:
            A mapped cache is made from grouped arrays.
        Then:
            Its arrays should sit directly beneath that directory, so a
            cluster job can move scratch off a RAM-backed temporary
            directory without changing a call.
        """

        # Arrange
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(tmp_path))
        grouped = cache.group_track(window_frame([("chr1", 8, 16)]), tracks)

        # Act
        made = cache.WindowSignalCache.from_arrays(grouped, residency="mapped")

        # Assert
        assert os.path.dirname(made.mapped_dir) == str(tmp_path)

    def test_from_arrays_should_ignore_a_scratch_variable_set_to_nothing(
        self, monkeypatch, tracks
    ):
        """Test a scratch variable exported with an empty value.

        Given:
            ``QUADRAT_SCRATCH_DIR`` set to the empty string, and no
            scratch directory passed.
        When:
            A mapped cache is made from grouped arrays.
        Then:
            Its arrays should sit in the platform's temporary directory,
            because an empty variable names no directory.
        """

        # Arrange
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", "")
        grouped = cache.group_track(window_frame([("chr1", 8, 16)]), tracks)

        # Act
        made = cache.WindowSignalCache.from_arrays(grouped, residency="mapped")

        # Assert
        assert os.path.dirname(made.mapped_dir) == tempfile.gettempdir()

    @pytest.mark.workers
    def test_from_arrays_should_leave_its_scratch_when_a_forked_child_exits(self):
        """Test that a forked child exiting does not delete the arrays.

        Given:
            A cache that built its own scratch directory, in a process
            that then forks.
        When:
            The forked child drops its inherited copy and exits
            normally, running the handlers it inherited.
        Then:
            The directory should still be there, because the reap is
            scoped to the process that made it rather than to any
            process that inherited the registration.

        Through a real `os.fork` rather than a patched process id,
        because the mechanism under test is `atexit` inheritance: a
        child inherits the registration outright, and a patched pid in
        the parent exercises nothing, since nothing reaps on drop. A
        `multiprocessing` worker would not reach this -- it exits
        through ``os._exit`` and runs no handlers -- but that is a fact
        about one library's workers, not a guarantee about forked
        children.

        The arrays are assembled by hand rather than grouped. Grouping
        starts the engine's thread pools, and a forked child holds
        none of those threads, so its normal exit can wait forever on
        one of them. That is a hazard of forking after the engine has
        run and is not what this test is about.
        """

        # Arrange
        program = (
            "import os, sys, gc, numpy\n"
            "from quadrat import cache\n"
            "arrays = ("
            "numpy.asarray([0, 1], dtype=numpy.int64), "
            "numpy.asarray([2], dtype=numpy.int32), "
            "numpy.asarray([1.0], dtype=numpy.float32), "
            "numpy.asarray([0], dtype=numpy.int16), 1)\n"
            "built = cache.WindowSignalCache.from_arrays("
            "arrays, residency='mapped')\n"
            "root = built.mapped_dir\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    del built\n"
            "    gc.collect()\n"
            "    sys.exit(0)\n"
            "os.waitpid(pid, 0)\n"
            "print(os.path.isdir(root))\n"
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )

        # Assert
        assert result.stdout.strip() == "True"

    def test_build_should_group_over_the_bounds_it_was_given(self, tracks):
        """Test that the bounds reach the grouping a cache is built from.

        Given:
            A window frame carrying a wide input span and a narrow
            output span under different column names.
        When:
            Caches are built over each pair.
        Then:
            The wider pair should hold rows the narrower one excludes,
            because a control is grouped over the input window while
            the signal is grouped over the output window.

        The grouping's own bounds test calls it directly and never
        goes through here, so without this an argument `build` drops on
        the way to the grouping goes unnoticed.
        """

        # Arrange
        windows = polars.DataFrame(
            {
                "chrom": ["chr1"],
                "in_start": [8],
                "in_end": [16],
                "out_start": [13],
                "out_end": [16],
            },
            schema={
                "chrom": polars.Utf8,
                "in_start": polars.Int64,
                "in_end": polars.Int64,
                "out_start": polars.Int64,
                "out_end": polars.Int64,
            },
        )

        # Act
        wide = cache.WindowSignalCache.build(
            windows, tracks, bound_columns=("in_start", "in_end"), residency="memory"
        )
        narrow = cache.WindowSignalCache.build(
            windows, tracks, bound_columns=("out_start", "out_end"), residency="memory"
        )

        # Assert
        assert wide.meta["n_sites"] > narrow.meta["n_sites"]
        assert narrow.meta["n_sites"] == 0

    def test_build_should_hold_a_coverage_channel_a_draw_reads_as_coverage(self, deltas):
        """Test a cache built over a track of coverage deltas.

        Given:
            A window across the spans of a coverage track at a scale of
            a half.
        When:
            A cache is built over it and the window is drawn plainly
            and mirrored.
        Then:
            The plain draw should be the spans' coverage times the half
            at every base, and the mirrored draw the same reversed.
        """

        # Arrange
        pytest.importorskip("polars_bio")
        windows = window_frame([("chr1", 5, 40)])
        expected = coverage(SPANS, 5, 40) * 0.5

        # Act
        built = cache.WindowSignalCache.build(windows, [deltas], residency="memory")

        # Assert
        numpy.testing.assert_array_equal(built.window(0, 0, 35)[0].numpy(), expected)
        numpy.testing.assert_array_equal(
            built.window(0, 0, 35, reverse_complement=True)[0].numpy(), expected[::-1]
        )

    def test_build_should_put_its_scratch_where_it_was_told(self, tracks, tmp_path):
        """Test the directory a scratch cache writes its arrays into.

        Given:
            A directory of the caller's choosing.
        When:
            A scratch cache is built with it.
        Then:
            The arrays should have been written beneath that directory,
            so a caller can put scratch on a volume that is fast or
            large enough for it rather than wherever the platform puts
            temporary files.
        """

        # Arrange
        chosen = tmp_path / "scratch"
        chosen.mkdir()

        # Act
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]),
            tracks,
            residency="mapped",
            scratch_dir=str(chosen),
        )
        root = built.mapped_dir

        # Assert
        assert os.path.dirname(root) == str(chosen)

    def test_build_should_put_its_scratch_under_the_scratch_variable(
        self, monkeypatch, tmp_path, tracks
    ):
        """Test that a built cache reaches the scratch variable too.

        Given:
            ``QUADRAT_SCRATCH_DIR`` naming a directory, and no scratch
            directory passed.
        When:
            A mapped cache is built.
        Then:
            Its arrays should sit directly beneath that directory, as
            they do for a cache made from arrays, because `build` is
            the call most callers make.
        """

        # Arrange
        monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(tmp_path))

        # Act
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="mapped"
        )

        # Assert
        assert os.path.dirname(built.mapped_dir) == str(tmp_path)

    def test_build_should_keep_the_arrays_in_memory_under_fork(self, mocker, tracks):
        """Test the residency chosen when workers are forked.

        Given:
            A start method of ``fork`` and no residency asked for.
        When:
            A cache is built.
        Then:
            It should hold the arrays in memory, because a forked
            worker already shares them copy-on-write and a mapping
            would only add the page-fault indirection.
        """

        # Arrange
        mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")

        # Act
        built = cache.WindowSignalCache.build(window_frame([("chr1", 8, 16)]), tracks)

        # Assert
        assert built.mapped_dir is None

    @pytest.mark.parametrize("method", ["spawn", "forkserver"])
    def test_build_should_map_the_arrays_under_a_start_method_other_than_fork(
        self, mocker, tracks, method
    ):
        """Test the residency chosen when workers are not forked from the parent.

        Given:
            A start method of ``spawn`` or ``forkserver`` and no
            residency asked for.
        When:
            A cache is built.
        Then:
            It should write the arrays for mapping, because a worker
            started either way inherits none of the parent's arrays and
            would otherwise be sent one pickled copy each.
        """

        # Arrange
        mocker.patch.object(multiprocessing, "get_start_method", return_value=method)

        # Act
        built = cache.WindowSignalCache.build(window_frame([("chr1", 8, 16)]), tracks)

        # Assert
        assert built.mapped_dir is not None

    @pytest.mark.parametrize(
        ("platform_methods", "mapped"),
        [
            (["fork", "spawn", "forkserver"], False),
            (["spawn", "fork", "forkserver"], True),
            (["forkserver", "fork", "spawn"], True),
        ],
        ids=["fork_first", "spawn_first", "forkserver_first"],
    )
    def test_build_should_follow_the_platform_default_when_the_start_method_is_unchosen(
        self, mocker, tracks, platform_methods, mapped
    ):
        """Test the residency chosen before the program picks a start method.

        Given:
            No start method chosen yet, on a platform whose default is
            ``fork`` (Linux before 3.14), ``spawn`` (macOS) or
            ``forkserver`` (Linux from 3.14).
        When:
            A cache is built with no residency asked for.
        Then:
            It should hold the arrays in memory under a ``fork``
            default and write them for mapping under either other,
            because the platform default is how the program's workers
            will in fact start, and reading it binds nothing.
        """

        # Arrange
        mocker.patch.object(multiprocessing, "get_start_method", return_value=None)
        mocker.patch.object(
            multiprocessing, "get_all_start_methods", return_value=platform_methods
        )

        # Act
        built = cache.WindowSignalCache.build(window_frame([("chr1", 8, 16)]), tracks)

        # Assert
        assert (built.mapped_dir is not None) is mapped

    def test_build_should_raise_type_error_when_given_a_single_track(self, tracks):
        """Test the build's answer for one track where a collection is taken.

        Given:
            A single track path rather than a list of them.
        When:
            A cache is built over it.
        Then:
            It should raise `TypeError` naming the build and saying to
            pass a one-element list.
        """

        # Act & assert
        with pytest.raises(
            TypeError,
            match=r"WindowSignalCache\.build reads one track per channel.*"
            "one-element list",
        ):
            cache.WindowSignalCache.build(window_frame([("chr1", 8, 16)]), tracks[0])

    def test_build_should_refuse_an_unknown_residency(self, tracks):
        """Test the refusal of a residency that is neither.

        Given:
            A residency this does not implement.
        When:
            A cache is built.
        Then:
            It should raise `ValueError` naming both choices and
            ``None``, rather than silently taking one of them.
        """

        # Act & assert
        with pytest.raises(
            ValueError, match=r"residency must be one of 'memory', 'mapped' or None"
        ):
            cache.WindowSignalCache.build(
                window_frame([("chr1", 8, 16)]), tracks, residency="mmap"
            )

    @pytest.mark.packaging
    def test_build_should_keep_its_scratch_until_the_process_ends(self):
        """Test how long the directory a mapped cache made lasts.

        Given:
            A mapped cache in a fresh interpreter, which made its own
            scratch directory.
        When:
            The last reference to it is dropped, and then the process
            exits.
        Then:
            The directory should survive the drop and be gone after the
            exit, so a caller that pickles a cache into workers has
            nothing to keep alive -- and a run that builds a hundred
            still does not leave them behind.

        In a child interpreter because the second half only happens at
        interpreter exit: the reap is an `atexit` hook, which is what
        takes the directory's lifetime off the value and so off the
        parent's bookkeeping.
        """

        # Arrange
        program = (
            "import gc, os, polars\n"
            "from quadrat import cache\n"
            "windows = polars.DataFrame("
            "{'chrom': ['chr1'], 'sig_start': [8], 'sig_end': [16]})\n"
            "rows = polars.DataFrame("
            "{'chrom': ['chr1'], 'pos': [10], 'value': [1.0]})\n"
            "built = cache.WindowSignalCache.build("
            "windows, [rows], residency='mapped')\n"
            "root = built.mapped_dir\n"
            "del built\n"
            "gc.collect()\n"
            "print(os.path.isdir(root))\n"
            "print(root)\n"
        )

        # Act
        result = run_child(
            [sys.executable, "-c", program], "the child interpreter failed"
        )
        survived, root = result.stdout.strip().splitlines()

        # Assert
        assert survived == "True"
        assert not os.path.exists(root)

    def test_build_should_leave_its_scratch_when_a_workers_copy_is_dropped(self, tracks):
        """Test what a worker's copy of a cache that owns its scratch deletes.

        Given:
            A cache that built its own scratch directory, pickled and
            restored as a worker's copy would be.
        When:
            The restored copy is dropped and collected.
        Then:
            The directory should still be there and the original should
            still read the same draw, because the copy owns nothing --
            every loader worker holds one of these, and the first to
            exit would otherwise delete the arrays the rest are
            mapping.

        A weak assertion on its own, because nothing deletes a
        scratch directory on drop in any process -- the reap is an
        `atexit` hook, so a copy that goes away is a non-event by
        construction rather than by a guard. What it still pins is the
        second half: the original keeps reading through the same files
        after a copy of it has been collected. The lifetime itself is
        pinned by the child-interpreter test that keeps the scratch
        until the process ends, and the pid that scopes it by the
        forked-child test.
        """

        # Arrange
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="mapped"
        )
        root = built.mapped_dir
        expected = built.window(0, 0, 8).numpy()
        restored = pickle.loads(pickle.dumps(built))

        # Act
        del restored
        gc.collect()

        # Assert
        assert os.path.isdir(root)
        assert numpy.array_equal(built.window(0, 0, 8).numpy(), expected)

    @pytest.mark.parametrize("residency", cache.RESIDENCIES)
    def test_build_should_draw_the_same_within_one_byte_as_within_the_default(
        self, mixed, residency
    ):
        """Test that a budget changes how a cache is built and not what it draws.

        Given:
            A channel of each kind over overlapping windows, in either
            residency.
        When:
            A cache is built within a budget of one byte, and another
            within the default.
        Then:
            Every window should draw the same from both.
        """

        # Arrange
        tracks, joint = mixed

        # Act
        bounded = cache.WindowSignalCache.build(
            joint, tracks, residency=residency, budget=1
        )
        unbounded = cache.WindowSignalCache.build(joint, tracks, residency=residency)

        # Assert
        for index in range(len(joint)):
            assert torch.equal(
                bounded.window(index, 0, 160), unbounded.window(index, 0, 160)
            )

    def test_build_should_group_a_mapped_cache_straight_into_its_scratch_directory(
        self, mixed, tmp_path
    ):
        """Test what a mapped build leaves in its scratch directory.

        Given:
            A channel of each kind over overlapping windows.
        When:
            A cache is built mapped, into a named scratch directory, and
            another in memory.
        Then:
            Every window should draw the same from both, and the mapped
            cache's directory should hold the four arrays and nothing
            else.
        """

        # Arrange
        tracks, joint = mixed

        # Act
        mapped = cache.WindowSignalCache.build(
            joint, tracks, residency="mapped", scratch_dir=str(tmp_path)
        )
        held = cache.WindowSignalCache.build(joint, tracks, residency="memory")

        # Assert
        for index in range(len(joint)):
            assert torch.equal(mapped.window(index, 0, 160), held.window(index, 0, 160))
        assert os.listdir(tmp_path) == [os.path.basename(mapped.mapped_dir)]
        assert sorted(os.listdir(mapped.mapped_dir)) == sorted(
            name + ".npy" for name in ("offsets", "pos", "val", "chan")
        )

    def test_build_should_write_the_arrays_write_cache_arrays_writes_when_posix_fallocate_is_missing(
        self, mixed, tmp_path, monkeypatch
    ):
        """Test a mapped build on a platform with no `os.posix_fallocate`.

        Given:
            A platform with no `os.posix_fallocate`, so the arrays are
            reserved by writing zeros, and a channel of each kind.
        When:
            A cache is built mapped within a budget of one byte.
        Then:
            Its arrays should be the files `write_cache_arrays` writes for
            `group_track`'s arrays.
        """

        # Arrange
        tracks, joint = mixed
        expected = cache.group_track(joint, tracks)
        reference = tmp_path / "reference"
        reference.mkdir()
        cache.write_cache_arrays(str(reference), *expected[:4])
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        monkeypatch.delattr(os, "posix_fallocate", raising=False)

        # Act
        built = cache.WindowSignalCache.build(
            joint, tracks, residency="mapped", scratch_dir=str(scratch), budget=1
        )

        # Assert
        for path in reference.iterdir():
            assert (
                pathlib.Path(built.mapped_dir, path.name).read_bytes()
                == path.read_bytes()
            )

    def test_build_should_raise_and_leave_nothing_when_its_zeros_cannot_be_written(
        self, mixed, tmp_path, monkeypatch, mocker
    ):
        """Test a full disk on a platform with no `os.posix_fallocate`.

        Given:
            A platform with no `os.posix_fallocate`, and a disk that
            refuses the zeros an array is reserved with, as a full one
            does.
        When:
            A cache is built mapped.
        Then:
            It should raise `OSError` carrying ``ENOSPC`` rather than end
            the process, and leave the scratch directory empty.
        """

        # Arrange
        tracks, joint = mixed
        monkeypatch.delattr(os, "posix_fallocate", raising=False)
        real_open = open
        refused = []

        def full_disk_open(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if mode == "r+b":
                write = handle.write

                def refuse_zeros(data):
                    if len(data) > 1 and not any(bytes(data[:64])):
                        refused.append(path)
                        raise OSError(errno.ENOSPC, "No space left on device")
                    return write(data)

                handle.write = refuse_zeros
            return handle

        mocker.patch.object(builtins, "open", side_effect=full_disk_open)

        # Act
        with pytest.raises(OSError) as raised:
            cache.WindowSignalCache.build(
                joint, tracks, residency="mapped", scratch_dir=str(tmp_path)
            )

        # Assert
        assert refused
        assert raised.value.errno == errno.ENOSPC
        assert os.listdir(tmp_path) == []

    def test_build_should_leave_no_scratch_when_loading_into_memory_fails(
        self, tracks, tmp_path, mocker
    ):
        """Test a build in memory whose load fails partway.

        Given:
            A named scratch directory, and the second array's load into
            memory refused with `OSError`.
        When:
            A cache is built in memory.
        Then:
            It should raise the `OSError`, and leave the scratch
            directory empty.
        """

        # Arrange
        load = numpy.load
        calls = []

        def refused(path, *args, **kwargs):
            if kwargs.get("mmap_mode") is None:
                calls.append(path)
                if len(calls) == 2:
                    raise OSError("refused")
            return load(path, *args, **kwargs)

        mocker.patch.object(numpy, "load", side_effect=refused)

        # Act & assert
        with pytest.raises(OSError, match="refused"):
            cache.WindowSignalCache.build(
                window_frame([("chr1", 8, 16)]),
                tracks,
                residency="memory",
                scratch_dir=str(tmp_path),
            )
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.packaging
    def test_build_should_leave_no_scratch_behind_when_the_write_fails(
        self, mocker, tmp_path, tracks
    ):
        """Test what a failed array write leaves on disk.

        Given:
            A scratch disk on which the arrays' blocks cannot be
            allocated, as on a full disk.
        When:
            A cache is built mapped.
        Then:
            It should raise `OSError` carrying ``ENOSPC``, and leave no
            directory behind at once rather than at exit, because a full
            disk is the worst moment to go on holding a partly written
            set of arrays until the process ends.
        """

        # Arrange
        mocker.patch.object(
            os,
            "posix_fallocate",
            create=True,
            side_effect=OSError(errno.ENOSPC, "No space left on device"),
        )

        # Act
        with pytest.raises(OSError) as raised:
            cache.WindowSignalCache.build(
                window_frame([("chr1", 8, 16)]),
                tracks,
                residency="mapped",
                scratch_dir=str(tmp_path),
            )

        # Assert
        assert raised.value.errno == errno.ENOSPC
        assert os.listdir(tmp_path) == []

    @pytest.mark.parametrize("residency", ["mapped", "memory"])
    def test_build_should_raise_the_error_its_write_raised(
        self, mocker, tmp_path, tracks, residency
    ):
        """Test the type of a failed write's error on a build that persists nothing.

        Given:
            A scratch disk whose arrays' blocks cannot be allocated, for
            want of permission.
        When:
            A cache is built in either residency.
        Then:
            It should raise `PermissionError` itself, as the write did,
            rather than another `OSError` carrying its errno, and leave
            the scratch directory empty.
        """

        # Arrange
        mocker.patch.object(
            os,
            "posix_fallocate",
            create=True,
            side_effect=PermissionError(errno.EACCES, "Permission denied"),
        )

        # Act
        with pytest.raises(OSError) as raised:
            cache.WindowSignalCache.build(
                window_frame([("chr1", 8, 16)]),
                tracks,
                residency=residency,
                scratch_dir=str(tmp_path),
            )

        # Assert
        assert type(raised.value) is PermissionError
        assert os.listdir(tmp_path) == []

    def test_build_should_write_a_mapped_cache_as_write_cache_arrays_writes_its_arrays(
        self, mixed, tmp_path
    ):
        """Test the files a mapped build groups straight to disk.

        Given:
            A channel of each kind, and a scratch directory.
        When:
            A cache is built mapped within a budget of one byte.
        Then:
            Its directory should hold exactly the four array files, with the
            bytes `write_cache_arrays` writes for `group_track`'s arrays,
            and its counts should be `array_meta`'s for them.
        """

        # Arrange
        tracks, joint = mixed
        expected = cache.group_track(joint, tracks)
        reference = tmp_path / "reference"
        reference.mkdir()
        cache.write_cache_arrays(str(reference), *expected[:4])
        scratch = tmp_path / "scratch"
        scratch.mkdir()

        # Act
        built = cache.WindowSignalCache.build(
            joint, tracks, residency="mapped", scratch_dir=str(scratch), budget=1
        )

        # Assert
        directory = pathlib.Path(built.mapped_dir)
        assert sorted(path.name for path in directory.iterdir()) == sorted(
            path.name for path in reference.iterdir()
        )
        for path in reference.iterdir():
            assert (directory / path.name).read_bytes() == path.read_bytes()
        assert built.meta == cache.array_meta(expected)

    def test_build_should_write_empty_arrays_where_no_window_holds_a_site(
        self, mixed, tmp_path
    ):
        """Test the arrays a mapped build that finds nothing writes.

        Given:
            Windows on a contig no track records anything on.
        When:
            A cache is built mapped over them.
        Then:
            It should write ``offsets`` of one more than the windows, all
            zero, and ``pos``, ``val`` and ``chan`` of no element, each
            readable whether mapped or loaded.
        """

        # Arrange
        tracks, _ = mixed
        windows = window_frame([("chr9", 0, 10), ("chr9", 20, 30)])

        # Act
        built = cache.WindowSignalCache.build(
            windows, tracks, residency="mapped", scratch_dir=str(tmp_path)
        )

        # Assert
        assert built.meta == {"n_channels": 4, "n_windows": 2, "n_sites": 0}
        for mode in (None, "r"):
            offsets, pos, val, chan = (
                numpy.load(os.path.join(built.mapped_dir, name + ".npy"), mmap_mode=mode)
                for name in ("offsets", "pos", "val", "chan")
            )
            assert offsets.tolist() == [0, 0, 0]
            assert (len(pos), len(val), len(chan)) == (0, 0, 0)

    def test_build_should_leave_no_spill_behind_when_a_bigwig_cannot_be_read(
        self, tmp_path
    ):
        """Test what a mapped build that fails leaves in its scratch directory.

        Given:
            Two bigWig channels, the second with its data block zeroed.
        When:
            A cache is built mapped over a window on the block.
        Then:
            It should raise `ValueError`, and leave the scratch directory
            empty.
        """

        # Arrange
        root = tmp_path / "bigwigs"
        root.mkdir()
        bigwigs = builders.write_bigwigs_with_an_unreadable_block(root, TWO_CONTIGS, 2)
        scratch = tmp_path / "scratch"
        scratch.mkdir()

        # Act & assert
        with pytest.raises(ValueError, match=r"t1\.bw"):
            cache.WindowSignalCache.build(
                window_frame([("chr1", 0, 20)]),
                bigwigs,
                residency="mapped",
                scratch_dir=str(scratch),
            )
        assert list(scratch.iterdir()) == []

    def test_build_should_hold_the_readers_of_one_group_at_a_time(
        self, many_bigwigs, tmp_path, mocker
    ):
        """Test how many bigWig readers a build holds at once.

        Given:
            33 bigWig channels, one more than a group's worth, and a
            record of the files readers are made for and of the readers
            alive each time one is made.
        When:
            A cache is built mapped over them.
        Then:
            Every channel's reader should be made, and fewer readers than
            there are channels should ever be alive at once, which with
            one channel past a full group means no more than a group's.
        """

        # Arrange
        bigwigs, _ = many_bigwigs
        alive = weakref.WeakSet()
        most = []
        per_file = collections.Counter()
        made = figwig.BigWigReader

        def counted(path):
            reader = made(path)
            alive.add(reader)
            most.append(len(alive))
            per_file[os.fspath(path)] += 1
            return reader

        mocker.patch.object(figwig, "BigWigReader", side_effect=counted)

        # Act
        cache.WindowSignalCache.build(
            span_windows(TWO_CONTIGS, 60, 37),
            bigwigs,
            residency="mapped",
            scratch_dir=str(tmp_path),
        )

        # Assert
        assert sorted(per_file) == sorted(os.fspath(path) for path in bigwigs)
        assert max(most) < len(bigwigs)

    def test_build_should_peak_under_twice_its_budget_at_four_times_the_bigwig_channels(
        self, dense_enough_bigwigs, tmp_path
    ):
        """Test that what a build allocates follows its budget rather than its channels.

        Given:
            Sparse bigWig channels, 8 of whose sites spilled take more
            than a budget of 1 MiB, and 32 of whose take about four times
            that.
        When:
            A cache is built mapped within that budget over the 8, and
            over all 32, each with its Python and numpy allocations traced
            (figwig's and polars' own are not).
        Then:
            Both traced peaks should be under twice the budget.
        """

        # Arrange
        bigwigs, windows = dense_enough_bigwigs
        budget = 1 << 20
        peaks, sites = [], []

        # Act
        for count in (8, 32):
            tracemalloc.start()
            try:
                built = cache.WindowSignalCache.build(
                    windows,
                    bigwigs[:count],
                    residency="mapped",
                    scratch_dir=str(tmp_path),
                    budget=budget,
                )
                peaks.append(tracemalloc.get_traced_memory()[1])
                sites.append(built.meta["n_sites"])
            finally:
                tracemalloc.stop()

        # Assert
        assert sites[0] * 10 > budget
        assert sites[1] > 3.9 * sites[0]
        assert max(peaks) < 2 * budget

    def test_adopt_should_leave_the_directory_when_the_cache_is_dropped(
        self, tmp_path, tracks
    ):
        """Test that an adopted entry outlives the cache reading it.

        Given:
            Arrays on disk, adopted rather than built.
        When:
            The cache is dropped.
        Then:
            The directory should remain, because a persistent entry
            outlives every cache that reads it and the first run to
            finish would otherwise delete what every later run is
            counting on.
        """

        # Arrange
        grouped = cache.group_track(window_frame([("chr1", 8, 16)]), tracks)
        root = str(tmp_path / "entry")
        os.makedirs(root)
        cache.write_cache_arrays(root, *grouped[:4])
        adopted = cache.WindowSignalCache.adopt(
            root, grouped[4], cache.array_meta(grouped)
        )
        assert adopted.window(0, 0, 8).numpy().sum() > 0

        # Act
        del adopted
        gc.collect()

        # Assert
        assert os.path.isdir(root)

    def test_adopt_should_leave_its_files_when_a_workers_copy_is_dropped(
        self, tmp_path, tracks
    ):
        """Test what a worker's copy of an adopted cache deletes.

        Given:
            An adopted cache, pickled and restored as a worker's copy
            would be.
        When:
            The restored copy is dropped and collected.
        Then:
            The arrays should still be there and the original should
            still read the same draw, because a worker that exits first
            must not delete what every other worker is mapping.
        """

        # Arrange
        grouped = cache.group_track(window_frame([("chr1", 8, 16)]), tracks)
        root = str(tmp_path / "shared")
        os.makedirs(root)
        cache.write_cache_arrays(root, *grouped[:4])
        adopted = cache.WindowSignalCache.adopt(
            root, grouped[4], cache.array_meta(grouped)
        )
        expected = adopted.window(0, 0, 8).numpy()
        restored = pickle.loads(pickle.dumps(adopted))

        # Act
        del restored
        gc.collect()

        # Assert
        assert os.path.isdir(root)
        assert numpy.array_equal(adopted.window(0, 0, 8).numpy(), expected)

    def test_n_channels_should_report_what_the_arrays_cannot_recover(self, corpus):
        """Test the channel count of a cache whose last channel is empty.

        Given:
            A cache whose final channel recorded nothing in any window.
        When:
            Its channel count is read and a window taken.
        Then:
            Both should include that channel, because a channel with no
            rows leaves no trace in the channel index and a reader
            would otherwise build a dense array one row short.
        """

        # Arrange
        pytest.importorskip("polars_bio")

        # Act
        built = cache.WindowSignalCache.build(
            window_frame([("chr2", 0, 8)]), corpus.tracks, residency="memory"
        )

        # Assert
        assert built.n_channels == 2
        assert tuple(built.window(0, 0, 8).shape) == (2, 8)

    @pytest.mark.parametrize("residency", ["memory", "mapped", "adopted"])
    @pytest.mark.parametrize("n_windows", [0, 1, 3])
    def test_n_windows_should_count_the_windows_it_was_built_for(
        self, tmp_path, n_windows, residency
    ):
        """Test the window count a reader checks a cache against.

        Given:
            Grouped arrays over no, one or three windows, none holding
            a row, held in memory, memory-mapped, or written as an
            entry and adopted.
        When:
            A cache is made from them and its window count read.
        Then:
            It should be the number of windows, whatever the residency.
        """

        # Arrange
        grouped = builders.empty_grouped(n_windows)
        if residency == "adopted":
            root = str(tmp_path / "entry")
            os.makedirs(root)
            cache.write_cache_arrays(root, *grouped[:4])

        # Act
        if residency == "adopted":
            made = cache.WindowSignalCache.adopt(root, 1, cache.array_meta(grouped))
        else:
            made = cache.WindowSignalCache.from_arrays(grouped, residency=residency)

        # Assert
        assert made.n_windows == n_windows

    def test_n_windows_should_count_the_arrays_of_a_cache_built_with_no_meta(self):
        """Test the count of a cache constructed directly.

        Given:
            Grouped arrays over three windows, handed to the
            constructor with no ``meta``.
        When:
            Its window count is read.
        Then:
            It should be three, counted from the arrays, rather than
            fail on the missing record.
        """

        # Arrange
        offsets, pos, val, chan, n_channels = builders.empty_grouped(3)

        # Act
        made = cache.WindowSignalCache(offsets, pos, val, chan, n_channels=n_channels)

        # Assert
        assert made.n_windows == 3

    @pytest.mark.parametrize("residency", ["memory", "mapped"])
    def test_meta_should_report_what_the_arrays_hold(self, tracks, residency):
        """Test the counts a cache carries beside its arrays.

        Given:
            A cache over two windows holding a known number of rows.
        When:
            Its counts are read.
        Then:
            They should report the channels, the windows and the sites,
            at either residency, so a reader can size a draw without
            touching a mapped array.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
        grouped = cache.group_track(windows, tracks)

        # Act
        built = cache.WindowSignalCache.from_arrays(grouped, residency=residency)

        # Assert
        assert built.meta == {
            "n_channels": 2,
            "n_windows": 2,
            "n_sites": int(grouped[0][-1]),
        }

    def test_nbytes_should_total_the_four_arrays(self, tracks):
        """Test what a cache reports for its own size.

        Given:
            A cache over one window.
        When:
            Its byte count is taken.
        Then:
            It should be the sum over the four arrays, which is what
            makes the sparse layout's cost measurable rather than
            asserted.
        """

        # Arrange
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

        # Act & assert
        assert built.nbytes() == 2 * 8 + 3 * (4 + 4 + 2)

    def test_nbytes_should_total_the_arrays_of_a_cache_without_counts(self):
        """Test the byte count of a cache constructed with no record.

        Given:
            Grouped arrays for three windows, constructed into a cache
            with no ``meta``.
        When:
            Its byte count is taken.
        Then:
            It should be the sum over the four arrays.
        """

        # Arrange
        offsets, pos, val, chan, n_channels = builders.empty_grouped(3)
        made = cache.WindowSignalCache(offsets, pos, val, chan, n_channels=n_channels)

        # Act
        counted = made.nbytes()

        # Assert
        assert counted == sum(array.nbytes for array in (offsets, pos, val, chan))

    @pytest.mark.parametrize(
        "meta", [{}, {"n_windows": "x", "n_sites": 1}, ["n_windows", "n_sites"]]
    )
    def test_nbytes_should_raise_value_error_for_a_record_that_counts_nothing(
        self, meta
    ):
        """Test the byte count of a cache whose record carries no counts.

        Given:
            Grouped arrays constructed into a cache whose ``meta`` is
            empty, holds a count that is not one, or is not a mapping.
        When:
            Its byte count is taken.
        Then:
            It should raise `ValueError` rather than guess.
        """

        # Arrange
        offsets, pos, val, chan, n_channels = builders.empty_grouped(3)
        made = cache.WindowSignalCache(
            offsets, pos, val, chan, n_channels=n_channels, meta=meta
        )

        # Act & assert
        with pytest.raises(ValueError):
            made.nbytes()

    def test_nbytes_should_count_a_mapped_cache_without_mapping_it(
        self, tracks, tmp_path, mocker
    ):
        """Test the byte count of a cache held mapped.

        Given:
            A cache over one window built mapped, which carries its
            counts.
        When:
            Its byte count is taken.
        Then:
            It should equal the count of the same cache held in memory,
            and map no array to answer it.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16)])
        mapped = cache.WindowSignalCache.build(
            windows, tracks, residency="mapped", scratch_dir=str(tmp_path)
        )
        held = cache.WindowSignalCache.build(windows, tracks, residency="memory")
        loads = mocker.spy(numpy, "load")

        # Act
        counted = mapped.nbytes()

        # Assert
        assert counted == held.nbytes()
        assert loads.call_count == 0

    @pytest.mark.parametrize("residency", ["memory", "mapped"])
    def test_window_should_read_back_what_a_coordinate_read_returns(
        self, tracks, residency
    ):
        """Test the cache against the reader, over every window.

        Given:
            A cache built for three windows, in each residency.
        When:
            Each window is read at no jitter.
        Then:
            It should equal what `TrackStore` reads over the same
            interval, so the cache and a coordinate read describe one
            signal whichever residency holds the arrays.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 396, 404)])
        store = sources.TrackStore(tracks)

        # Act
        built = cache.WindowSignalCache.build(windows, tracks, residency=residency)

        # Assert
        for index, (chrom, start, end) in enumerate(
            zip(windows["chrom"], windows["sig_start"], windows["sig_end"])
        ):
            expected = store.window(chrom, start, end).numpy()
            read = built.window(index, 0, int(end) - int(start)).numpy()
            assert numpy.array_equal(read, expected), index

    @pytest.mark.parametrize("residency", ["memory", "mapped"])
    def test_window_should_match_the_store_at_every_jitter(
        self, corpus, tracks, residency
    ):
        """Test every draw the corpus's geometry admits against the reader.

        Given:
            A window around every recorded row, each spanning the
            corpus's output window plus its jitter bound on both sides,
            cached in each residency.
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
        built = cache.WindowSignalCache.build(windows, tracks, residency=residency)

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), duplicate_tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )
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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), three_channel.tracks, residency="memory"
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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )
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
        built = cache.WindowSignalCache.build(windows, tracks, residency="memory")

        # Act
        empty = built.window(1, 0, 20).numpy()

        # Assert
        assert tuple(empty.shape) == (2, 20)
        assert empty.sum() == 0

    @pytest.mark.parametrize("residency", cache.RESIDENCIES)
    @pytest.mark.parametrize("index", [-1, -2, -3, 2])
    def test_window_should_refuse_an_index_outside_its_windows(
        self, tracks, residency, index
    ):
        """Test a draw from a window the cache was not built for.

        Given:
            A cache built for two windows, held in memory or mapped.
        When:
            A window is read at a negative index, or one past the last.
        Then:
            It should raise `IndexError` naming the range.
        """

        # Arrange
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16), ("chr1", 20, 28)]),
            tracks,
            residency=residency,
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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16), ("chr1", 20, 28)]),
            tracks,
            residency="memory",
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
        reader = cache.WindowSignalCache.from_arrays(
            (
                numpy.array([0, 1], dtype=numpy.int64),
                numpy.array([1], dtype=numpy.int32),
                numpy.array([1.0], dtype=numpy.float32),
                numpy.array([0], dtype=numpy.int16),
                1,
            ),
            residency="memory",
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
        made = cache.WindowSignalCache.from_arrays(
            builders.empty_grouped(3), residency="memory"
        )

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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 20, 28), ("chr1", 8, 16)]),
            tracks,
            residency="memory",
        )
        expected = built.window(1, 0, 8)
        assert expected.abs().sum() > 0

        # Act
        read = built.window(index, 0, 8)

        # Assert
        assert torch.equal(read, expected)

    def test_window_should_answer_a_draw_the_caller_may_write_to(self, tracks):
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
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="mapped"
        )
        first = built.window(0, 0, 8)
        expected = first.numpy().copy()

        # Act
        first += 99.0

        # Assert
        assert numpy.array_equal(built.window(0, 0, 8).numpy(), expected)

    @settings(FILE_BACKED, max_examples=25)
    @given(spans=window_sets, residency=st.sampled_from(["memory", "mapped"]))
    def test_window_should_answer_the_same_after_a_pickle_round_trip(
        self, tracks, spans, residency
    ):
        """Test the crossing a spawned worker makes, over the domain.

        Given:
            Any window set over one contig, cached in either residency,
            with every window already read so a mapped cache's arrays
            are open.
        When:
            The cache is pickled, restored, and every window read again.
        Then:
            Each draw and the counts should be identical, because under
            spawn a worker holds only what the pickle carried, whichever
            residency holds the arrays.
        """

        # Arrange
        windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])
        built = cache.WindowSignalCache.build(windows, tracks, residency=residency)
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
        assert (restored.n_channels, restored.meta) == (built.n_channels, built.meta)
        for index, length in enumerate(lengths):
            read = restored.window(index, 0, length).numpy()
            assert numpy.array_equal(read, expected[index]), index

    def test_window_should_map_the_arrays_afresh_after_a_pickle_round_trip(
        self, tmp_path, tracks
    ):
        """Test that a restored mapped cache opens its files rather than carrying them.

        Given:
            A mapped cache that has already read a window, whose array
            files are then replaced on disk by another grouping's.
        When:
            It is pickled, restored, and the window read from the copy.
        Then:
            The copy should read the replacement files, because a
            worker's copy has to map the arrays in its own process
            rather than carry the parent's mapping across.
        """

        # Arrange
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="mapped"
        )
        built.window(0, 0, 8)
        other = cache.group_track(window_frame([("chr1", 10, 18)]), tracks)
        expected = cache.WindowSignalCache.from_arrays(other, residency="memory")
        staged = str(tmp_path / "other")
        os.makedirs(staged)
        cache.write_cache_arrays(staged, *other[:4])
        for name in os.listdir(staged):
            os.replace(os.path.join(staged, name), os.path.join(built.mapped_dir, name))

        # Act
        restored = pickle.loads(pickle.dumps(built))

        # Assert
        assert numpy.array_equal(
            restored.window(0, 0, 8).numpy(), expected.window(0, 0, 8).numpy()
        )

    def test_window_should_map_the_arrays_afresh_when_the_pid_moves(
        self, mocker, tmp_path, tracks
    ):
        """Test what a mapped cache reads in a process other than the one that opened it.

        Given:
            A mapped cache that has already read a window, whose array
            files are then replaced on disk by another grouping's.
        When:
            The window is read again under another process id, as a
            forked worker reads its inherited copy.
        Then:
            It should read the replacement files, because a mapping
            opened by the parent is not this process's to use.
        """

        # Arrange
        built = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="mapped"
        )
        built.window(0, 0, 8)
        other = cache.group_track(window_frame([("chr1", 10, 18)]), tracks)
        expected = cache.WindowSignalCache.from_arrays(other, residency="memory")
        staged = str(tmp_path / "other")
        os.makedirs(staged)
        cache.write_cache_arrays(staged, *other[:4])
        for name in os.listdir(staged):
            os.replace(os.path.join(staged, name), os.path.join(built.mapped_dir, name))
        mocker.patch.object(os, "getpid", return_value=os.getpid() + 1)

        # Act
        read = built.window(0, 0, 8).numpy()

        # Assert
        assert numpy.array_equal(read, expected.window(0, 0, 8).numpy())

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
        held = cache.WindowSignalCache.build(
            window_frame([("chr1", 8, 16)]), tracks, residency="memory"
        )

        # Act
        drawn = held.window(0, jitter, length, reverse_complement=mirrored).numpy()
        plain = held.window(0, jitter, length).numpy()

        # Assert
        assert tuple(drawn.shape) == (2, length)
        if mirrored:
            assert numpy.array_equal(drawn, numpy.flip(plain, axis=1))
        assert numpy.count_nonzero(drawn) <= int(held.meta["n_sites"])

    @settings(FILE_BACKED, max_examples=25)
    @given(
        jitter=st.integers(min_value=-8, max_value=8),
        length=st.integers(min_value=1, max_value=16),
        mirrored=st.booleans(),
    )
    def test_window_should_answer_the_same_draw_in_either_residency(
        self, tracks, jitter, length, mirrored
    ):
        """Test that the residency holding the arrays changes no draw.

        Given:
            Any jitter within the window, any length up to twice the span,
            and either mirror setting, over one cache held in memory and
            one mapped from the same grouping.
        When:
            The draw is read from each.
        Then:
            The two should be identical, so which residency holds the
            arrays changes nothing a batch carries.
        """

        # Arrange
        windows = window_frame([("chr1", 8, 16)])
        held = cache.WindowSignalCache.build(windows, tracks, residency="memory")
        mapped = cache.WindowSignalCache.build(windows, tracks, residency="mapped")

        # Act
        from_memory = held.window(0, jitter, length, reverse_complement=mirrored)
        from_mapping = mapped.window(0, jitter, length, reverse_complement=mirrored)

        # Assert
        assert numpy.array_equal(from_mapping.numpy(), from_memory.numpy())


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


def test_window_cache_key_should_answer_the_same_key_for_the_same_inputs(tmp_path):
    """Test that the key is a function of the inputs alone.

    Given:
        One input set.
    When:
        Its key is taken twice.
    Then:
        The two should agree, because a key that moved between calls
        would make every run a cold build.
    """

    # Arrange
    given = inputs(tmp_path)

    # Act & assert
    assert cache.window_cache_key(**given) == cache.window_cache_key(**given)


def test_window_cache_key_should_answer_the_same_key_for_every_path_shape(tmp_path):
    """Test that the reference's spelling does not move the key.

    Given:
        One reference named as a `str` and as `bytes`.
    When:
        A key is taken with each.
    Then:
        They should agree, so a caller holding either shape Python
        calls a path gets the same entry.

    An index name built with `str` would hash, for a `bytes`
    reference, the index of a path spelled from a repr -- which is
    absent, so two different genomes would collide on it.
    """

    # Arrange
    given = inputs(tmp_path)
    encoded = dict(given, sequences=os.fsencode(given["sequences"]))

    # Act & assert
    assert cache.window_cache_key(**given) == cache.window_cache_key(**encoded)


def test_window_cache_key_should_notice_a_reference_with_another_index(tmp_path):
    """Test the key's sensitivity to the reference, through its index.

    Given:
        One input set whose reference index is replaced with another
        genome's.
    When:
        Keys are taken before and after.
    Then:
        They should differ, because the index is what `chrom_lengths`
        reads and so what decides the window geometry a reference
        admits.

    Why the index stands for the reference is
    `quadrat.cache.window_cache_key`'s to say.
    """

    # Arrange
    given = inputs(tmp_path)
    before = cache.window_cache_key(**given)

    # Act
    other = builders.write_fasta(str(tmp_path / "other.fa"), {"chr1": 700}, index=True)
    shutil.copyfile(other + ".fai", given["sequences"] + ".fai")

    # Assert
    assert cache.window_cache_key(**given) != before


def test_window_cache_key_should_index_a_reference_before_hashing_it(tmp_path):
    """Test a reference written without a FASTA index.

    Given:
        A reference with no index beside it.
    When:
        A key is taken, and taken again now that an index may exist.
    Then:
        An index should be beside the reference after the first key,
        and the two keys should agree, so a build that indexes the
        reference does not leave its entry under a key no later run
        takes.
    """

    # Arrange
    reference = builders.write_fasta(str(tmp_path / "a.fa"), {"chr1": 600}, index=False)
    arguments = dict(inputs(tmp_path), sequences=reference)

    # Act
    first = cache.window_cache_key(**arguments)
    second = cache.window_cache_key(**arguments)

    # Assert
    assert os.path.exists(reference + ".fai")
    assert first == second


def test_window_cache_key_should_raise_when_the_reference_cannot_be_indexed(
    tmp_path, unindexable_fasta
):
    """Test a reference with no index in a directory nothing can be written to.

    Given:
        A reference that has no index and can be given none.
    When:
        A key is taken.
    Then:
        It should raise `OSError` naming the reference and the command
        that indexes it, rather than key an entry no training read can
        use.
    """

    # Arrange
    arguments = dict(inputs(tmp_path), sequences=unindexable_fasta)

    # Act & assert
    with pytest.raises(OSError, match="samtools faidx") as raised:
        cache.window_cache_key(**arguments)
    assert unindexable_fasta in str(raised.value)


def test_window_cache_key_should_change_when_the_bound_columns_do(tmp_path):
    """Test that the window a cache is grouped over is part of its key.

    Given:
        One input set, keyed over the output window and then over the
        wider input window.
    When:
        The two keys are compared.
    Then:
        They should differ, because the two group different rows into
        every window and an entry built for one would otherwise be
        served to a caller asking for the other.

    The parameter decides what the arrays hold rather than how they
    are computed, which is the line the key is supposed to draw.
    """

    # Arrange
    arguments = inputs(tmp_path)

    # Act
    narrow = cache.window_cache_key(**arguments)
    wide = cache.window_cache_key(bound_columns=("in_start", "in_end"), **arguments)

    # Assert
    assert narrow != wide


def test_window_cache_key_should_answer_the_key_pinned_for_a_fixed_input_set():
    """Test the key against a digest recorded for one input set.

    Given:
        An input set that touches no file: no tracks, no locus files,
        and a reference at an absolute path where nothing exists, with
        every scalar argument set.
    When:
        Its key is taken.
    Then:
        It should equal the digest recorded here, so a change to the
        cache version, the domain tag or how any argument is hashed
        moves every key and has to be made here on purpose.

    The read side of a version change is the wrong-version miss below.
    """

    # Arrange
    arguments = unfiled_inputs(
        chroms=["chr1", "chr2"],
        in_window=2114,
        out_window=1000,
        max_jitter=500,
        summits=True,
        min_counts=10.0,
        max_counts=[100.0, 200.0],
        signal_groups=[2],
        control_groups=[1],
    )

    # Act
    key = cache.window_cache_key(**arguments)

    # Assert
    assert key == "3dde7a8265843321c17284c9ae513c3f7986a4c74c814b224ca8b9312ce4291f"


@pytest.mark.parametrize(
    "spelling",
    [
        lambda: 10,
        lambda: numpy.float32(10.0),
        lambda: numpy.int64(10),
        lambda: pytest.importorskip("torch").tensor(10.0),
    ],
    ids=["int", "float32", "int64", "tensor"],
)
def test_window_cache_key_should_key_a_threshold_by_value_not_spelling(
    tmp_path, spelling
):
    """Test that a threshold of any numeric type reaches the key.

    Given:
        One input set, keyed with a count threshold spelled as a plain
        float and again as another numeric type holding the same
        value, among them the ``float32`` `window_group_sums` yields.
    When:
        The two keys are compared.
    Then:
        They should be equal, because the key is sensitive to the
        threshold and not to the type it arrived in.
    """

    # Arrange
    arguments = inputs(tmp_path)

    # Act
    plain = cache.window_cache_key(min_counts=10.0, **arguments)
    spelled = cache.window_cache_key(min_counts=spelling(), **arguments)

    # Assert
    assert spelled == plain


@settings(max_examples=50)
@given(value=st.floats(width=32, allow_nan=False, allow_infinity=False))
def test_window_cache_key_should_key_any_threshold_by_value_not_spelling(value):
    """Test that a threshold's spelling never reaches the key.

    Given:
        Any finite value ``float32`` can hold, as a lower threshold
        spelled as a Python float, as a ``float32`` scalar and as a
        tensor.
    When:
        A key is taken with each spelling.
    Then:
        All three should be equal, because the key is sensitive to the
        threshold and not to the type `window_group_sums` or a caller
        hands it in.
    """

    # Arrange
    spellings = (
        float(numpy.float32(value)),
        numpy.float32(value),
        torch.tensor(value, dtype=torch.float32),
    )

    # Act
    keys = {
        cache.window_cache_key(**unfiled_inputs(min_counts=spelled))
        for spelled in spellings
    }

    # Assert
    assert len(keys) == 1


@settings(max_examples=50)
@given(
    values=st.lists(
        st.floats(width=32, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=4,
    )
)
def test_window_cache_key_should_key_a_per_group_threshold_by_value_not_spelling(
    values,
):
    """Test that a per-group threshold's container never reaches the key.

    Given:
        Any per-group upper threshold of ``float32``-representable
        values, as a list and as a ``float32`` array.
    When:
        A key is taken with each.
    Then:
        The two should be equal, so a threshold array taken from
        `window_group_sums` keys as the list of the same values does.
    """

    # Act
    listed = cache.window_cache_key(**unfiled_inputs(max_counts=values))
    arrayed = cache.window_cache_key(
        **unfiled_inputs(max_counts=numpy.asarray(values, dtype=numpy.float32))
    )

    # Assert
    assert listed == arrayed


def test_window_cache_key_should_take_a_threshold_per_channel_group(tmp_path):
    """Test that a per-group threshold array is hashed by its values.

    Given:
        One input set, keyed with an upper threshold given as a
        ``float32`` array of one value per channel group, and again
        with one of those values changed.
    When:
        The keys are taken.
    Then:
        Both should be produced rather than refused, and should differ.
    """

    # Arrange
    arguments = inputs(tmp_path)

    # Act
    one = cache.window_cache_key(
        max_counts=numpy.asarray([100.0, 200.0], dtype=numpy.float32), **arguments
    )
    other = cache.window_cache_key(
        max_counts=numpy.asarray([100.0, 201.0], dtype=numpy.float32), **arguments
    )

    # Assert
    assert one != other


def test_window_cache_key_should_refuse_a_reference_that_is_not_a_path(tmp_path):
    """Test the refusal of a reference the key cannot hash.

    Given:
        A reference that is no kind of path.
    When:
        A key is taken.
    Then:
        It should raise `TypeError` naming the parameter, rather than
        hashing a repr and answering a key that looks usable.
    """

    # Arrange
    given = dict(inputs(tmp_path), sequences=42)

    # Act & assert
    with pytest.raises(TypeError, match="window_cache_key hashes.*sequences must be"):
        cache.window_cache_key(**given)


@pytest.mark.parametrize(
    "override",
    [
        {"in_window": 2000},
        {"out_window": 900},
        {"max_jitter": 400},
        {"summits": True},
        {"chroms": ["chr1"]},
        {"signal_groups": [1]},
    ],
)
def test_window_cache_key_should_notice_anything_that_moves_the_windows(
    tmp_path, override
):
    """Test the key's sensitivity to the geometry.

    Given:
        One input set and one changed window argument.
    When:
        Keys are taken with and without it.
    Then:
        They should differ, because every one of these changes which
        positions an entry holds and a shared key would serve the
        wrong ones.
    """

    # Arrange
    given = inputs(tmp_path)

    # Act & assert
    assert cache.window_cache_key(**given) != cache.window_cache_key(
        **dict(given, **override)
    )


@pytest.mark.parametrize(
    "override",
    [
        {"exclusion_lists": None},
        {"controls": None},
        {"control_groups": None},
        {"min_counts": None},
        {"max_counts": None},
        {"signal_groups": None},
    ],
    ids=lambda value: next(iter(value)),
)
def test_window_cache_key_should_notice_every_argument_that_filters_a_window(
    tmp_path, override
):
    """Test the arguments that decide which windows survive.

    Given:
        One input set, keyed with each of these arguments unset and
        then set.
    When:
        The two keys are compared.
    Then:
        They should differ, because each of these changes which windows
        an entry holds or how its channels are pooled -- and a stale
        hit would train on the wrong data and say nothing.
    """

    # Arrange
    arguments = inputs(tmp_path)
    name = next(iter(override))
    set_to = {
        "exclusion_lists": [
            builders.write_bed(str(tmp_path / "x.bed"), [("chr1", 0, 4)])
        ],
        "controls": [str(tmp_path / "c0.track.parquet")],
        "control_groups": [1],
        "min_counts": 10,
        "max_counts": 1000,
        "signal_groups": [1],
    }[name]

    # Act
    unset = cache.window_cache_key(**arguments)
    given = cache.window_cache_key(**dict(arguments, **{name: set_to}))

    # Assert
    assert unset != given


@settings(max_examples=50)
@given(pair=st.lists(thresholds, min_size=2, max_size=2, unique=True))
def test_window_cache_key_should_notice_a_changed_lower_threshold(pair):
    """Test the key's sensitivity to the lower threshold's value.

    Given:
        Two different finite lower thresholds.
    When:
        A key is taken with each.
    Then:
        They should differ, because a threshold decides which windows
        an entry holds, and a key that noticed only that one is set
        would serve one threshold's entry to the other.
    """

    # Arrange
    first, second = pair

    # Act
    one = cache.window_cache_key(**unfiled_inputs(min_counts=first))
    other = cache.window_cache_key(**unfiled_inputs(min_counts=second))

    # Assert
    assert one != other


@settings(max_examples=50)
@given(
    pair=st.lists(
        st.lists(thresholds, min_size=1, max_size=4),
        min_size=2,
        max_size=2,
        unique_by=tuple,
    )
)
def test_window_cache_key_should_notice_a_changed_upper_threshold(pair):
    """Test the key's sensitivity to the upper threshold's values.

    Given:
        Two different per-group upper thresholds.
    When:
        A key is taken with each.
    Then:
        They should differ, for the reason a changed lower threshold
        does.
    """

    # Arrange
    first, second = pair

    # Act
    one = cache.window_cache_key(**unfiled_inputs(max_counts=first))
    other = cache.window_cache_key(**unfiled_inputs(max_counts=second))

    # Assert
    assert one != other


@settings(max_examples=50)
@given(pair=st.lists(contig_subsets, min_size=2, max_size=2, unique_by=tuple))
def test_window_cache_key_should_notice_a_changed_contig_subset(pair):
    """Test the key's sensitivity to which contigs are kept.

    Given:
        Two different contig subsets, either of which may be empty.
    When:
        A key is taken with each.
    Then:
        They should differ, because the subset decides which windows
        exist, and a key that noticed only that one is given would
        serve one subset's entry to the other.
    """

    # Arrange
    first, second = pair

    # Act
    one = cache.window_cache_key(**unfiled_inputs(chroms=first))
    other = cache.window_cache_key(**unfiled_inputs(chroms=second))

    # Assert
    assert one != other


@settings(max_examples=50)
@given(pair=st.lists(group_sizes, min_size=2, max_size=2, unique_by=tuple))
@pytest.mark.parametrize("argument", ["signal_groups", "control_groups"])
def test_window_cache_key_should_notice_a_changed_channel_grouping(argument, pair):
    """Test the key's sensitivity to how a channel set is grouped.

    Given:
        Two different non-empty groupings, for the signal channels or
        for the control channels.
    When:
        A key is taken with each.
    Then:
        They should differ, because the grouping decides how channels
        are pooled for a threshold, and a key that noticed only that a
        grouping is given would serve one grouping's entry to the
        other.
    """

    # Arrange
    first, second = pair

    # Act
    one = cache.window_cache_key(**unfiled_inputs(**{argument: first}))
    other = cache.window_cache_key(**unfiled_inputs(**{argument: second}))

    # Assert
    assert one != other


def test_window_cache_key_should_notice_a_rewritten_track(tmp_path):
    """Test the key's sensitivity to a track's contents.

    Given:
        An input set whose track is rewritten with different rows.
    When:
        Keys are taken before and after.
    Then:
        They should differ, so a re-piled corpus is not read through an
        entry grouped from the previous one.

    A track directory is hashed by its record and a stat of every file
    rather than by its bytes, which is why this is worth pinning: the
    record carries the row counts and the pileup arguments, so a
    regenerated track almost always moves it. A single file has no
    record and is hashed by its stat alone; see the tests that touch
    one in place.
    """

    # Arrange
    given = inputs(tmp_path)
    before = cache.window_cache_key(**given)

    # Act
    builders.write_track(given["signals"][0], [("chr1", 99, 1.0)])

    # Assert
    assert cache.window_cache_key(**given) != before


@pytest.mark.parametrize(
    "write",
    [
        lambda path: builders.write_flat_track(path, [("chr1", 10, 1.0)]),
        lambda path: builders.write_bigwig(
            path, {"chr1": 600, "chr2": 500}, [("chr1", 10, 1.0)]
        ),
    ],
    ids=["parquet", "bigwig"],
)
def test_window_cache_key_should_notice_a_single_file_touched_in_place(tmp_path, write):
    """Test the key's sensitivity to a single-file signal's modification time.

    Given:
        An input set whose signal is one file, a Parquet table or a
        bigWig, rather than a track directory, which is then given a
        later modification time and nothing else.
    When:
        Keys are taken before and after.
    Then:
        They should differ, a single file having no record whose
        contents could move the key, so its stat has to.
    """

    # Arrange
    given = inputs(tmp_path)
    given["signals"] = [write(str(tmp_path / "s.single"))]
    before = cache.window_cache_key(**given)
    stat = os.stat(given["signals"][0])

    # Act
    os.utime(
        given["signals"][0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000)
    )

    # Assert
    assert cache.window_cache_key(**given) != before


@pytest.mark.parametrize(
    "write",
    [
        lambda path: builders.write_flat_track(path, [("chr1", 10, 1.0)]),
        lambda path: builders.write_bigwig(
            path, {"chr1": 600, "chr2": 500}, [("chr1", 10, 1.0)]
        ),
    ],
    ids=["parquet", "bigwig"],
)
def test_window_cache_key_should_tell_apart_two_single_files_of_one_stat(
    tmp_path, write
):
    """Test that a single-file signal is keyed by its path as well as its stat.

    Given:
        A single-file signal, a Parquet table or a bigWig, and a copy
        of it at another path with the same size and modification time.
    When:
        A key is taken with each as the signal.
    Then:
        The keys should differ, the stat alone not telling the two
        files apart.
    """

    # Arrange
    given = inputs(tmp_path)
    original = write(str(tmp_path / "a.single"))
    copy = shutil.copy2(original, str(tmp_path / "b.single"))
    stat = os.stat(original)
    os.utime(copy, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    # Act
    keys = [
        cache.window_cache_key(**dict(given, signals=[signal]))
        for signal in (original, copy)
    ]

    # Assert
    assert os.stat(copy).st_mtime_ns == stat.st_mtime_ns
    assert keys[0] != keys[1]


def test_window_cache_key_should_notice_a_rewritten_locus_file(tmp_path):
    """Test the key's sensitivity to a locus file's contents.

    Given:
        An input set whose peak file is rewritten in place.
    When:
        Keys are taken before and after.
    Then:
        They should differ, because the loci decide which windows exist
        at all and the path alone would not have moved.
    """

    # Arrange
    given = inputs(tmp_path)
    before = cache.window_cache_key(**given)

    # Act
    builders.write_bed(given["peaks"], [("chr2", 20, 28)])

    # Assert
    assert cache.window_cache_key(**given) != before


@pytest.mark.parametrize("rewritten", ["negatives", "exclusion_lists", "controls"])
def test_window_cache_key_should_notice_another_input_rewritten_in_place(
    tmp_path, rewritten
):
    """Test the key's sensitivity to the contents of every other file input.

    Given:
        An input set carrying a background locus file, an exclusion
        list and a control track, one of which is rewritten in place
        with different contents.
    When:
        Keys are taken before and after.
    Then:
        They should differ, because each decides which windows survive
        or what a control channel holds, and the path alone would not
        have moved -- a key taken over paths would serve the entry
        built from the previous contents.

    The background and exclusion files are rewritten at the same byte
    length, so the key has to have read what is in them rather than
    how big they are.
    """

    # Arrange
    given = inputs(tmp_path)
    given["exclusion_lists"] = [
        builders.write_bed(str(tmp_path / "exclude.bed"), [("chr1", 0, 4)])
    ]
    given["controls"] = [
        builders.write_track(str(tmp_path / "c0.track.parquet"), [("chr1", 20, 1.0)])
    ]
    before = cache.window_cache_key(**given)

    # Act
    if rewritten == "negatives":
        builders.write_bed(given["negatives"], [("chr1", 200, 208)])
    elif rewritten == "exclusion_lists":
        builders.write_bed(given["exclusion_lists"][0], [("chr1", 5, 9)])
    else:
        builders.write_track(given["controls"][0], [("chr1", 21, 2.0), ("chr2", 3, 1.0)])

    # Assert
    assert cache.window_cache_key(**given) != before


def test_window_cache_key_should_notice_the_channel_order(tmp_path):
    """Test that reordering the channels changes the key.

    Given:
        Two tracks, in one order and then the other.
    When:
        Keys are taken for each.
    Then:
        They should differ, because the order is the channel axis and
        an entry grouped in one order describes a different signal read
        in the other.
    """

    # Arrange
    given = inputs(tmp_path)
    second = builders.write_track(str(tmp_path / "s1.track.parquet"), CHANNEL_1)
    forward = dict(given, signals=[given["signals"][0], second])
    reversed_order = dict(given, signals=[second, given["signals"][0]])

    # Act & assert
    assert cache.window_cache_key(**forward) != cache.window_cache_key(**reversed_order)


def test_window_cache_key_should_take_no_argument_that_cannot_change_an_entry():
    """Test what the key deliberately does not depend on.

    Given:
        The key's own parameter list.
    When:
        It is inspected.
    Then:
        It should name none of the batch size, worker count, shuffle,
        seed, negative ratio or reverse-complement flag, because each
        changes what a run draws and none changes what the cache holds.

    Runs differing only in those share one entry, which is the point of
    hashing the inputs rather than the run.
    """

    # Arrange
    taken = set(inspect.signature(cache.window_cache_key).parameters)

    # Act & assert
    assert (
        taken
        & {
            "batch_size",
            "num_workers",
            "shuffle",
            "random_state",
            "negative_ratio",
            "reverse_complement",
            "pin_memory",
        }
        == set()
    )


@pytest.mark.parametrize("label", ["peaks", "negatives", "exclusion_lists"])
def test_window_cache_key_should_read_a_single_path_as_one_file(tmp_path, label):
    """Test that one locus path is one file, never its characters.

    Given:
        A key's inputs, and for one locus argument a single path and a
        one-element list of the same path.
    When:
        Keys are taken for each.
    Then:
        They should be equal, and differ from the key taken without
        the file.
    """

    # Arrange
    given = inputs(tmp_path)
    path = builders.write_bed(str(tmp_path / "regions.bed"), [("chr1", 40, 60)])
    without = dict(given, **{label: None})

    # Act
    single = cache.window_cache_key(**dict(given, **{label: path}))
    listed = cache.window_cache_key(**dict(given, **{label: [path]}))

    # Assert
    assert single == listed
    assert single != cache.window_cache_key(**without)


@pytest.mark.parametrize("label", ["signals", "controls"])
def test_window_cache_key_should_raise_type_error_for_a_single_track(tmp_path, label):
    """Test that a track argument refuses one track by type.

    Given:
        A key's inputs with one track argument given as a bare path.
    When:
        A key is taken.
    Then:
        It should raise `TypeError` naming the argument and saying it
        reads one track per channel, as a build over the same argument
        would, rather than key the path as a one-track list.
    """

    # Arrange
    given = inputs(tmp_path)

    # Act & assert
    with pytest.raises(TypeError, match="one track per channel: `{}`".format(label)):
        cache.window_cache_key(**dict(given, **{label: given["signals"][0]}))


@pytest.mark.parametrize("label", ["signals", "controls"])
def test_window_cache_key_should_take_a_generator_of_tracks_as_its_list(tmp_path, label):
    """Test a track argument that can be walked only once.

    Given:
        A key's inputs with one track argument given as a generator of
        track paths, and as the list of the same paths.
    When:
        A key is taken for each.
    Then:
        They should be equal, as a build reads the two alike.
    """

    # Arrange
    given = inputs(tmp_path)
    paths = given["signals"] * 2

    # Act
    generated = cache.window_cache_key(
        **dict(given, **{label: (path for path in paths)})
    )
    listed = cache.window_cache_key(**dict(given, **{label: paths}))

    # Assert
    assert generated == listed


def test_window_cache_key_should_follow_the_content_of_a_single_exclusion_path(
    tmp_path,
):
    """Test that a lone exclusion list is hashed by what it holds.

    Given:
        An exclusion list given as a single path.
    When:
        A key is taken, the file is rewritten with another region, and
        a key is taken again.
    Then:
        The keys should differ, because an entry built under one
        exclusion list describes other windows than one built under
        another.
    """

    # Arrange
    given = inputs(tmp_path)
    path = builders.write_bed(str(tmp_path / "regions.bed"), [("chr1", 40, 60)])
    before = cache.window_cache_key(**given, exclusion_lists=path)

    # Act
    builders.write_bed(path, [("chr1", 300, 360)])
    after = cache.window_cache_key(**given, exclusion_lists=path)

    # Assert
    assert before != after


def test_window_cache_key_should_key_a_default_exclusion_as_its_bare_path(tmp_path):
    """Test that the default rule over one file keys as the file alone.

    Given:
        One exclusion file, given as a bare path and as an `Exclusion`
        over it under the default rule.
    When:
        Keys are taken for each.
    Then:
        They should be equal, because the two remove the same windows.
    """

    # Arrange
    given = inputs(tmp_path)
    path = builders.write_bed(str(tmp_path / "regions.bed"), [("chr1", 40, 60)])

    # Act
    bare = cache.window_cache_key(**given, exclusion_lists=path)
    rule = cache.window_cache_key(**given, exclusion_lists=Exclusion(path))

    # Assert
    assert bare == rule


@pytest.mark.parametrize(
    "changed",
    [{"bin_width": 50}, {"end_padding": 1}],
    ids=lambda value: next(iter(value)),
)
def test_window_cache_key_should_notice_a_changed_exclusion_rule(tmp_path, changed):
    """Test that an exclusion's rule is part of the key.

    Given:
        One exclusion file under the default rule, and under a bin
        width of 50 or an end padding of 1.
    When:
        Keys are taken for each.
    Then:
        They should differ, because the two rules remove different
        windows from the same regions.
    """

    # Arrange
    given = inputs(tmp_path)
    path = builders.write_bed(str(tmp_path / "regions.bed"), [("chr1", 40, 60)])

    # Act
    default = cache.window_cache_key(**given, exclusion_lists=Exclusion(path))
    other = cache.window_cache_key(**given, exclusion_lists=Exclusion(path, **changed))

    # Assert
    assert default != other


def test_window_cache_key_should_key_a_jitter_by_its_margin_alone(tmp_path):
    """Test that rules sharing a margin share a key.

    Given:
        A ``max_jitter`` of 500, ``Jitter(-500, 499)`` and
        ``Jitter(-500, 500)``, each with a margin of 500.
    When:
        Keys are taken for each.
    Then:
        They should be equal, because the margin decides the windows an
        entry holds and the shifts drawn inside it do not.
    """

    # Arrange
    given = inputs(tmp_path)
    jitters = [500, Jitter(-500, 499), Jitter(-500, 500)]

    # Act
    keys = {cache.window_cache_key(**given, max_jitter=jitter) for jitter in jitters}

    # Assert
    assert len(keys) == 1


def test_window_cache_key_should_notice_a_jitter_with_another_margin(tmp_path):
    """Test that a jitter's margin is part of the key.

    Given:
        A ``max_jitter`` of 500 and ``Jitter(-400, 400)``.
    When:
        Keys are taken for each.
    Then:
        They should differ, because the margins widen the windows by
        different amounts.
    """

    # Arrange
    given = inputs(tmp_path)

    # Act
    wide = cache.window_cache_key(**given, max_jitter=500)
    narrow = cache.window_cache_key(**given, max_jitter=Jitter(-400, 400))

    # Assert
    assert wide != narrow


@pytest.mark.parametrize(
    "label", ["peaks", "negatives", "exclusion_lists", "signals", "controls"]
)
def test_window_cache_key_should_raise_type_error_for_an_input_held_in_memory(
    tmp_path, label
):
    """Test the refusal of an input that is no file.

    Given:
        A key's inputs with one file argument given as a polars frame,
        as a pandas frame, and as a list holding a frame.
    When:
        A key is taken for each.
    Then:
        It should raise `TypeError` naming the argument, rather than
        hash a frame's column names as paths: a frame inside a list as
        no file, saying ``cache_dir=False`` reads it, and a bare frame
        the same way for a locus argument and as no sequence of tracks
        for a track argument.
    """

    # Arrange
    pandas = pytest.importorskip("pandas")
    given = inputs(tmp_path)
    columns = {"chrom": ["chr1"], "start": [8], "end": [16]}
    no_file = "`{}` must be a str.*cache_dir=False".format(label)
    bare = (
        "`{}` must be a sequence".format(label)
        if label in ("signals", "controls")
        else no_file
    )
    held = [
        (polars.DataFrame(columns), bare),
        (pandas.DataFrame(columns), bare),
        ([polars.DataFrame(columns)], no_file),
    ]

    # Act & assert
    for value, message in held:
        with pytest.raises(TypeError, match=message):
            cache.window_cache_key(**dict(given, **{label: value}))


def test_window_cache_key_should_raise_type_error_for_an_exclusion_over_a_frame(
    tmp_path,
):
    """Test the refusal of in-memory regions given through a rule.

    Given:
        A key's inputs with an `Exclusion` over a pandas frame as the
        exclusion lists.
    When:
        A key is taken.
    Then:
        It should raise `TypeError` naming the argument and saying
        ``cache_dir=False`` reads it, as for a bare frame.
    """

    # Arrange
    pandas = pytest.importorskip("pandas")
    given = inputs(tmp_path)
    frame = pandas.DataFrame({"chrom": ["chr1"], "start": [8], "end": [16]})

    # Act & assert
    with pytest.raises(
        TypeError, match="`exclusion_lists` must be a str.*cache_dir=False"
    ):
        cache.window_cache_key(**given, exclusion_lists=Exclusion(frame))


def test_write_window_cache_should_commit_an_entry_the_package_verifies(
    tmp_path, tracks
):
    """Test that an entry is verifiable by the package's own verifier.

    Given:
        A grouped window set written as an entry.
    When:
        The package is asked to verify the entry complete.
    Then:
        It should pass, and the record should carry no row total, list
        every file it wrote with no count, and carry neither of the two
        fields nothing reads, because the verifier accepts exactly
        that shape and a field with no reader drifts from whatever it
        is meant to mirror.

    An absent total is what excuses the absent counts. The record
    itself is read here rather than inferred from the verifier
    accepting it, because `require_complete` also accepts an empty file
    list and a total of zero beside counted files, so a writer emitting
    either would still verify.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)

    # Act
    root = cache.write_window_cache(str(tmp_path), "deadbeef", windows, windows, grouped)

    # Assert
    assert root is not None
    assert quadrat.require_complete(root) == root
    with open(root + ".manifest.json") as handle:
        record = json.load(handle)
    assert "rows" not in record
    assert set(record["files"]) == {
        "peaks.parquet",
        "negatives.parquet",
    } | {
        os.path.join("signal", name + ".npy")
        for name in ("offsets", "pos", "val", "chan")
    }
    assert set(record["files"].values()) == {None}
    # A top-level n_windows would be a second derivation of one count
    # in one record, and from the peak and negative rows -- two here --
    # it disagrees with the one window the arrays hold. The spelling
    # kept is the one the arrays answer for.
    assert "n_windows" not in record
    assert "created" not in record
    assert record["signal_meta"]["n_windows"] == 1


def test_write_window_cache_should_create_a_cache_directory_that_is_not_there(
    tmp_path, tracks
):
    """Test a cache directory several levels below anything that exists.

    Given:
        A directory path whose parents do not exist.
    When:
        An entry is committed there and read back.
    Then:
        It should commit and read, because the directory resolves from
        an environment variable a caller may point anywhere and a first
        run must not have to create it by hand.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    deep = str(tmp_path / "a" / "b" / "c")

    # Act
    root = cache.write_window_cache(deep, "deep", windows, windows, grouped)

    # Assert
    assert root is not None
    assert cache.read_window_cache(deep, "deep") is not None


def test_write_window_cache_should_replace_an_entry_already_at_that_key(
    tmp_path, tracks
):
    """Test committing over an entry that is already there.

    Given:
        An entry committed at a key, and a second entry over a
        different window set at the same key.
    When:
        The second is committed and read back.
    Then:
        The read should answer the second, with no staging or discard
        sibling left beside it, so rebuilding in place is one step for
        every reader.
    """

    # Arrange
    first = window_frame([("chr1", 8, 16)])
    second = window_frame([("chr1", 8, 16), ("chr2", 0, 8)])
    cache.write_window_cache(
        str(tmp_path), "same", first, first, cache.group_track(first, tracks)
    )

    # Act
    cache.write_window_cache(
        str(tmp_path), "same", second, second, cache.group_track(second, tracks)
    )

    # Assert
    peaks, _, signal, _ = cache.read_window_cache(str(tmp_path), "same")
    assert len(peaks) == 2
    assert signal.meta["n_windows"] == 2
    assert sorted(os.listdir(str(tmp_path))) == ["same", "same.manifest.json"]


def test_write_window_cache_should_sweep_a_staging_directory_a_killed_write_left(
    tmp_path, tracks
):
    """Test what a new write does about an interrupted one's staging copy.

    Given:
        A staging sibling of an entry's key, as a write killed before
        its rename leaves.
    When:
        An entry is committed at that key.
    Then:
        It should commit and the sibling should be gone, because an
        entry is the size of its arrays and a cache directory
        accumulates one per failed key -- and the write that leaves
        them swallows its own failure, so nothing reports them.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    stale = str(tmp_path / "swept.staging.deadbeef")
    os.makedirs(stale)

    # Act
    root = cache.write_window_cache(str(tmp_path), "swept", windows, windows, grouped)

    # Assert
    assert root is not None
    assert not os.path.exists(stale)


@pytest.mark.skipif(
    os.geteuid() == 0,
    reason="root is denied nothing by a mode, so the write would succeed",
)
def test_write_window_cache_should_answer_none_when_it_cannot_write(tmp_path, tracks):
    """Test what an unwritable cache directory does to a run.

    Given:
        A cache directory that cannot be written to.
    When:
        An entry is committed.
    Then:
        It should answer ``None`` rather than raise, because a cache
        that cannot be written is a slower run and must not take a
        training job down.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    locked = tmp_path / "locked"
    locked.mkdir()
    os.chmod(str(locked), 0o500)

    # Act
    try:
        answer = cache.write_window_cache(
            str(locked / "under"), "key4", windows, windows, grouped
        )
    finally:
        os.chmod(str(locked), 0o700)

    # Assert
    assert answer is None


def test_write_window_cache_should_leave_no_staging_behind_when_it_fails(
    tmp_path, tracks
):
    """Test that a failed commit leaves the directory clean.

    Given:
        A commit that fails part way through.
    When:
        It returns.
    Then:
        The cache directory should hold no staging sibling, so a run
        that fails repeatedly does not fill the disk with half-written
        entries.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    broken = (grouped[0], grouped[1], grouped[2], grouped[3], object())

    # Act
    answer = cache.write_window_cache(str(tmp_path), "key5", windows, windows, broken)

    # Assert
    assert answer is None
    assert [name for name in os.listdir(str(tmp_path)) if ".staging." in name] == []


@pytest.mark.parametrize("residency", ["memory", "mapped"])
def test_read_window_cache_should_answer_what_was_written(tmp_path, tracks, residency):
    """Test the round trip, which is the whole contract.

    Given:
        An entry written from a grouped window set.
    When:
        It is read back in each residency.
    Then:
        Both window frames should match what was committed, the signal
        cache should be held in the residency asked for, and every
        window's draw should equal the cold build's, so a hit is
        indistinguishable from the build it replaces.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16), ("chr2", 0, 8), ("chr1", 396, 404)])
    grouped = cache.group_track(windows, tracks)
    built = cache.WindowSignalCache.from_arrays(grouped, residency="memory")
    cache.write_window_cache(str(tmp_path), "key0", windows, windows, grouped)

    # Act
    peaks, negatives, signal, control = cache.read_window_cache(
        str(tmp_path), "key0", residency=residency
    )

    # Assert
    assert peaks.to_dicts() == windows.to_dicts()
    assert negatives.to_dicts() == windows.to_dicts()
    assert control is None
    assert (signal.mapped_dir is None) is (residency == "memory")
    assert (signal.n_channels, signal.meta) == (built.n_channels, built.meta)
    for index in range(len(windows)):
        for mirrored in (False, True):
            read = signal.window(index, 0, 8, reverse_complement=mirrored)
            cold = built.window(index, 0, 8, reverse_complement=mirrored)
            assert numpy.array_equal(read.numpy(), cold.numpy()), (index, mirrored)


@settings(FILE_BACKED, max_examples=25)
@given(spans=window_sets, residency=st.sampled_from(["memory", "mapped"]))
def test_read_window_cache_should_answer_what_was_written_for_any_window_set(
    tmp_path_factory, tracks, spans, residency
):
    """Test the persisted round trip over arbitrary window sets.

    Given:
        Any number of windows over one contig, at any spans including
        empty ones, written as an entry and read back in either
        residency.
    When:
        Every window is drawn from the entry read back.
    Then:
        Each draw, and the counts the cache carries, should equal the
        cache made from the same grouped arrays without the disk in
        between, so a hit answers what the cold build would have.
    """

    # Arrange
    root = str(tmp_path_factory.mktemp("round-trip"))
    windows = window_frame([("chr1", min(a, b), max(a, b)) for a, b in spans])
    grouped = cache.group_track(windows, tracks)
    built = cache.WindowSignalCache.from_arrays(grouped, residency="memory")
    cache.write_window_cache(root, "any", windows, windows, grouped)

    # Act
    _, _, signal, _ = cache.read_window_cache(root, "any", residency=residency)

    # Assert
    assert signal.meta == built.meta
    for index, (start, end) in enumerate(zip(windows["sig_start"], windows["sig_end"])):
        length = max(1, int(end) - int(start))
        read = signal.window(index, 0, length).numpy()
        assert numpy.array_equal(read, built.window(index, 0, length).numpy()), index


@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_read_window_cache_should_hold_a_hit_where_a_cold_build_would(
    mocker, tmp_path, tracks, method
):
    """Test the residency a hit takes when none is asked for.

    Given:
        A committed entry, and a start method of ``fork``, ``spawn`` or
        ``forkserver``.
    When:
        The entry is read with no residency asked for, and a cache is
        built cold from the same windows.
    Then:
        Both should be held the same way, in memory or mapped, so a hit
        is indistinguishable downstream from the build it replaces.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    cache.write_window_cache(
        str(tmp_path), "default", windows, windows, cache.group_track(windows, tracks)
    )
    mocker.patch.object(multiprocessing, "get_start_method", return_value=method)

    # Act
    _, _, signal, _ = cache.read_window_cache(str(tmp_path), "default")
    cold = cache.WindowSignalCache.build(windows, tracks)

    # Assert
    assert (signal.mapped_dir is None) == (cold.mapped_dir is None)


def test_read_window_cache_should_answer_the_controls_when_an_entry_carries_them(
    tmp_path, tracks
):
    """Test an entry written with a control set.

    Given:
        An entry carrying both signal and control arrays.
    When:
        It is read back.
    Then:
        Both caches should come back, each reporting its own channel
        count, because a control is grouped over the wider input window
        and is a separate cache rather than more channels of the first.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    signal_arrays = cache.group_track(windows, tracks)
    control_arrays = cache.group_track(windows, tracks[:1])
    cache.write_window_cache(
        str(tmp_path), "key1", windows, windows, signal_arrays, control_arrays
    )

    # Act
    _, _, signal, control = cache.read_window_cache(str(tmp_path), "key1")

    # Assert
    assert (signal.n_channels, control.n_channels) == (2, 1)


def test_read_window_cache_should_answer_the_counts_the_entry_recorded(tmp_path, tracks):
    """Test what an adopted cache knows about itself.

    Given:
        A committed entry.
    When:
        It is read and the signal cache's counts are taken.
    Then:
        They should be the counts the cache that wrote the entry
        carried, because a reader sizing a draw from a hit must not
        have to open an array to do so.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    cache.write_window_cache(str(tmp_path), "counts", windows, windows, grouped)

    # Act
    _, _, signal, _ = cache.read_window_cache(str(tmp_path), "counts")

    # Assert
    assert signal.meta == cache.array_meta(grouped)
    assert signal.meta["n_windows"] == 1


def test_read_window_cache_should_miss_a_directory_that_holds_no_entry(tmp_path):
    """Test the read of a key that was never written.

    Given:
        An empty cache directory.
    When:
        Any key is read.
    Then:
        It should answer ``None``, so a cold cache is a miss rather
        than an error the caller has to catch.
    """

    # Act & assert
    assert cache.read_window_cache(str(tmp_path), "absent") is None


@pytest.mark.parametrize("residency", [None, "memory", "mapped"])
@pytest.mark.parametrize(
    "damage",
    [
        "remove_array",
        "remove_manifest",
        "wrong_cache_version",
        "wrong_key",
        "no_channel_count",
        "unreadable_channel_count",
        "undeclared_controls",
        "garbage_array",
        "halved_array",
        "array_short_by_two_bytes",
        "array_long_by_two_bytes",
        "header_overwritten",
        "no_array_counts",
    ],
)
def test_read_window_cache_should_miss_an_entry_it_cannot_trust(
    tmp_path, tracks, damage, residency
):
    """Test every way an entry is refused rather than read.

    Given:
        A committed entry, damaged one way: an array file removed, the
        record removed, the record claiming another cache version or
        another key, the record omitting its channel count or carrying
        one that is not a count, the record declaring controls whose
        arrays were never written, an array rewritten as garbage or
        truncated, or the record carrying no array counts to check a
        size against.
    When:
        It is read.
    Then:
        It should answer ``None`` in every case, because a stale hit
        would train on the wrong data and say nothing, which is worse
        than rebuilding every time.

    The last seven are the shapes `require_complete` cannot see: it
    verifies the files a record lists and knows nothing about the
    fields an entry adds, nor about what is inside a file it finds, so
    each reaches this function as a record that has passed
    verification, and the read has to turn each into a miss rather
    than an exception. The four array shapes are the latest to surface
    if nothing opens an array before the first draw, which is why the
    read rather than a draw is what is asked here.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    root = cache.write_window_cache(str(tmp_path), "key2", windows, windows, grouped)
    marker = root + ".manifest.json"
    array = os.path.join(root, "signal", "pos.npy")
    if damage == "remove_array":
        os.remove(array)
    elif damage == "garbage_array":
        with open(array, "wb") as handle:
            handle.write(b"not an npy file at all")
    elif damage in ("halved_array", "array_short_by_two_bytes"):
        with open(array, "rb") as handle:
            whole = handle.read()
        keep = len(whole) // 2 if damage == "halved_array" else len(whole) - 2
        with open(array, "wb") as handle:
            handle.write(whole[:keep])
    elif damage == "array_long_by_two_bytes":
        # Longer, not shorter: numpy reads an over-long array without
        # complaint under either mmap mode, so the recorded counts are
        # the only thing that can refuse this one.
        with open(array, "ab") as handle:
            handle.write(b"\x00\x00")
    elif damage == "header_overwritten":
        # The one shape that keeps the file's size, so it reaches the
        # open rather than the size check.
        with open(array, "r+b") as handle:
            handle.write(b"\x93NUMPY" + b"\x00" * 122)
    elif damage == "remove_manifest":
        os.remove(marker)
    else:
        with open(marker) as handle:
            record = json.load(handle)
        if damage == "no_channel_count":
            del record["signal_channels"]
        elif damage == "unreadable_channel_count":
            record["signal_channels"] = "two"
        elif damage == "undeclared_controls":
            record["control_channels"] = 1
        elif damage == "no_array_counts":
            del record["signal_meta"]
        else:
            record["cache_version" if damage == "wrong_cache_version" else "key"] = 99
        with open(marker, "w") as handle:
            json.dump(record, handle)

    # Act & assert
    assert cache.read_window_cache(str(tmp_path), "key2", residency=residency) is None


def test_read_window_cache_should_miss_an_entry_whose_window_table_is_truncated(
    tmp_path, tracks
):
    """Test an entry whose Parquet is present but unreadable.

    Given:
        A committed entry whose peak table has been truncated to
        nothing.
    When:
        It is read.
    Then:
        It should answer ``None``, because the file being listed and
        present is all the record can promise and the read is what
        finds out otherwise.
    """

    # Arrange
    windows = window_frame([("chr1", 8, 16)])
    grouped = cache.group_track(windows, tracks)
    root = cache.write_window_cache(str(tmp_path), "key3", windows, windows, grouped)
    with open(os.path.join(root, "peaks.parquet"), "wb") as handle:
        handle.write(b"not parquet")

    # Act & assert
    assert cache.read_window_cache(str(tmp_path), "key3") is None


def test_read_window_cache_should_miss_a_track_parked_where_an_entry_goes(
    tmp_path, corpus
):
    """Test reading a track as though it were an entry.

    Given:
        A track directory sitting at an entry's key.
    When:
        It is read as an entry.
    Then:
        It should answer nothing, because a track and an entry share a
        schema version and a record shape -- only the fields an entry
        adds tell them apart, and verification alone passes on both.
    """

    # Arrange
    builders.write_track(str(tmp_path / "akey"), [("chr1", 5, 2.0)])

    # Act & assert
    assert cache.read_window_cache(str(tmp_path), "akey") is None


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


def test_window_cache_should_build_once_and_read_the_entry_afterwards(tmp_path, tracks):
    """Test the two paths of the one call for a persisted cache.

    Given:
        An empty cache directory, a key, and a window callable that
        counts its calls.
    When:
        The cache is asked for twice.
    Then:
        The first call should take the windows, commit an entry under
        the key and answer the callable's report, the second should
        answer without calling for the windows and with no report, and
        both should answer the same frames and the same signal at
        every window.
    """

    # Arrange
    peaks = bounded_windows([("chr1", 8, 16)])
    negatives = bounded_windows([("chr2", 0, 8), ("chr1", 396, 404)])
    calls = []

    def windows():
        calls.append(1)
        return peaks, negatives, "built"

    # Act
    built = cache.window_cache("akey", windows, tracks, cache_dir=str(tmp_path))
    read = cache.window_cache("akey", windows, tracks, cache_dir=str(tmp_path))

    # Assert
    assert len(calls) == 1
    assert quadrat.require_complete(str(tmp_path / "akey")) == str(tmp_path / "akey")
    assert (built[4], read[4]) == ("built", None)
    for entry in (built, read):
        assert entry[0].equals(peaks)
        assert entry[1].equals(negatives)
        assert entry[3] is None
    for index in range(3):
        assert torch.equal(built[2].window(index, 0, 8), read[2].window(index, 0, 8))
    assert built[2].window(0, 0, 8)[:, 2:5].tolist() == [
        [1.0, 0.0, 3.0],
        [0.0, 5.0, 0.0],
    ]


def test_window_cache_should_read_back_the_coverage_it_built(tmp_path, deltas):
    """Test a persisted entry over a track of coverage deltas.

    Given:
        An empty cache directory, a key, and one peak window across the
        spans of a coverage track at a scale of a half.
    When:
        The cache is asked for twice.
    Then:
        The build and the entry read back should both answer the spans'
        coverage times the half at every base of the window.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    peaks = bounded_windows([("chr1", 5, 40)])
    negatives = bounded_windows([])
    expected = coverage(SPANS, 5, 40) * 0.5

    def windows():
        return peaks, negatives, "built"

    # Act
    built = cache.window_cache("dkey", windows, [deltas], cache_dir=str(tmp_path))
    read = cache.window_cache("dkey", windows, [deltas], cache_dir=str(tmp_path))

    # Assert
    assert (built[4], read[4]) == ("built", None)
    for entry in (built, read):
        numpy.testing.assert_array_equal(entry[2].window(0, 0, 35)[0].numpy(), expected)


def test_window_cache_should_address_a_negative_by_its_joint_row(tracks):
    """Test that the caches are built over the joined window set.

    Given:
        One peak window, and one negative window on another contig.
    When:
        The cache is built and read at the negative's joint row.
    Then:
        It should answer the signal the tracks hold at the negative.
    """

    # Arrange
    peaks = bounded_windows([("chr1", 8, 16)])
    negatives = bounded_windows([("chr2", 0, 8)])

    # Act
    _, _, signal, _, _ = cache.window_cache(
        None, lambda: (peaks, negatives, None), tracks
    )
    read = signal.window(len(peaks), 0, 8)

    # Assert
    assert read[0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0]
    assert not read[1].any()


@pytest.mark.parametrize("residency", cache.RESIDENCIES)
def test_window_cache_should_group_controls_over_the_input_window(
    tmp_path, tracks, residency
):
    """Test which bounds each of the two caches is built between.

    Given:
        A window whose input bounds reach four bases past its output
        bounds, over tracks with a row inside the wider span only, and
        the same tracks given as controls.
    When:
        The cache is built, and read back from its entry, in either
        residency.
    Then:
        The control cache should hold the row over the input window,
        at its offset from the input start, and the signal cache
        should hold nothing over the output window.
    """

    # Arrange
    peaks = bounded_windows([("chr1", 13, 21)])
    negatives = bounded_windows([])

    # Act
    entries = [
        cache.window_cache(
            "ckey",
            lambda: (peaks, negatives, None),
            tracks,
            controls=tracks,
            cache_dir=str(tmp_path),
            residency=residency,
        )
        for _ in range(2)
    ]

    # Assert
    for _, _, signal, control, _ in entries:
        assert not signal.window(0, 0, 8).any()
        assert control.n_channels == 2
        assert control.window(0, 0, 16)[0].tolist() == [0.0, 1.0, 0.0, 3.0] + [0.0] * 12
        assert control.window(0, 0, 16)[1].tolist() == [0.0, 0.0, 5.0] + [0.0] * 13


def test_window_cache_should_neither_read_nor_write_when_the_key_is_none(
    tmp_path, tracks, monkeypatch
):
    """Test the path that persists nothing.

    Given:
        A default cache directory that does not exist, and no key.
    When:
        The cache is asked for twice.
    Then:
        The windows should be taken both times, the caches should
        read the tracks, and no directory should have been made.
    """

    # Arrange
    root = tmp_path / "untouched"
    monkeypatch.setenv("QUADRAT_CACHE_DIR", str(root))
    peaks = bounded_windows([("chr1", 8, 16)])
    calls = []

    def windows():
        calls.append(1)
        return peaks, bounded_windows([]), None

    # Act
    first = cache.window_cache(None, windows, tracks, residency="memory")
    cache.window_cache(None, windows, tracks, residency="memory")

    # Assert
    assert len(calls) == 2
    assert first[2].window(0, 0, 8)[0].tolist() == [
        0.0,
        0.0,
        1.0,
        0.0,
        3.0,
        0.0,
        0.0,
        0.0,
    ]
    assert not root.exists()


def test_window_cache_should_use_the_default_directory_when_none_is_named(
    tmp_path, tracks, monkeypatch
):
    """Test where an entry goes when the caller names no directory.

    Given:
        A default cache directory named through the environment.
    When:
        The cache is asked for with a key and no directory.
    Then:
        The entry should verify complete under the default directory.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_CACHE_DIR", str(tmp_path / "default"))
    peaks = bounded_windows([("chr1", 8, 16)])

    # Act
    cache.window_cache("dkey", lambda: (peaks, bounded_windows([]), None), tracks)

    # Assert
    root = os.path.join(cache.default_cache_dir(), "dkey")
    assert quadrat.require_complete(root) == root


def test_window_cache_should_answer_the_build_when_the_entry_cannot_be_written(
    tmp_path, tracks
):
    """Test a cache directory nothing can be committed to.

    Given:
        A cache directory whose path runs through a regular file.
    When:
        The cache is asked for.
    Then:
        It should answer the caches it built, reading the tracks,
        because an unwritable cache is a slower run and not an error.
    """

    # Arrange
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    peaks = bounded_windows([("chr1", 8, 16)])

    # Act
    _, _, signal, control, _ = cache.window_cache(
        "wkey",
        lambda: (peaks, bounded_windows([]), None),
        tracks,
        cache_dir=str(blocker / "entries"),
    )

    # Assert
    assert control is None
    assert signal.window(0, 0, 8)[1].tolist() == [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
    assert blocker.read_text() == "not a directory"


def test_window_cache_should_raise_value_error_for_an_unknown_residency(
    tmp_path, tracks
):
    """Test the refusal of a residency that is no residency.

    Given:
        A residency outside the legal domain, a key, and a window
        callable that counts its calls.
    When:
        The cache is asked for.
    Then:
        It should raise `ValueError` naming the argument, before the
        windows are taken or anything is written.
    """

    # Arrange
    calls = []

    def windows():
        calls.append(1)
        return bounded_windows([("chr1", 8, 16)]), bounded_windows([]), None

    # Act & assert
    with pytest.raises(ValueError, match="residency must be one of"):
        cache.window_cache(
            "rkey", windows, tracks, cache_dir=str(tmp_path), residency="disk"
        )
    assert calls == []
    assert os.listdir(str(tmp_path)) == []


def test_window_cache_should_raise_type_error_when_the_factory_is_not_callable(
    tmp_path, tracks
):
    """Test the refusal of window frames given where their factory belongs.

    Given:
        An entry already written under a key, and the window frame pair
        itself given in place of the callable that returns it.
    When:
        The cache is asked for under that key.
    Then:
        It should raise `TypeError` naming the factory, although the
        entry would have answered without calling it.
    """

    # Arrange
    pair = (bounded_windows([("chr1", 8, 16)]), bounded_windows([]))
    cache.window_cache("fkey", lambda: pair + (None,), tracks, cache_dir=str(tmp_path))

    # Act & assert
    with pytest.raises(TypeError, match="windows_factory .* callable; got tuple"):
        cache.window_cache("fkey", pair, tracks, cache_dir=str(tmp_path))


def test_window_cache_should_group_the_signal_over_the_bound_columns_given(tracks):
    """Test that the signal bounds are the caller's to name.

    Given:
        A window whose input bounds reach four bases past its output
        bounds, over tracks with a row inside the wider span only.
    When:
        The cache is built over the default bounds and over the input
        bounds.
    Then:
        The first signal cache should hold nothing and the second the
        row at its offset from the input start.
    """

    # Arrange
    peaks = bounded_windows([("chr1", 13, 21)])

    def windows():
        return peaks, bounded_windows([]), None

    # Act
    narrow = cache.window_cache(None, windows, tracks, residency="memory")[2]
    wide = cache.window_cache(
        None,
        windows,
        tracks,
        residency="memory",
        bound_columns=("in_start", "in_end"),
    )[2]

    # Assert
    assert not narrow.window(0, 0, 8).any()
    assert wide.window(0, 0, 16)[0].tolist() == [0.0, 1.0, 0.0, 3.0] + [0.0] * 12


def test_window_cache_should_make_its_scratch_directory_where_it_is_told(
    tmp_path, tracks
):
    """Test that a mapped build without an entry honours ``scratch_dir``.

    Given:
        No key, the mapped residency, and a scratch directory named.
    When:
        The cache is built with controls.
    Then:
        Both caches should be mapped from directories inside the one
        named.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    peaks = bounded_windows([("chr1", 8, 16)])

    # Act
    _, _, signal, control, _ = cache.window_cache(
        None,
        lambda: (peaks, bounded_windows([]), None),
        tracks,
        controls=tracks,
        residency="mapped",
        scratch_dir=str(scratch),
    )

    # Assert
    for built in (signal, control):
        assert os.path.dirname(built.mapped_dir) == str(scratch)


def test_window_cache_should_load_a_memory_build_once_from_its_entry(
    tmp_path, tracks, mocker
):
    """Test that a build held in memory loads its arrays once, from the entry it wrote.

    Given:
        An empty cache directory, a key, and the in-memory residency.
    When:
        The cache is built, and then asked for again.
    Then:
        The build should load each of its four arrays into memory once,
        from the entry, and answer them in memory; and a hit on the
        entry should read the same signal.
    """

    # Arrange
    loads = mocker.spy(numpy, "load")
    peaks = bounded_windows([("chr1", 8, 16)])

    def windows():
        return peaks, bounded_windows([]), None

    # Act
    built = cache.window_cache(
        "mkey", windows, tracks, cache_dir=str(tmp_path), residency="memory"
    )
    loaded_on_build = [
        call.args[0]
        for call in loads.call_args_list
        if call.kwargs.get("mmap_mode") is None
    ]
    hit = cache.window_cache(
        "mkey", windows, tracks, cache_dir=str(tmp_path), residency="memory"
    )

    # Assert
    assert sorted(os.path.basename(path) for path in loaded_on_build) == sorted(
        name + ".npy" for name in ("offsets", "pos", "val", "chan")
    )
    assert all(
        os.path.dirname(path) == os.path.join(str(tmp_path), "mkey", "signal")
        for path in loaded_on_build
    )
    assert built[2].mapped_dir is None
    assert torch.equal(built[2].window(0, 0, 8), hit[2].window(0, 0, 8))


def test_window_cache_should_map_a_mapped_build_from_its_entry(tmp_path, tracks):
    """Test where a mapped build's arrays live once its entry is written.

    Given:
        An empty cache directory, a key, and the mapped residency.
    When:
        The cache is built.
    Then:
        The signal cache should be mapped from the committed entry, as
        a hit would be, rather than from a scratch copy.
    """

    # Arrange
    peaks = bounded_windows([("chr1", 8, 16)])

    # Act
    signal = cache.window_cache(
        "pkey",
        lambda: (peaks, bounded_windows([]), None),
        tracks,
        cache_dir=str(tmp_path),
        residency="mapped",
    )[2]

    # Assert
    assert signal.mapped_dir == os.path.join(str(tmp_path), "pkey", "signal")


@pytest.mark.parametrize("path", ["build", "hit", "unkeyed"])
def test_window_cache_should_map_caches_over_half_the_memory_budget_under_fork(
    tmp_path, tracks, mocker, path
):
    """Test the residency ``None`` resolves to for caches the budget cannot hold.

    Given:
        Workers that start by ``fork``, one rank, and a memory budget
        of one byte, less than twice any cache.
    When:
        The caches are built with a key, read back from their entry, or
        built with no key, with no residency named.
    Then:
        Both caches should be mapped.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")

    # Act
    caches = residency_built(tmp_path, tracks, path, memory_budget=1)

    # Assert
    assert all(built.mapped_dir is not None for built in caches)


@pytest.mark.parametrize("path", ["build", "hit", "unkeyed"])
def test_window_cache_should_hold_caches_within_half_the_memory_budget_under_fork(
    tmp_path, tracks, mocker, path
):
    """Test the residency ``None`` resolves to for caches the budget holds.

    Given:
        Workers that start by ``fork``, one rank, and a memory budget
        of 1 TiB.
    When:
        The caches are built with a key, read back from their entry, or
        built with no key, with no residency named.
    Then:
        Both caches should be held in memory and draw what mapped
        caches draw; an entry they were read from should keep its
        arrays, and a scratch directory they were grouped into should
        be gone.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")
    mapped = residency_built(tmp_path / "mapped", tracks, "build", residency="mapped")

    # Act
    caches = residency_built(tmp_path, tracks, path, memory_budget=2**40)

    # Assert
    assert all(built.mapped_dir is None for built in caches)
    for held, reference in zip(caches, mapped):
        for index in range(2):
            assert torch.equal(held.window(index, 0, 8), reference.window(index, 0, 8))
    if path == "unkeyed":
        assert list((tmp_path / "scratch").iterdir()) == []
    else:
        for kind in ("signal", "control"):
            assert sorted(os.listdir(tmp_path / "entries" / "rkey" / kind)) == sorted(
                name + ".npy" for name in ("offsets", "pos", "val", "chan")
            )


def test_window_cache_should_map_no_scratch_array_to_hold_caches_in_memory(
    tmp_path, tracks, mocker
):
    """Test that deciding to hold caches in memory maps none of their scratch files.

    Given:
        Workers that start by ``fork``, one rank, a memory budget of
        1 TiB, and no key.
    When:
        The caches are built.
    Then:
        No array should be memory-mapped, so each scratch file is freed
        as it is loaded, and the scratch directory should be left
        empty.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")
    loads = mocker.spy(numpy, "load")

    # Act
    caches = residency_built(tmp_path, tracks, "unkeyed", memory_budget=2**40)

    # Assert
    assert all(built.mapped_dir is None for built in caches)
    assert [call for call in loads.call_args_list if call.kwargs.get("mmap_mode")] == []
    assert list((tmp_path / "scratch").iterdir()) == []


def test_window_cache_should_leave_no_scratch_when_holding_caches_in_memory_fails(
    tmp_path, tracks, mocker
):
    """Test an unkeyed build held in memory whose load fails partway.

    Given:
        Workers that start by ``fork``, one rank, a memory budget of
        1 TiB, no key, and the fifth array's load into memory refused
        with `OSError`, so the control's load fails after the signal's.
    When:
        The caches are built.
    Then:
        It should raise the `OSError`, and leave the scratch directory
        empty.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")
    load = numpy.load
    calls = []

    def refused(path, *args, **kwargs):
        if kwargs.get("mmap_mode") is None:
            calls.append(path)
            if len(calls) == 5:
                raise OSError("refused")
        return load(path, *args, **kwargs)

    mocker.patch.object(numpy, "load", side_effect=refused)

    # Act & assert
    with pytest.raises(OSError, match="refused"):
        residency_built(tmp_path, tracks, "unkeyed", memory_budget=2**40)
    assert list((tmp_path / "scratch").iterdir()) == []


@pytest.mark.parametrize("over, held", [(0, True), (1, False)])
def test_window_cache_should_hold_caches_up_to_exactly_half_the_memory_budget(
    tmp_path, tracks, mocker, over, held
):
    """Test the edge of the share caches may take and still be held.

    Given:
        Workers that start by ``fork``, one rank, and a memory budget
        of exactly twice the two caches' bytes, or one byte less.
    When:
        The caches are read back from their entry with no residency
        named.
    Then:
        Caches of exactly half the budget should be held in memory, and
        caches of more than half mapped.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")
    sized = residency_built(tmp_path, tracks, "build", residency="mapped")
    nbytes = sum(built.nbytes() for built in sized)

    # Act
    caches = residency_built(tmp_path, tracks, "hit", memory_budget=2 * nbytes - over)

    # Assert
    assert all((built.mapped_dir is None) == held for built in caches)


@pytest.mark.parametrize(
    "method, world_size", [("fork", 2), ("spawn", 1), ("forkserver", 1)]
)
def test_window_cache_should_map_caches_the_budget_holds_where_memory_cannot_help(
    tmp_path, tracks, mocker, method, world_size
):
    """Test the two cases ``None`` maps whatever the budget.

    Given:
        A memory budget of 1 TiB, and either two ranks under ``fork``
        or one rank whose workers start by ``spawn`` or
        ``forkserver``.
    When:
        The caches are built with no residency named.
    Then:
        Both should be mapped.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value=method)

    # Act
    caches = residency_built(
        tmp_path, tracks, "build", memory_budget=2**40, world_size=world_size
    )

    # Assert
    assert all(built.mapped_dir is not None for built in caches)


@pytest.mark.parametrize("path", ["build", "hit", "unkeyed"])
@pytest.mark.parametrize(
    "residency, memory_budget, world_size, held",
    [("memory", 1, 1, True), ("memory", 2**40, 2, True), ("mapped", 2**40, 1, False)],
)
def test_window_cache_should_hold_caches_where_a_named_residency_says(
    tmp_path, tracks, mocker, residency, memory_budget, world_size, held, path
):
    """Test that a named residency wins over the budget.

    Given:
        Workers that start by ``fork``, and the in-memory residency
        named with a budget of one byte or for two ranks, or the mapped
        one with a budget of 1 TiB.
    When:
        The caches are built with a key, read back from their entry, or
        built with no key.
    Then:
        Both should be held where the residency named says.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value="fork")

    # Act
    caches = residency_built(
        tmp_path,
        tracks,
        path,
        residency=residency,
        memory_budget=memory_budget,
        world_size=world_size,
    )

    # Assert
    assert all((built.mapped_dir is None) == held for built in caches)


@pytest.mark.parametrize(
    "method, world_size, memory_budget, residency, line",
    [
        (
            "fork",
            1,
            2**40,
            None,
            r"Holding in memory the window caches: [\d,]+ bytes is within 50% "
            r"of the 1024\.00 GiB budget",
        ),
        (
            "fork",
            1,
            1,
            None,
            r"Mapping the window caches: [\d,]+ bytes is over 50% of the 1 byte "
            r"budget",
        ),
        ("fork", 3, 2**40, None, r"Mapping the window caches: 3 ranks train at once"),
        ("spawn", 1, 2**40, None, r"Mapping the window caches: workers start by spawn"),
        (
            "fork",
            1,
            2**40,
            "mapped",
            r"Mapping the window caches: as residency asks",
        ),
    ],
)
@pytest.mark.parametrize("path", ["build", "hit"])
def test_window_cache_should_report_where_it_holds_the_caches_when_verbose(
    tmp_path,
    tracks,
    mocker,
    capsys,
    method,
    world_size,
    memory_budget,
    residency,
    line,
    path,
):
    """Test the report of where the caches are held and why.

    Given:
        Caches the budget holds or cannot, under ``fork`` or
        ``spawn``, for one rank or three, with or without a residency
        named.
    When:
        They are built, or read back from their entry, with
        ``verbose`` on.
    Then:
        It should print where they are held and the reason, on the
        build and the hit alike.
    """

    # Arrange
    mocker.patch.object(multiprocessing, "get_start_method", return_value=method)
    given = dict(memory_budget=memory_budget, world_size=world_size, verbose=True)
    if residency is not None:
        given["residency"] = residency

    # Act
    residency_built(tmp_path, tracks, path, **given)

    # Assert
    assert re.search(line, capsys.readouterr().out)


@pytest.mark.parametrize("world_size, error", [(1.5, TypeError), (0, ValueError)])
def test_window_cache_should_refuse_a_world_size_that_is_not_one_on_a_hit(
    tmp_path, tracks, world_size, error
):
    """Test a refused rank count where the entry is already persisted.

    Given:
        An entry already persisted under a key.
    When:
        It is asked for with a ``world_size`` that is not an integer,
        or is below one.
    Then:
        It should raise `TypeError` or `ValueError` naming
        ``world_size``.
    """

    # Arrange
    residency_built(tmp_path, tracks, "build")

    # Act & assert
    with pytest.raises(error, match="world_size"):
        residency_built(tmp_path, tracks, "hit", world_size=world_size)


@pytest.mark.parametrize("budget", [None, 1])
def test_window_cache_should_write_the_pinned_entry_for_a_mix_of_every_channel_kind(
    mixed, tmp_path, budget
):
    """Test the bytes an entry holds against the digests it is pinned to.

    Given:
        A channel of counts, one recording positions twice, one of
        coverage deltas and a bigWig, given as signals and, reversed,
        as controls, over overlapping windows of two widths, and the
        default budget or one of a byte, too small for any contig.
    When:
        The entry is built.
    Then:
        Every array file under ``signal`` and ``control``, and the
        entry's record, should hash to its pinned digest, and the entry
        should hold its two window tables and two array directories and
        nothing else.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    # Act
    cache.window_cache(
        "pinned",
        lambda: (peaks, negatives, None),
        tracks,
        controls=tracks[::-1],
        cache_dir=str(tmp_path),
        memory_budget=budget,
    )

    # Assert
    assert entry_digests(tmp_path / "pinned") == PINNED_ENTRY_DIGESTS
    assert sorted(path.name for path in (tmp_path / "pinned").iterdir()) == [
        "control",
        "negatives.parquet",
        "peaks.parquet",
        "signal",
    ]


def test_window_cache_should_build_within_a_budget_when_nothing_is_persisted(
    mixed, tmp_path
):
    """Test a build that persists nothing, within a small budget.

    Given:
        No key, a memory budget of one byte, the mapped residency and a
        named scratch directory.
    When:
        The cache is built with controls.
    Then:
        Its caches should draw what a keyed build's draw, and the
        scratch directory should hold only the two caches' arrays.
    """

    # Arrange
    tracks, joint = mixed
    peaks, negatives = mixed_windows()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Act
    _, _, signal, control, _ = cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        controls=tracks[::-1],
        residency="mapped",
        scratch_dir=str(scratch),
        memory_budget=1,
    )
    _, _, keyed_signal, keyed_control, _ = cache.window_cache(
        "keyed",
        lambda: (peaks, negatives, None),
        tracks,
        controls=tracks[::-1],
        cache_dir=str(tmp_path / "entries"),
    )

    # Assert
    for index in range(len(joint)):
        assert torch.equal(
            signal.window(index, 0, 160), keyed_signal.window(index, 0, 160)
        )
        assert torch.equal(
            control.window(index, 0, 174), keyed_control.window(index, 0, 174)
        )
    assert sorted(os.listdir(scratch)) == sorted(
        os.path.basename(held.mapped_dir) for held in (signal, control)
    )
    for held in (signal, control):
        assert sorted(os.listdir(held.mapped_dir)) == sorted(
            name + ".npy" for name in ("offsets", "pos", "val", "chan")
        )


def test_window_cache_should_report_how_a_build_was_split_when_verbose(
    mixed, tmp_path, capsys
):
    """Test the report of a build, and the silence of a hit.

    Given:
        A key, an empty cache directory, controls, and ``verbose`` on.
    When:
        The cache is built, and then asked for again.
    Then:
        The build should print a line for the signals and one for the
        controls, and the hit should print neither.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    def ask():
        cache.window_cache(
            "verbose",
            lambda: (peaks, negatives, None),
            tracks,
            controls=tracks[::-1],
            cache_dir=str(tmp_path),
            verbose=True,
        )
        return capsys.readouterr().out

    # Act
    built = ask()
    hit = ask()

    # Assert
    assert set(reported(built)) == {"signal", "control"}
    assert "Grouped" not in hit


def test_window_cache_should_report_how_it_split_a_build_within_a_budget_of_one_byte(
    mixed, tmp_path, capsys
):
    """Test the figures a build reports.

    Given:
        A channel of each kind, no key, and a memory budget of one byte.
    When:
        The cache is built with ``verbose`` on.
    Then:
        It should report a grouping budget of one byte, one bigWig channel read
        at a time in one group, runs flushed at and blocks sized to one
        site, more than one of each, and spilled bytes.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
        memory_budget=1,
    )

    # Assert
    report = reported(capsys.readouterr().out)["signal"]
    assert report["budget"] == "1 byte"
    assert (report["channels_at_once"], report["channel_groups"]) == (1, 1)
    assert (report["run_sites"], report["block_sites"]) == (1, 1)
    assert report["runs"] > 1
    assert report["blocks"] > 1
    assert report["spilled"] > 0


def test_window_cache_should_report_half_of_the_memory_budget_as_its_default(
    mixed, tmp_path, capsys, machine
):
    """Test the budget a build sizes itself to when it is given none.

    Given:
        A machine of 4 cores and 64 GiB whose cgroup allows 8 GiB, and
        no budget.
    When:
        The cache is built with ``verbose`` on.
    Then:
        It should report half of what `quadrat.pileup.plan.memory_budget`
        reads there.
    """

    # Arrange
    machine(4, 64 * 2**30, cgroup=8 * 2**30)
    tracks, _ = mixed
    peaks, negatives = mixed_windows()
    expected = "{:.2f} GiB".format(plan.memory_budget() / 2 / 2**30)

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
    )

    # Assert
    assert reported(capsys.readouterr().out)["signal"]["budget"] == expected


def test_window_cache_should_report_two_gib_as_its_default_where_no_memory_can_be_read(
    mixed, tmp_path, capsys, machine
):
    """Test the budget a build sizes itself to where the memory is unknown.

    Given:
        A machine whose physical memory cannot be read and which has no
        allocation, and no budget.
    When:
        The cache is built with ``verbose`` on.
    Then:
        It should report half of 4 GiB.
    """

    # Arrange
    machine(4, None)
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
    )

    # Assert
    assert reported(capsys.readouterr().out)["signal"]["budget"] == "2.00 GiB"


@given(budget=st.integers(1, 4 * 2**30), cores=st.integers(1, 16))
@example(budget=1, cores=16)
@example(budget=4 * 2**30, cores=16)
@example(budget=4 * 2**30, cores=2)
@settings(
    max_examples=15,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
def test_window_cache_should_size_a_build_as_group_track_states_for_any_budget(
    many_bigwigs, tmp_path, capsys, machine, budget, cores
):
    """Test the sizes a build reports against the rules `group_track` states.

    Given:
        33 bigWig channels, any budget up to 4 GiB, and a machine of any
        number of cores up to sixteen.
    When:
        The cache is built with ``verbose`` on, within a memory budget
        of twice that budget, so its grouping is sized to the budget.
    Then:
        The report should give as many channels read at once as half the
        budget holds of one read's buffers -- a chunk of
        `quadrat.stores.BIGWIG_CHUNK_BYTES`, its mask of a quarter of
        that, and figwig's 64 MiB -- up to eight and the cores, and at
        least one; runs flushed at half of what those reads leave, or of
        a quarter of the budget where they leave less, at 42 bytes a
        site; and blocks sized to the whole budget at that rate; each at
        least one site.
    """

    # Arrange
    machine(cores, 64 * 2**30)
    bigwigs, _ = many_bigwigs
    peaks = bounded_windows([(chrom, 0, 60) for chrom in TWO_CONTIGS])
    read = stores.BIGWIG_CHUNK_BYTES * 5 // 4 + (64 << 20)
    at_once = max(1, min(len(bigwigs), 8, cores, budget // (2 * read)))

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, bounded_windows([]), None),
        bigwigs,
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
        memory_budget=2 * budget,
    )

    # Assert
    report = reported(capsys.readouterr().out)["signal"]
    assert report["channels_at_once"] == at_once
    assert report["run_sites"] == max(
        1, max(budget - at_once * read, budget // 4) // (2 * 42)
    )
    assert report["block_sites"] == max(1, budget // 42)


def test_window_cache_should_leave_the_bigwig_reads_out_of_a_report_with_no_bigwig(
    mixed, tmp_path, capsys
):
    """Test the report of a build with no bigWig channel.

    Given:
        The channels of ``mixed`` other than its bigWig, its last.
    When:
        The cache is built with ``verbose`` on.
    Then:
        Its report should say nothing of bigWig channels.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks[:3],
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
    )

    # Assert
    printed = capsys.readouterr().out
    assert "Grouped the signal channels" in printed
    assert "bigWig" not in printed
    assert reported(printed)["signal"]["channels_at_once"] is None


@pytest.mark.parametrize("budget, error", [(2.5, TypeError), (0, ValueError)])
def test_window_cache_should_refuse_a_memory_budget_that_is_not_one_on_a_hit(
    mixed, tmp_path, budget, error
):
    """Test a refused memory budget where the entry is already persisted.

    Given:
        An entry already persisted under a key.
    When:
        It is asked for with a memory budget that is not an integer, or
        is below one.
    Then:
        It should raise `TypeError` or `ValueError` as it does on a
        build, though nothing would be grouped.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()
    cache.window_cache(
        "hit", lambda: (peaks, negatives, None), tracks, cache_dir=str(tmp_path)
    )

    # Act & assert
    with pytest.raises(error, match="memory_budget"):
        cache.window_cache(
            "hit",
            lambda: (peaks, negatives, None),
            tracks,
            cache_dir=str(tmp_path),
            memory_budget=budget,
        )


def test_window_cache_should_raise_and_leave_nothing_when_a_track_cannot_be_read(
    tmp_path,
):
    """Test a build whose grouping fails on a track, with a key.

    Given:
        Two bigWig signals, the second with its data block zeroed, a key
        and an empty cache directory.
    When:
        The cache is asked for over a window on the block.
    Then:
        It should raise `ValueError` naming the file, and leave the
        cache directory with no entry and nothing staged.
    """

    # Arrange
    root = tmp_path / "bigwigs"
    root.mkdir()
    bigwigs = builders.write_bigwigs_with_an_unreadable_block(root, TWO_CONTIGS, 2)
    entries = tmp_path / "entries"
    peaks = bounded_windows([("chr1", 4, 16)])

    # Act & assert
    with pytest.raises(ValueError, match=r"t1\.bw"):
        cache.window_cache(
            "broken",
            lambda: (peaks, bounded_windows([]), None),
            bigwigs,
            cache_dir=str(entries),
        )
    assert not entries.exists() or list(entries.iterdir()) == []


def test_window_cache_should_raise_before_staging_when_a_control_cannot_be_found(
    mixed, tmp_path
):
    """Test a build with a key whose control is missing.

    Given:
        The channels of ``mixed`` as signals, a control path at which
        nothing exists, a key and an empty cache directory.
    When:
        The cache is asked for.
    Then:
        It should raise `FileNotFoundError` before anything is grouped or
        staged, so no cache directory is even made.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()
    missing = str(tmp_path / "missing.bw")

    # Act & assert
    with pytest.raises(FileNotFoundError):
        cache.window_cache(
            "missing",
            lambda: (peaks, negatives, None),
            tracks,
            controls=[missing],
            cache_dir=str(tmp_path / "entries"),
        )
    assert not (tmp_path / "entries").exists()


@pytest.mark.parametrize("integer", [numpy.int16, numpy.int64, numpy.uint64])
def test_window_cache_should_size_a_numpy_integer_memory_budget_as_the_int_it_holds(
    mixed, tmp_path, capsys, integer
):
    """Test a memory budget given as a numpy integer.

    Given:
        A memory budget of 20,000 bytes as a ``numpy.int16``, ``numpy.int64`` or
        ``numpy.uint64``, and the same budget as a plain `int`.
    When:
        The cache is built mapped within each, with ``verbose`` on.
    Then:
        Both should write the same arrays and report the same split.
    """

    # Arrange
    tracks, _ = mixed
    peaks, negatives = mixed_windows()

    def build(budget):
        built = cache.window_cache(
            None,
            lambda: (peaks, negatives, None),
            tracks,
            residency="mapped",
            scratch_dir=str(tmp_path),
            verbose=True,
            memory_budget=budget,
        )[2]
        return built, capsys.readouterr().out

    # Act
    (from_numpy, numpy_report), (from_plain, plain_report) = (
        build(integer(20000)),
        build(20000),
    )

    # Assert
    for name in ("offsets", "pos", "val", "chan"):
        assert (pathlib.Path(from_numpy.mapped_dir) / (name + ".npy")).read_bytes() == (
            pathlib.Path(from_plain.mapped_dir) / (name + ".npy")
        ).read_bytes()
    assert numpy_report == plain_report
    assert reported(plain_report)["signal"]["runs"] > 1


def test_window_cache_should_read_more_bigwigs_than_one_group_in_several_groups(
    many_bigwigs, tmp_path, capsys
):
    """Test that a build of many bigWig channels reads them in more than one group.

    Given:
        33 bigWig channels.
    When:
        A cache is built over them with ``verbose`` on.
    Then:
        Its report should count more than one group.
    """

    # Arrange
    bigwigs, _ = many_bigwigs
    peaks = bounded_windows(
        [(chrom, start, start + 60) for chrom in TWO_CONTIGS for start in (0, 37)]
    )

    # Act
    cache.window_cache(
        None,
        lambda: (peaks, bounded_windows([]), None),
        bigwigs,
        residency="mapped",
        scratch_dir=str(tmp_path),
        verbose=True,
    )

    # Assert
    assert reported(capsys.readouterr().out)["signal"]["channel_groups"] > 1


@pytest.mark.parametrize(
    "failing",
    [(os, "posix_fallocate"), (polars.DataFrame, "write_parquet")],
    ids=["arrays", "tables"],
)
def test_window_cache_should_build_in_scratch_when_the_entry_cannot_be_written(
    mixed, tmp_path, mocker, failing
):
    """Test a keyed build whose staged entry fails partway through being written.

    Given:
        A key, the mapped residency, and a disk that refuses either the
        arrays' blocks, as a full one does, or the window tables.
    When:
        The cache is built with controls.
    Then:
        It should answer caches that draw what a build that persists
        nothing draws, and leave the cache directory with no entry and
        nothing staged.
    """

    # Arrange
    tracks, joint = mixed
    peaks, negatives = mixed_windows()
    expected = cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        controls=tracks[::-1],
        residency="mapped",
        scratch_dir=str(tmp_path),
    )
    # Only the first write is refused, the staged entry's; the scratch
    # directory the build falls back to is another disk, so every write
    # after it is the real one -- where the platform has one: where it
    # has no `os.posix_fallocate`, the stand-in reserves nothing.
    target, name = failing
    original = getattr(target, name, None)
    refusals = [OSError(errno.ENOSPC, "No space left on device")]

    def refuse_once(*args, **kwargs):
        if refusals:
            raise refusals.pop()
        if original is not None:
            return original(*args, **kwargs)
        return None

    mocker.patch.object(target, name, refuse_once, create=True)
    entries = tmp_path / "entries"

    # Act
    built = cache.window_cache(
        "refused",
        lambda: (peaks, negatives, None),
        tracks,
        controls=tracks[::-1],
        cache_dir=str(entries),
        residency="mapped",
        scratch_dir=str(tmp_path),
    )

    # Assert
    for index in range(len(joint)):
        assert torch.equal(
            built[2].window(index, 0, 160), expected[2].window(index, 0, 160)
        )
        assert torch.equal(
            built[3].window(index, 0, 174), expected[3].window(index, 0, 174)
        )
    assert list(entries.iterdir()) == []
    for held in built[2:4]:
        assert os.path.dirname(held.mapped_dir) == str(tmp_path)


def test_window_cache_should_build_in_scratch_when_the_entry_cannot_take_its_spill(
    mixed, tmp_path, mocker
):
    """Test a keyed build whose first pass cannot write its spill into the staged entry.

    Given:
        A key, the mapped residency, and a disk that refuses, once, the
        first file of the spill a grouping makes inside the staged entry.
    When:
        The cache is built.
    Then:
        It should answer a cache drawing what a build that persists
        nothing draws, in the scratch directory given, and leave the
        cache directory with no entry and nothing staged.
    """

    # Arrange
    tracks, joint = mixed
    peaks, negatives = mixed_windows()
    expected = cache.window_cache(
        None,
        lambda: (peaks, negatives, None),
        tracks,
        residency="mapped",
        scratch_dir=str(tmp_path),
    )
    entries = tmp_path / "entries"
    real_open = open
    refused = []

    def full_disk_open(path, mode="r", *args, **kwargs):
        if (
            not refused
            and "w" in mode
            and str(entries) in os.fspath(path)
            and ".spill-" in os.fspath(path)
        ):
            refused.append(path)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_open(path, mode, *args, **kwargs)

    mocker.patch.object(builtins, "open", side_effect=full_disk_open)

    # Act
    built = cache.window_cache(
        "refused",
        lambda: (peaks, negatives, None),
        tracks,
        cache_dir=str(entries),
        residency="mapped",
        scratch_dir=str(tmp_path),
    )

    # Assert
    assert refused
    for index in range(len(joint)):
        assert torch.equal(
            built[2].window(index, 0, 160), expected[2].window(index, 0, 160)
        )
    assert os.path.dirname(built[2].mapped_dir) == str(tmp_path)
    assert list(entries.iterdir()) == []
