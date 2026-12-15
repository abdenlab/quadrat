"""Tests for reading a window's signal straight from its sources.

`TestSourceWindows` pins the reader. Over alignments piled up by
region: how far a region reaches, how many regions one query holds and
what moves the reader's key; its draws against pysam's own reading of
the same records and, byte for byte, against the window cache of a
pileup, under any aggregate; its totals against
`quadrat.cache.window_group_sums`; and its subsets. Over tracks of
counts, tracks of coverage deltas, bigWigs and a mix of them: its draws
against the window cache of the same sources and its totals against
`quadrat.cache.source_totals`, to the bit; and the key a source held in
memory refuses it. `TestFilledWindows` pins the store: opening,
resuming and refusing one; answering what its reader answers, totals
included; serving filled windows without the alignments, the tracks or
the bigWigs they were read from; mending what a crash leaves; reading a
store it cannot write or lock; releasing its file; and one store filled
by several processes at once. A crash, and a store recording other
counts, are set up through the store's files, whose layout
`FilledWindows` states. What `quadrat.managed.EngineRegions` refuses of
an alignment is pinned in ``tests/test_managed.py``, and the loader's
own use of the readers in ``tests/test_loader.py``. The wait for the
engine's pileup slot is set up by holding it through the private
`quadrat._engine.exclusive_pileup`, there being no public route to hold
it, as ``tests/test_reference.py`` does.

Ordered foundational to derived, the reader before the store built
over it, so ``pytest -x`` stops at the most fundamental failure.
"""

import dataclasses
import errno
import gc
import glob
import json
import multiprocessing
import os
import shutil
import stat
import threading
import time

import numpy
import pytest
import torch
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from quadrat import (
    Aggregate,
    _engine,
    cache,
    dynamic,
    managed,
    pileup_alignments,
    sources,
)
from tests import (
    FILE_BACKED,
    TWO_CONTIGS,
    WORKER_TIMEOUT,
    builders,
    oracle_depth,
    oracle_pileup,
    strand_channels,
    window_frame,
)
from tests.test_sources import OWN_SITES, OwnSource, own_dense

#: The template-length ceiling every midpoint aggregate here is given,
#: above every fragment `builders.write_mixed_pairs` writes.
CEILING = 400

#: Any aggregate a per-window read accepts, drawn as the pysam test
#: draws one: every position rule, flag filter, quality floor, template
#: band, shift and scale, a midpoint unstranded and under a
#: template-length ceiling, and shifts on the point rules alone.
AGGREGATES = st.builds(
    lambda position, exclude, require, min_mapq, template, shifts, unstranded, scale: (
        Aggregate(
            exclude_flags=sum(exclude) | 0x4,
            require_flags=require,
            min_mapq=min_mapq,
            min_template_length=template[0],
            max_template_length=(
                CEILING
                if position == "midpoint" and template[1] is None
                else template[1]
            ),
            position=position,
            start_shift=shifts[0] if position in ("five_prime", "three_prime") else 0,
            end_shift=shifts[1] if position in ("five_prime", "three_prime") else 0,
            unstranded=unstranded or position == "midpoint",
            scale_factor=scale,
        )
    ),
    st.sampled_from(["five_prime", "three_prime", "midpoint", "span"]),
    st.sets(st.sampled_from([0x100, 0x200, 0x400, 0x800, 0x10])),
    st.sampled_from([0, 0x1, 0x40, 0x80]),
    st.sampled_from([0, 5, 20, 60]),
    st.sampled_from([(0, CEILING), (1, None), (0, 120), (50, 150)]),
    st.tuples(st.integers(-5, 5), st.integers(-5, 5)),
    st.booleans(),
    st.sampled_from([1.0, 1 / 3, -2.5]),
)

#: The width of every window in `WINDOWS`.
WIDTH = 240

#: Windows over both contigs of `TWO_CONTIGS`, some at a contig's edge.
WINDOWS = (
    ("chr1", 0, 240),
    ("chr1", 180, 420),
    ("chr1", 500, 740),
    ("chr1", 760, 1000),
    ("chr2", 0, 240),
    ("chr2", 260, 500),
)


#: The kinds of file `write_signal_files` writes, as the channels of
#: each reader the source-agnostic tests read through: one of each kind
#: alone, and several at once.
SOURCE_KINDS = {
    "counts": ("counts",),
    "coverage": ("coverage",),
    "bigwig": ("bigwig",),
    "mixed": ("counts", "bigwig", "coverage", "counts"),
}


def write_signal_files(root):
    """Write one file of each kind a source reads, over `TWO_CONTIGS`, and return them by kind.

    ``"counts"`` is a track of counts in thirds, every fourth position
    recorded twice; ``"coverage"`` a track of coverage deltas of
    overlapping spans, at a scale of a half; ``"bigwig"`` a bigWig of
    runs of quarters. Every value is drawn from a fixed seed, so every
    root holds the same values.
    """

    os.makedirs(root, exist_ok=True)
    rng = numpy.random.default_rng(40)
    counts = [
        (chrom, pos, value / 3)
        for chrom, pos, value in builders.scattered_rows(TWO_CONTIGS, 40)
    ]
    counts = counts + [(chrom, pos, value + 1.0) for chrom, pos, value in counts[::4]]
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
    return {
        "counts": builders.write_track(str(root / "c.track.parquet"), counts),
        "coverage": builders.write_track(
            str(root / "d.track.parquet"), deltas, signal="coverage_deltas", scale=0.5
        ),
        "bigwig": builders.write_bigwig(str(root / "b.bw"), TWO_CONTIGS, runs),
    }


@pytest.fixture(scope="module")
def signal_files(tmp_path_factory):
    """`write_signal_files` written once for the module."""

    return write_signal_files(tmp_path_factory.mktemp("dynamic-signal"))


@pytest.fixture(scope="module")
def pairs(corpus_factory, pysam):
    """An indexed reference over `TWO_CONTIGS` and `builders.write_mixed_pairs` on it."""

    pytest.importorskip("polars_bio")
    corpus = corpus_factory("dynamic-pairs", TWO_CONTIGS, index_fasta=True)
    corpus.bams = [builders.write_mixed_pairs(corpus.path("mixed.bam"), TWO_CONTIGS)]
    return corpus


def windows_over(prepared, windows=WINDOWS):
    """Return a `SourceWindows` over prepared sources and ``(chrom, start, end)`` windows."""

    return dynamic.SourceWindows(
        prepared,
        [chrom for chrom, _, _ in windows],
        [start for _, start, _ in windows],
        [end for _, _, end in windows],
    )


def file_sources(paths):
    """Return the source of each track or bigWig in ``paths``, a bigWig told by its name."""

    return [
        sources.BigWigSource(path) if path.endswith(".bw") else sources.TrackSource(path)
        for path in paths
    ]


def reader_over(channels, sequences, windows=WINDOWS):
    """Return a `SourceWindows` over `Alignments` channels, each piled up by region."""

    return windows_over(
        [
            dataclasses.replace(channel, rasterize="regions").prepare(sequences)
            for channel in channels
        ],
        windows,
    )


def store_over(channels, sequences, directory, windows=WINDOWS):
    """Return a `FilledWindows` over ``windows``, opened under ``directory``."""

    return dynamic.FilledWindows.open(
        reader_over(channels, sequences, windows), str(directory)
    )


def oracle_rows(corpus, aggregate, pysam):
    """Return what pysam implies each channel holds, per contig, as `strand_channels` does."""

    oracle = oracle_depth if aggregate.position == "span" else oracle_pileup
    return strand_channels(oracle, corpus.bams, corpus.chrom_sizes, pysam, aggregate)


def pile_up_cache(corpus, aggregate, root, windows=WINDOWS):
    """Return the window cache over ``windows`` built from a pileup of the corpus."""

    tracks = pileup_alignments(corpus.bams, corpus.fasta, str(root), aggregate=aggregate)
    return cache.WindowSignalCache.build(
        window_frame(windows), tracks, residency="memory"
    )


def fill_every_window(store):
    """Read every window of a store once, at a jitter of 0, and return how many."""

    for index in range(store.n_windows):
        store.window(index, 0, WIDTH)
    return store.n_windows


class TestSourceWindows:
    """Tests of `quadrat.dynamic.SourceWindows`."""

    def test___init___should_raise_when_its_windows_differ_in_length(self, pairs):
        """Test that windows given as arrays of different lengths are refused.

        Given:
            Two contigs, two starts and one end.
        When:
            A `SourceWindows` is built over them.
        Then:
            It should raise `ValueError` naming `SourceWindows` and the
            counts.
        """

        # Act & assert
        with pytest.raises(
            ValueError, match="SourceWindows takes one contig, start and end per window"
        ):
            dynamic.SourceWindows(
                [
                    managed.Alignments(pairs.bams, rasterize="regions").prepare(
                        pairs.fasta
                    )
                ],
                ["chr1", "chr1"],
                [0, 100],
                [100],
            )

    @pytest.mark.parametrize(
        "change",
        [
            lambda pairs: reader_over(
                [managed.Alignments(pairs.bams, Aggregate(unstranded=True))], pairs.fasta
            ),
            lambda pairs: reader_over(
                [managed.Alignments(pairs.bams)], pairs.fasta, WINDOWS[:-1]
            ),
            lambda pairs: reader_over(
                [managed.Alignments(pairs.bams)],
                pairs.fasta,
                [(chrom, start, end - 1) for chrom, start, end in WINDOWS],
            ),
        ],
        ids=["aggregate", "windows", "bounds"],
    )
    def test_key_should_move_with_what_decides_a_store(self, pairs, change):
        """Test what the store key covers.

        Given:
            A reader over one channel and six windows.
        When:
            Its key is taken, again from a reader of the same, and from one
            with the aggregate, the windows or a window's bounds changed.
        Then:
            Each change should give another key, and no change the same.
        """

        # Arrange
        readers = [
            reader_over([managed.Alignments(pairs.bams)], pairs.fasta),
            reader_over([managed.Alignments(pairs.bams)], pairs.fasta),
            change(pairs),
        ]

        # Act
        keys = [reader.key() for reader in readers]

        # Assert
        assert keys[0] == keys[1]
        assert keys[2] != keys[0]

    @pytest.mark.parametrize(
        "scale", [1.0, 1 / 3, -2.5], ids=["whole", "third", "negative"]
    )
    def test_read_should_total_as_window_group_sums_totals_the_tracks(
        self, pairs, tmp_path, scale
    ):
        """Test per-window totals read per window against the tracks' totals, to the bit.

        Given:
            A stranded channel of counts and an unstranded one of coverage,
            grouped as two and one, at a whole, a fractional or a negative
            scale, and the tracks a pileup of each writes.
        When:
            The windows are totalled per group by
            `quadrat.cache.pooled_totals` from a `SourceWindows` read and
            from its totals, and by `quadrat.cache.window_group_sums`
            over the tracks.
        Then:
            All three should be equal, tensor for tensor.
        """

        # Arrange
        split = Aggregate(unstranded=False, scale_factor=scale)
        pooled = Aggregate(position="span", unstranded=True, scale_factor=scale)
        tracks = [
            *pileup_alignments(
                pairs.bams, pairs.fasta, str(tmp_path / "s"), aggregate=split
            ),
            *pileup_alignments(
                pairs.bams, pairs.fasta, str(tmp_path / "p"), aggregate=pooled
            ),
        ]
        expected = cache.window_group_sums(window_frame(WINDOWS), tracks, [2, 1])
        channels = [
            managed.Alignments(pairs.bams, split),
            managed.Alignments(pairs.bams, pooled),
        ]
        reader = reader_over(channels, pairs.fasta)
        rows = range(len(WINDOWS))

        # Act
        read = cache.pooled_totals(
            numpy.stack([totals for _, totals in reader.read(rows)]),
            reader.source.sources,
            [2, 1],
        )
        totalled = cache.pooled_totals(
            reader.totals(rows), reader.source.sources, [2, 1]
        )

        # Assert
        assert torch.equal(read, expected)
        assert torch.equal(totalled, expected)

    def test_read_should_read_no_more_than_256_regions_a_query(
        self, corpus_factory, mocker
    ):
        """Test that a read of many windows is split into queries of bounded size.

        Given:
            A channel over 600 windows 3 kb apart, no two close enough to
            merge into one region, so 600 regions: more than the 256 a
            query holds.
        When:
            Every window is read, with `pileup_sql` spied on.
        Then:
            It should take more than one query, none holding more than 256
            regions across its tables, and every window's region should be
            in one of them.
        """

        # Arrange
        corpus = corpus_factory(
            "dynamic-share",
            {"chr1": 2_000_000},
            n_bams=1,
            index_fasta=True,
            reads=(("a", "chr1", 100, "20M", 0),),
        )
        windows = [("chr1", 5000 + 3000 * i, 5240 + 3000 * i) for i in range(600)]
        reader = reader_over([managed.Alignments(corpus.bams)], corpus.fasta, windows)
        spy = mocker.spy(managed, "pileup_sql")

        # Act
        reader.read(range(len(windows)))

        # Assert
        counts = [
            sum(len(spans) for spans in call.kwargs["regions"].values())
            for call in spy.call_args_list
        ]
        assert spy.call_count > 1
        assert max(counts) <= 256
        assert sum(counts) == len(windows)

    @settings(FILE_BACKED, max_examples=80)
    @given(
        position=st.sampled_from(["five_prime", "three_prime", "midpoint", "span"]),
        exclude=st.sets(st.sampled_from([0x100, 0x200, 0x400, 0x800, 0x10])),
        require=st.sampled_from([0, 0x1, 0x40, 0x80]),
        min_mapq=st.sampled_from([0, 5, 20, 60]),
        template=st.sampled_from([(0, CEILING), (1, None), (0, 120), (50, 150)]),
        shifts=st.tuples(st.integers(-5, 5), st.integers(-5, 5)),
        unstranded=st.booleans(),
        scale=st.sampled_from([1.0, 1 / 3, -2.5]),
        window=st.sampled_from(WINDOWS),
        jitter=st.integers(0, 40),
        length=st.integers(1, 200),
        mirrored=st.booleans(),
    )
    def test_window_should_agree_with_pysam_under_any_aggregate(
        self,
        pairs,
        pysam,
        position,
        exclude,
        require,
        min_mapq,
        template,
        shifts,
        unstranded,
        scale,
        window,
        jitter,
        length,
        mirrored,
    ):
        """Test a per-window read against pysam's reading of every record.

        Given:
            Pairs and unpaired records of seeded flags, qualities and
            fragment lengths, any combination of the filter's clauses, a
            position rule, shifts for the 5' and 3' rules, either strand
            layout but under the midpoint rule, a whole, fractional or
            negative scale, and any window, jitter, length and orientation
            inside a contig.
        When:
            The window is read through a `SourceWindows`.
        Then:
            It should equal, at every base, what pysam implies for the same
            records on each channel's strand, scaled, flipped and with the
            two strands swapped for a mirrored read.
        """

        # Arrange
        point = position in ("five_prime", "three_prime")
        midpoint = position == "midpoint"
        aggregate = Aggregate(
            exclude_flags=sum(exclude) | 0x4,
            require_flags=require,
            min_mapq=min_mapq,
            min_template_length=template[0],
            max_template_length=CEILING
            if midpoint and template[1] is None
            else template[1],
            position=position,
            start_shift=shifts[0] if point else 0,
            end_shift=shifts[1] if point else 0,
            unstranded=unstranded or midpoint,
            scale_factor=scale,
        )
        chrom, start, end = window
        length = min(length, end - start - jitter) if end - start > jitter else 1
        jitter = min(jitter, end - start - length)
        rows = oracle_rows(pairs, aggregate, pysam)
        expected = numpy.stack(
            [row[chrom][start + jitter : start + jitter + length] for row in rows]
        ).astype(numpy.float32)
        perm = None if aggregate.unstranded else numpy.array([1, 0])
        if mirrored:
            expected = expected[:, ::-1] if perm is None else expected[perm][:, ::-1]
        reader = reader_over(
            [managed.Alignments(pairs.bams, aggregate)], pairs.fasta, [window]
        )

        # Act
        actual = reader.window(0, jitter, length, reverse_complement=mirrored, perm=perm)

        # Assert
        numpy.testing.assert_array_equal(actual.numpy(), expected)

    @settings(FILE_BACKED, max_examples=15)
    @given(aggregate=AGGREGATES)
    @example(aggregate=Aggregate(unstranded=False, scale_factor=-0.5))
    @example(
        aggregate=Aggregate(
            position="three_prime", start_shift=3, end_shift=-2, scale_factor=-2.5
        )
    )
    @example(
        aggregate=Aggregate(
            position="midpoint", max_template_length=CEILING, scale_factor=1 / 3
        )
    )
    @example(aggregate=Aggregate(position="span", unstranded=False, scale_factor=-1 / 3))
    def test_window_should_read_what_the_pileup_cache_reads_byte_for_byte(
        self, pairs, tmp_path_factory, aggregate
    ):
        """Test a per-window read against the window cache of the pileup.

        Given:
            Pairs and unpaired records, any aggregate the readers accept,
            at any position rule, filter, shift and scale, and the window
            cache built over a set of windows from the tracks a pileup of
            the records writes.
        When:
            Every window is read through a `SourceWindows` over the
            same windows at several jitters, plain and mirrored.
        Then:
            Each read should hold the same bytes as the cache's read of
            the same draw, a position holding nothing being +0.0 in both.
        """

        # Arrange
        tracks = pileup_alignments(
            pairs.bams,
            pairs.fasta,
            str(tmp_path_factory.mktemp("piled")),
            aggregate=aggregate,
        )
        # A strand no record reaches writes no file, which the window
        # cache's build cannot read.
        assume(all(glob.glob(os.path.join(track, "*.parquet")) for track in tracks))
        expected = cache.WindowSignalCache.build(
            window_frame(WINDOWS), tracks, residency="memory"
        )
        reader = reader_over([managed.Alignments(pairs.bams, aggregate)], pairs.fasta)
        perm = None if aggregate.unstranded else numpy.array([1, 0])
        draws = [
            (index, jitter, mirrored)
            for index in range(len(WINDOWS))
            for jitter in (0, 17, 40)
            for mirrored in (False, True)
        ]

        # Act
        actual = [
            reader.window(index, jitter, 200, mirrored, perm if mirrored else None)
            for index, jitter, mirrored in draws
        ]

        # Assert
        for (index, jitter, mirrored), read in zip(draws, actual):
            want = expected.window(
                index, jitter, 200, mirrored, perm if mirrored else None
            )
            assert read.numpy().tobytes() == want.numpy().tobytes()

    @pytest.mark.parametrize("kinds", SOURCE_KINDS.values(), ids=SOURCE_KINDS.keys())
    def test_window_should_read_what_the_window_cache_reads_of_any_source(
        self, signal_files, kinds
    ):
        """Test a per-window read of tracks and bigWigs against their window cache.

        Given:
            A track of counts, a track of coverage deltas, a bigWig, or
            several of them as the channels of one reader, and the window
            cache built over a set of windows from the same files.
        When:
            Every window is read through a `SourceWindows` over the
            files' sources at several jitters, plain and mirrored.
        Then:
            Each read should hold the same bytes as the cache's read of
            the same draw.
        """

        # Arrange
        paths = [signal_files[kind] for kind in kinds]
        expected = cache.WindowSignalCache.build(
            window_frame(WINDOWS), paths, residency="memory"
        )
        reader = windows_over(file_sources(paths))
        draws = [
            (index, jitter, mirrored)
            for index in range(len(WINDOWS))
            for jitter in (0, 17, 40)
            for mirrored in (False, True)
        ]

        # Act
        actual = [
            reader.window(index, jitter, 200, mirrored)
            for index, jitter, mirrored in draws
        ]

        # Assert
        assert reader.n_channels == len(kinds)
        assert all(read.any() for read in actual)
        for (index, jitter, mirrored), read in zip(draws, actual):
            want = expected.window(index, jitter, 200, mirrored)
            assert read.numpy().tobytes() == want.numpy().tobytes()

    def test_window_should_read_what_the_window_cache_reads_of_a_callers_own_source(
        self,
    ):
        """Test a per-window read of a caller's own source against its window cache.

        Given:
            A caller's own source of two channels, answering sites from a
            mapping in memory and defining nothing but its channels and its
            read, and windows on two contigs and on one it holds nothing
            on, one of them overlapping another.
        When:
            The windows are grouped into a window cache, and read one by
            one through a reader of the source itself.
        Then:
            Every window should read as the same bytes from both, and as
            the dense array the mapping implies.
        """

        # Arrange
        source = OwnSource(OWN_SITES, 2)
        windows = [("chr1", 0, 20), ("chr1", 8, 30), ("chr2", 0, 22), ("chr3", 0, 20)]
        widths = [end - start for _, start, end in windows]
        reader = dynamic.SourceWindows(
            [source],
            [chrom for chrom, _, _ in windows],
            [start for _, start, _ in windows],
            [end for _, _, end in windows],
        )

        # Act
        cached = cache.WindowSignalCache.from_arrays(
            cache.group_track(window_frame(windows), [source])
        )
        grouped = [
            cached.window(index, 0, width).numpy() for index, width in enumerate(widths)
        ]
        drawn = [
            reader.window(index, 0, width).numpy() for index, width in enumerate(widths)
        ]

        # Assert
        assert cached.n_channels == reader.n_channels == 2
        for (chrom, start, end), from_cache, from_source in zip(windows, grouped, drawn):
            assert from_cache.dtype == from_source.dtype == numpy.float32
            assert from_cache.tobytes() == from_source.tobytes()
            numpy.testing.assert_array_equal(from_source, own_dense(start, end, chrom))

    @pytest.mark.parametrize("kinds", SOURCE_KINDS.values(), ids=SOURCE_KINDS.keys())
    def test_totals_should_total_as_source_totals_totals_any_source(
        self, signal_files, kinds
    ):
        """Test a reader's totals of tracks and bigWigs against `source_totals`, to the bit.

        Given:
            A track of counts in thirds, a track of coverage deltas, a
            bigWig, or several of them as the channels of one reader.
        When:
            Every window is totalled by a `SourceWindows` over the files'
            sources, through its totals and through a read, the windows
            asked for out of order.
        Then:
            Both should hold the bytes `quadrat.cache.source_totals`
            answers for the same windows of the same sources.
        """

        # Arrange
        paths = [signal_files[kind] for kind in kinds]
        rows = [3, 5, 0, 4, 1, 2]
        expected = cache.source_totals(window_frame(WINDOWS), file_sources(paths))[rows]
        reader = windows_over(file_sources(paths))

        # Act
        totalled = reader.totals(rows)
        read = numpy.stack([totals for _, totals in reader.read(rows)])

        # Assert
        assert totalled.dtype == numpy.float64
        assert totalled.tobytes() == expected.tobytes()
        assert read.tobytes() == expected.tobytes()

    def test_key_should_raise_for_a_source_with_no_key(self):
        """Test that a reader over a source held in memory has no key.

        Given:
            A reader over a `TrackSource` of an in-memory frame, which has
            no key.
        When:
            The reader's key is taken.
        Then:
            It should raise `TypeError`, as the source does.
        """

        # Arrange
        frame = builders.track_rows_frame([("chr1", 5, 1.0)])
        reader = windows_over([sources.TrackSource(frame)])

        # Act & assert
        with pytest.raises(TypeError, match="has no key"):
            reader.key()

    def test_window_should_read_spliced_coverage_as_the_pileup_does(
        self, spliced_corpus, tmp_path
    ):
        """Test spliced coverage read per window against the pileup's cache.

        Given:
            Records that skip reference, piled up under ``"span"`` with
            ``spliced``, stranded, and the window cache over windows that
            cross their skipped runs.
        When:
            Each window is read through a `SourceWindows`.
        Then:
            It should hold the same bytes as the cache's read, the skipped
            runs left uncovered.
        """

        # Arrange
        aggregate = Aggregate(position="span", spliced=True, unstranded=False)
        windows = [("chr1", 0, 700), ("chr1", 700, 1400), ("chr1", 1400, 2100)]
        expected = pile_up_cache(spliced_corpus, aggregate, tmp_path / "piled", windows)
        reader = reader_over(
            [managed.Alignments(spliced_corpus.bams, aggregate)],
            spliced_corpus.fasta,
            windows,
        )

        # Act
        actual = [reader.window(index, 0, 700) for index in range(len(windows))]

        # Assert
        for index, read in enumerate(actual):
            assert (
                read.numpy().tobytes()
                == expected.window(index, 0, 700).numpy().tobytes()
            )

    def test_window_should_raise_for_a_skipping_record_under_an_unspliced_span(
        self,
        spliced_corpus,
    ):
        """Test that an unspliced span refuses a record it reaches that skips reference.

        Given:
            A window over records that skip reference, read under
            ``"span"`` without ``spliced``.
        When:
            The window is read.
        Then:
            It should raise `ValueError` naming ``spliced``, as a pileup of
            the same records refuses them.
        """

        # Arrange
        reader = reader_over(
            [managed.Alignments(spliced_corpus.bams, Aggregate(position="span"))],
            spliced_corpus.fasta,
            [("chr1", 0, 700)],
        )

        # Act & assert
        with pytest.raises(ValueError, match="spliced"):
            reader.window(0, 0, 700)

    def test_window_should_read_zeros_on_a_contig_the_header_lacks(
        self,
        corpus_factory,
    ):
        """Test a window on a contig an alignment's header does not name.

        Given:
            An alignment whose header names only ``chr1``, and a window on
            ``chr2``.
        When:
            The window is read.
        Then:
            It should read as zeros, as a pileup leaves that contig empty.
        """

        # Arrange
        corpus = corpus_factory(
            "dynamic-header",
            TWO_CONTIGS,
            n_bams=1,
            header_contigs={"chr1": 1000, "chr2": 500},
        )
        header = builders.alignment_header({"chr1": 1000})
        only_chr1 = builders.write_bam(
            corpus.path("only.bam"),
            [builders.aligned_read(header, "r", "chr1", 10)],
            header,
        )
        reader = reader_over(
            [managed.Alignments(only_chr1)], corpus.fasta, [("chr2", 0, 240)]
        )

        # Act
        actual = reader.window(0, 0, 240)

        # Assert
        assert not actual.any()

    def test_window_should_pool_an_alignments_paths_into_its_channels(self, pairs):
        """Test that several paths of one channel add into the same rows.

        Given:
            One channel holding the same alignment twice.
        When:
            A window is read.
        Then:
            It should read twice what the channel of the alignment alone
            reads.
        """

        # Arrange
        once = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)
        twice = reader_over([managed.Alignments(pairs.bams * 2)], pairs.fasta)

        # Act
        actual = twice.window(2, 0, 240)

        # Assert
        assert torch.equal(actual, once.window(2, 0, 240) * 2)

    def test_window_should_lay_channels_out_in_order_with_strands_paired(self, pairs):
        """Test the channel layout over several channels.

        Given:
            An unstranded channel and a stranded one.
        When:
            A window is read through one reader over both, and through a
            reader over each alone.
        Then:
            The first row should be the unstranded channel's and the next
            two the stranded one's, ``+`` then ``-``.
        """

        # Arrange
        pooled = managed.Alignments(pairs.bams, Aggregate(unstranded=True))
        split = managed.Alignments(pairs.bams, Aggregate(unstranded=False))
        both = reader_over([pooled, split], pairs.fasta)

        # Act
        actual = both.window(0, 0, 240)

        # Assert
        assert both.n_channels == 3
        assert torch.equal(
            actual[:1], reader_over([pooled], pairs.fasta).window(0, 0, 240)
        )
        assert torch.equal(
            actual[1:], reader_over([split], pairs.fasta).window(0, 0, 240)
        )

    @pytest.mark.parametrize("index", [-1, len(WINDOWS)])
    def test_window_should_raise_for_an_index_outside_its_windows(self, pairs, index):
        """Test that an index outside the reader's windows is refused.

        Given:
            A reader over six windows.
        When:
            A window is read at a negative index, or one past the last.
        Then:
            It should raise `IndexError`.
        """

        # Arrange
        reader = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)

        # Act & assert
        with pytest.raises(IndexError):
            reader.window(index, 0, 10)

    def test_window_should_raise_for_a_perm_that_is_no_permutation(self, pairs):
        """Test that a channel permutation is checked.

        Given:
            A reader of two channels.
        When:
            A window is read with a permutation repeating a channel.
        Then:
            It should raise `ValueError` naming the permutation.
        """

        # Arrange
        reader = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)

        # Act & assert
        with pytest.raises(ValueError, match="permutation"):
            reader.window(0, 0, 10, reverse_complement=True, perm=[0, 0])

    def test_window_should_wait_for_a_pileup_slot_another_thread_holds(self, pairs):
        """Test that a read waits for the engine rather than refusing.

        Given:
            A reader, and another thread holding the process's pileup slot
            for a moment.
        When:
            A window is read on a third thread while the slot is held, and
            the slot is then released.
        Then:
            The read should still be running while the slot is held, and
            finish once it is released, answering what it answers when
            nothing holds it.
        """

        # Arrange
        reader = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)
        expected = reader.window(3, 0, WIDTH)
        held, release = threading.Event(), threading.Event()
        actual = []

        def hold():
            with _engine.exclusive_pileup():
                held.set()
                release.wait(WORKER_TIMEOUT)

        holder = threading.Thread(target=hold)
        holder.start()
        assert held.wait(WORKER_TIMEOUT)
        read = threading.Thread(target=lambda: actual.append(reader.window(3, 0, WIDTH)))

        # Act
        read.start()
        read.join(0.5)
        waited = read.is_alive()
        release.set()
        read.join(WORKER_TIMEOUT)

        # Assert
        holder.join(WORKER_TIMEOUT)
        assert waited
        assert torch.equal(actual[0], expected)

    def test_subset_should_read_the_windows_it_names_from_the_same_sources(self, pairs):
        """Test a subset of a reader.

        Given:
            A reader over six windows.
        When:
            A subset naming two of them in reverse order is read.
        Then:
            Its windows should be those two, in that order, read from the
            reader's own sources.
        """

        # Arrange
        reader = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)

        # Act
        picked = reader.subset([4, 1])

        # Assert
        assert picked.n_windows == 2
        assert picked.source is reader.source
        assert torch.equal(picked.window(0, 0, 240), reader.window(4, 0, 240))
        assert torch.equal(picked.window(1, 0, 240), reader.window(1, 0, 240))

    @pytest.mark.parametrize(
        ("rows", "error"),
        [([-1], IndexError), ([len(WINDOWS)], IndexError), ([1.5], TypeError)],
    )
    def test_subset_should_refuse_a_row_outside_its_windows(self, pairs, rows, error):
        """Test that a subset's rows are checked as a window index is.

        Given:
            A reader over six windows.
        When:
            A subset is asked for a negative row, one past the last, or a
            fraction.
        Then:
            It should raise `IndexError`, or `TypeError` for the fraction.
        """

        # Arrange
        reader = reader_over([managed.Alignments(pairs.bams)], pairs.fasta)

        # Act & assert
        with pytest.raises(error):
            reader.subset(rows)

    def test_totals_should_answer_no_row_for_no_window(self, signal_files):
        """Test totalling no window at all.

        Given:
            A reader over a source of each kind.
        When:
            No window is totalled.
        Then:
            It should answer no row and a column per channel, as reading no
            window answers no entry.
        """

        # Arrange
        reader = windows_over(file_sources(signal_files.values()))

        # Act
        totals = reader.totals([])

        # Assert
        assert totals.shape == (0, reader.n_channels)
        assert reader.read([]) == []
        assert reader.read_sites([]) == []


class TestFilledWindows:
    """Tests of `quadrat.dynamic.FilledWindows`."""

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
            dynamic.FilledWindows.open(reader, str(tmp_path / "stores"))
        assert not (tmp_path / "stores").exists()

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
            A staging sibling of a store's key two hours old, and one just
            made.
        When:
            The store is opened.
        Then:
            The old one should be gone and the new one kept.
        """

        # Arrange
        channels = [managed.Alignments(pairs.bams)]
        key = reader_over(channels, pairs.fasta).key()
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
        reopened = dynamic.FilledWindows(store.reader, store.root)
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
        store = dynamic.FilledWindows.open(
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
        reopened = dynamic.FilledWindows(store.reader, store.root)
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
        reopened = dynamic.FilledWindows(store.reader, store.root)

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
        reopened = dynamic.FilledWindows(store.reader, store.root)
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
            dynamic.fcntl, "flock", side_effect=OSError(errno.ENOLCK, "no locks")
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
        stray = dynamic.FilledWindows(
            reader_over(channels, pairs.fasta, WINDOWS[:2]), store.root
        )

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
        stray = dynamic.FilledWindows(
            reader_over(channels, pairs.fasta, shifted), store.root
        )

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
