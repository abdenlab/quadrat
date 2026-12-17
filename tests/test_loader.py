"""Tests for the training loader and for fetching in bulk.

`build_training_loader` wires every other component together, so what
is pinned here is what only the wiring can get wrong: the filters that
decide how many loci there are, which size every draw of every epoch;
the refusals of inputs that would otherwise train on nothing; that a
persisted entry answers the batches a cold build answers; and that the
emitted stream does not depend on how many workers draw it or on
whether they survive between epochs.

The stream does not depend on what holds the signal or on when it is
read either, and that is pinned byte for byte: alignments piled up
whole or read by region, the tracks piled up from them, a bigWig of
those tracks and a source of the caller's own, each under every choice
of ``cache``, are compared with one loader over tracks read into an
warmed cache.

The golden batch digests hash the tensors a loader emits over a corpus
built from index arithmetic alone. `GOLDEN_BATCHES` was recorded from
upstream cherimoya's own `PeakGenerator` at 5729b57 over the same
corpus, and `GOLDEN_BATCHES_BEFORE_92` pins the batches earlier runs
drew. Both are literal values and are never to be regenerated from
this package to make a test pass.

`RechunkedLoader`, `auto_fetch_size` and `sample_nbytes` are pinned on
the two contracts that make fetching in bulk safe: only the number of
transfers changes, and a fetch stays under the byte ceiling however
large the epoch, wherever one batch is within it, as `auto_fetch_size`
states. Sharding is pinned through the entry point, against
the unsharded stream.

Ordered foundational to derived, so ``pytest -x`` stops at the most
fundamental failure.
"""

import copy
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import types
import weakref
from types import MappingProxyType

import numpy
import polars
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from quadrat import (
    Aggregate,
    cache,
    dataset,
    dynamic,
    groups,
    loader,
    loci,
    managed,
    pileup_alignments,
    sampling,
    sources,
    stores,
)
from quadrat.pileup import plan
from quadrat.rules import Exclusion, Jitter
from tests import (
    CONFIG_IDS,
    GOLDEN_CONFIGS,
    NOT_A_TRACK,
    SPLICED_READS,
    WORKER_TIMEOUT,
    before_92,
    builders,
    coverage_from_track,
    dense,
    drain,
    one_hot,
    parse_fasta,
    pile_up_spans,
    run_child,
    same_batches,
)

CHROM_SIZES = MappingProxyType({"chr1": 6000, "chr2": 4000})


IN_WINDOW, OUT_WINDOW, MAX_JITTER = 80, 40, 6


BATCH_SIZE = 4


# The ways a loader keeps its signal, and what a parametrized test calls
# each: the cache warmed before the first draw, the cache filled as
# windows are read, and no cache. `build` reads ``"warm"``.
CACHES = ("warm", True, False)


CACHE_IDS = ("warm", "cache", "no-cache")


PEAKS = builders.intervals("chr1", 400, 3400, 75, 20) + builders.intervals(
    "chr2", 400, 2400, 80, 20
)


NEGATIVES = builders.intervals("chr1", 3600, 5600, 85, 20) + builders.intervals(
    "chr2", 2600, 3800, 90, 20
)


# A region covering every negative and no peak, on the 100-base grid
# an exclusion is tested on.
NEGATIVE_REGIONS = [("chr1", 3500, 6000), ("chr2", 2500, 4000)]


# One quiet channel with a short region fifty times the rest, and a
# loud pair at two hundred times the ordinary level without one. The
# region lies inside the output window of one peak and of no other
# locus, so grouped one and two, that peak is extreme in its own group
# and unremarkable in the total over all three.
SIGNAL_ROWS = [
    [
        (chrom, pos, value * 50 if chrom == "chr1" and 990 < pos < 1030 else value)
        for chrom, pos, value in builders.scattered_rows(CHROM_SIZES, 30)
    ],
    *(
        [
            (chrom, pos, value * 200)
            for chrom, pos, value in builders.scattered_rows(CHROM_SIZES, seed)
        ]
        for seed in (31, 32)
    ),
]


CONTROL_ROWS = [builders.scattered_rows(CHROM_SIZES, seed) for seed in (40, 41)]


# The batch digests, recorded over `GOLDEN_CONFIGS`, two epochs each,
# from upstream cherimoya's own `PeakGenerator` at 5729b57 over the same
# corpus. Carried as literals: a value that stops matching means a batch
# moved, and the fix is in whatever moved it.
GOLDEN_BATCHES = MappingProxyType(
    {
        "baseline": "0281a27f60cc2c3c0153d104931da4e0aa832db2ecccf314fed304dcbccb8733",
        "grouped_ctl": "ff977ee8bde23708118bba2d63d1fa8b36169a6c8f2acd11694be53362b0f7ef",
        "no_jitter": "d4e0507f0bdeba5ffadc3116c11b3ce5db55cef5562945d2dd6b6b6b1420046a",
        "no_negatives": "112ce4f0179377649c1de198d286ee8a62eccbfff4f2d42cbbd6c82270c78945",
        "no_rc": "703c1b5c62104d7c09304a826478c0b996f304fb6b5983024847764983598ed3",
        "sequential": "c2d637b6b0ad8c7b8207a652b283c9f4a4eec15a33d08bd97fe4d362983bb789",
    }
)


# The same digests from upstream at abb4d7b, the commit before
# jmschrei/cherimoya#92, which `GOLDEN_CONFIGS` reach under
# `before_92`.
GOLDEN_BATCHES_BEFORE_92 = MappingProxyType(
    {
        "baseline": "a257008ecdcd2ae7b95bc2fce12fe83da71dca2000e0c77a30276a5fc9fa8a70",
        "grouped_ctl": "08b7b8e3eac510a736f4eaae507c15bf1f8a84ff291a7f457830ca82af57cdb6",
        "no_jitter": "d4e0507f0bdeba5ffadc3116c11b3ce5db55cef5562945d2dd6b6b6b1420046a",
        "no_negatives": "72fd5e315abda15d61715e5fce10cd4077d07b43239ec46329e4981d6c229d53",
        "no_rc": "eaeabed7f774046b7a351918fe94ec6de2b9d9b801cbd155982e327be7ecfe6b",
        "sequential": "33341e2fe8fff775740b5ca82125b15e0caf05d6a0544af2fdb600959832323e",
    }
)


GOLDEN_SIZES = MappingProxyType({"chr1": 3000, "chr2": 2000})


GOLDEN_IN_WINDOW, GOLDEN_OUT_WINDOW = 60, 30


# Per-group totals of up to forty loci in up to four groups, the
# quantile a ceiling is taken from, and the scale applied to it.
outlier_arguments = st.fixed_dictionaries(
    {
        "group_counts": hnp.arrays(
            numpy.float32,
            st.tuples(
                st.integers(min_value=0, max_value=40),
                st.integers(min_value=1, max_value=4),
            ),
            elements=st.floats(min_value=0, max_value=1e6, width=32),
        ),
        "quantile": st.floats(min_value=0, max_value=1),
        "scale": st.floats(min_value=0.25, max_value=4),
    }
)


# Shapes of run a fetch size is chosen for.
fetch_arguments = st.fixed_dictionaries(
    {
        "n_draws": st.integers(min_value=0, max_value=500_000),
        "batch_size": st.integers(min_value=1, max_value=512),
        "num_workers": st.integers(min_value=0, max_value=32),
        "bytes_per_sample": st.integers(min_value=1, max_value=10**8),
        "prefetch_factor": st.integers(min_value=1, max_value=8),
    }
)


@pytest.fixture(scope="module")
def corpus(corpus_factory):
    """Build the reference, locus files, three signal tracks and two controls."""

    pytest.importorskip("polars_bio")
    return corpus_factory(
        "loader",
        CHROM_SIZES,
        peaks=PEAKS,
        negatives=NEGATIVES,
        exclusion=NEGATIVE_REGIONS,
        tracks=SIGNAL_ROWS + CONTROL_ROWS,
        in_window=IN_WINDOW,
        out_window=OUT_WINDOW,
        max_jitter=MAX_JITTER,
    )


@pytest.fixture(scope="module", params=[False, True], ids=["unspliced", "spliced"])
def peak_spans(request, corpus_factory, pysam):
    """Build alignments and their peaks, and pile them up under ``"span"``.

    Unspliced, the alignments are seeded records; spliced, they are
    `SPLICED_READS`, piled up under a spliced ``"span"``. Returns
    ``(corpus, track, depth)``: the corpus, and `tests.pile_up_spans`
    over it at a scale of a third. The corpus carries one track of
    counts beside the coverage.
    """

    corpus = corpus_factory(
        "loader-spans",
        CHROM_SIZES,
        n_bams=2,
        n_reads=400,
        index_fasta=True,
        reads=SPLICED_READS if request.param else (),
        peaks=PEAKS,
        tracks=SIGNAL_ROWS[:1],
        in_window=IN_WINDOW,
        out_window=OUT_WINDOW,
    )
    return (corpus, *pile_up_spans(corpus, "span", pysam, 1 / 3, request.param))


@pytest.fixture(scope="module")
def alignment_corpus(corpus_factory):
    """Build two indexed alignments over the loader geometry, with peaks and negatives.

    It carries the signal tracks too, which `arguments` reads for its
    default signals before a test overrides them.
    """

    pytest.importorskip("polars_bio")
    return corpus_factory(
        "loader-alignments",
        CHROM_SIZES,
        n_bams=2,
        n_reads=400,
        index_fasta=True,
        peaks=PEAKS,
        negatives=NEGATIVES,
        tracks=SIGNAL_ROWS,
        in_window=IN_WINDOW,
        out_window=OUT_WINDOW,
        max_jitter=MAX_JITTER,
    )


@pytest.fixture(scope="module")
def bigwigs(tmp_path_factory):
    """Write the corpus's five tracks' values as five bigWigs, in the same order."""

    return builders.write_bigwigs(
        tmp_path_factory.mktemp("loader-bigwig"), CHROM_SIZES, SIGNAL_ROWS + CONTROL_ROWS
    )


@pytest.fixture(scope="module")
def pooled(alignment_corpus):
    """Pile the alignment corpus up unstranded, and write the bigWig of the track's values.

    Returns ``(track, bigwig)``: the 5' counts of both alignments in one
    channel, as `quadrat.pileup_alignments` writes them, and a bigWig
    holding the same value at every base, which a bigWig holds exactly,
    a count being a whole number.
    """

    corpus = alignment_corpus
    (track,) = pileup_alignments(
        corpus.bams,
        corpus.fasta,
        corpus.path("pooled"),
        aggregate=Aggregate(unstranded=True),
    )
    values = coverage_from_track([track], corpus.chrom_sizes)
    rows = [
        (chrom, int(pos), float(values[chrom][0, pos]))
        for chrom in corpus.chrom_sizes
        for pos in numpy.flatnonzero(values[chrom][0])
    ]
    return track, builders.write_bigwig(
        corpus.path("pooled.bw"), corpus.chrom_sizes, rows
    )


@pytest.fixture(scope="module")
def golden(tmp_path_factory):
    """Build the corpus the golden batch digests were recorded over.

    Every byte comes from index arithmetic: no random generator is in
    the chain, so no release of anything can move a digest for a
    reason unrelated to the code under test.
    """

    pytest.importorskip("polars_bio")
    root = tmp_path_factory.mktemp("loader-golden")
    fasta = str(root / "genome.fa")
    with open(fasta, "w") as handle:
        for chrom, size in GOLDEN_SIZES.items():
            residues = "".join(
                "ACGT"[(index * 7 + len(chrom) * 3 + 1) % 4] for index in range(size)
            )
            handle.write(">{}\n".format(chrom))
            for offset in range(0, size, 60):
                handle.write(residues[offset : offset + 60] + "\n")

    tracks = [
        builders.write_track(
            str(root / "ch{}.track.parquet".format(channel)), golden_rows(channel)
        )
        for channel in range(2)
    ]
    peaks = builders.write_bed(
        str(root / "peaks.bed"),
        builders.intervals("chr1", 300, 1500, 60, 20)
        + builders.intervals("chr2", 300, 900, 70, 20),
    )
    negatives = builders.write_bed(
        str(root / "negatives.bed"),
        builders.intervals("chr1", 1700, 2600, 75, 20)
        + builders.intervals("chr2", 1100, 1700, 80, 20),
    )
    return {
        "peaks": peaks,
        "negatives": negatives,
        "sequences": fasta,
        "signals": tracks,
        "in_window": GOLDEN_IN_WINDOW,
        "out_window": GOLDEN_OUT_WINDOW,
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": False,
    }


@pytest.fixture(scope="module")
def golden_bigwigs(golden, tmp_path_factory):
    """The golden corpus's arguments with its two channels given as bigWigs of the same rows."""

    root = tmp_path_factory.mktemp("loader-golden-bigwig")
    return dict(
        golden,
        signals=builders.write_bigwigs(
            root, dict(GOLDEN_SIZES), [golden_rows(channel) for channel in range(2)]
        ),
    )


def golden_rows(channel):
    """Return one golden channel's rows, ``(chrom, pos, value)``, from index arithmetic alone."""

    return [
        (chrom, pos, float(pos % 7 + 1))
        for chrom, size in GOLDEN_SIZES.items()
        for pos in range(channel + 1, size, 3 + channel)
    ]


def arguments(corpus, **overrides):
    """Return the loader arguments most tests share, with ``overrides`` applied.

    Three signal channels grouped one and two, no controls, no
    workers, and a seed.
    """

    return dict(
        {
            "peaks": corpus.peaks,
            "negatives": corpus.negatives,
            "sequences": corpus.fasta,
            "signals": [corpus.tracks[0], [corpus.tracks[1], corpus.tracks[2]]],
            "in_window": IN_WINDOW,
            "out_window": OUT_WINDOW,
            "max_jitter": MAX_JITTER,
            "negative_ratio": 0.5,
            "reverse_complement": True,
            "shuffle": True,
            "random_state": 0,
            "batch_size": BATCH_SIZE,
            "num_workers": 0,
            "pin_memory": False,
        },
        **overrides,
    )


def golden_arguments(golden, config_id, rule=dict):
    """Return the loader arguments of one golden configuration.

    ``rule`` maps the configuration first, e.g., `tests.before_92`.
    """

    config = rule(GOLDEN_CONFIGS[config_id])
    return dict(
        golden,
        max_jitter=config["max_jitter"],
        negative_ratio=config["negative_ratio"],
        reverse_complement=config["reverse_complement"],
        shuffle=config["shuffle"],
        random_state=config["random_state"],
    )


def batch_digest(batches):
    """Return the sha256 of a three-tensor batch stream: shapes, dtypes and bytes."""

    digest = hashlib.sha256()
    for batch in batches:
        for name, tensor in zip((b"sequence", b"signal", b"label"), batch):
            digest.update(name)
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(str(tensor.dtype).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def with_workers(built, num_workers, persistent):
    """Return a loader over a built loader's dataset and sampler, under workers started as a built loader with workers starts its own."""

    return torch.utils.data.DataLoader(
        built.dataset,
        sampler=built.sampler,
        batch_size=BATCH_SIZE,
        num_workers=num_workers,
        persistent_workers=persistent,
        timeout=WORKER_TIMEOUT,
        multiprocessing_context=loader._unforked_context(),
    )


def one_peak_arguments(tmp_path, residues):
    """Return loader arguments over one peak whose input window holds ``residues``.

    The reference is ``ACGT`` repeated, with ``residues`` written from
    position 300, inside the input window of the one peak; the loader
    neither shuffles, jitters nor mirrors, and persists nothing.
    """

    sequence = list("ACGT" * 150)
    sequence[300 : 300 + len(residues)] = residues
    fasta = str(tmp_path / "genome.fa")
    with open(fasta, "w") as handle:
        handle.write(">chr1\n{}\n".format("".join(sequence)))
    return {
        "peaks": builders.write_bed(str(tmp_path / "peaks.bed"), [("chr1", 290, 310)]),
        "negatives": None,
        "sequences": fasta,
        "signals": [
            builders.write_track(str(tmp_path / "t.track.parquet"), [("chr1", 300, 1.0)])
        ],
        "in_window": IN_WINDOW,
        "out_window": OUT_WINDOW,
        "max_jitter": 0,
        "negative_ratio": 0.0,
        "reverse_complement": False,
        "shuffle": False,
        "num_workers": 0,
        "pin_memory": False,
        "cache_dir": False,
    }


def window_totals(rows_per_channel, loci, jitter):
    """Return each locus's total per channel over its output window.

    Derived from the locus rows and the track rows directly: the
    output window is centred on the locus's midpoint and ``jitter``
    wider on both sides.
    """

    totals = numpy.zeros((len(loci), len(rows_per_channel)))
    for channel, rows in enumerate(rows_per_channel):
        arrays = dense(rows, CHROM_SIZES, numpy.float64)
        for index, (chrom, start, end) in enumerate(loci):
            middle = start + (end - start) // 2
            lo = middle - OUT_WINDOW // 2 - jitter
            hi = middle + OUT_WINDOW // 2 + jitter
            totals[index, channel] = arrays[chrom][lo:hi].sum()
    return totals


def direct_dataset(corpus, signals, controls=None):
    """Return a dataset over a corpus's readable loci, built without the loader.

    One track per channel in each of ``signals`` and ``controls``, each
    channel a group of its own, and no filter but the one
    `quadrat.loci.readable_windows` makes.
    """

    frames = []
    for loci_file, jitter in ((corpus.peaks, MAX_JITTER), (corpus.negatives, 0)):
        windows, keep = loci.readable_windows(
            loci_file, corpus.fasta, IN_WINDOW, OUT_WINDOW, max_jitter=jitter
        )
        frames.append(windows.filter(keep))
    joint = cache.joint_windows(*frames)
    return dataset.LocusDataset(
        *frames,
        stores.SequenceStore(corpus.fasta),
        builders.grouped(joint, signals),
        IN_WINDOW,
        OUT_WINDOW,
        control_cache=(
            None
            if controls is None
            else builders.grouped(joint, controls, bound_columns=("in_start", "in_end"))
        ),
    )


def stream_bytes(batches):
    """Return every tensor of a drained stream as bytes, in order.

    Refuses a stream with no batch, or whose tensors hold nothing but
    zeros, so two streams compared through it cannot agree by both
    being empty.
    """

    batches = list(batches)
    assert batches, "the stream drew no batch"
    assert any(tensor.any() for batch in batches for tensor in batch), (
        "every tensor the stream drew is zero"
    )
    return [
        tensor.contiguous().numpy().tobytes() for batch in batches for tensor in batch
    ]


def alignment_arguments(corpus, rasterize="whole", **overrides):
    """Return loader arguments reading a corpus's alignments, with ``overrides`` applied.

    The signal is the alignments stranded, a group of its own, and the
    control the same alignments pooled, both piled up as ``rasterize``
    says; a count floor of one drops the loci holding nothing.
    """

    return arguments(
        corpus,
        **dict(
            {
                "signals": [managed.Alignments(corpus.bams, rasterize=rasterize)],
                "controls": [
                    managed.Alignments(
                        corpus.bams, Aggregate(unstranded=True), rasterize=rasterize
                    )
                ],
                "min_counts": 1,
            },
            **overrides,
        ),
    )


def build(*given, **arguments):
    """Return what `quadrat.loader.build_training_loader` returns, warmed where ``cache`` is ``"warm"``."""

    warm = arguments.get("cache") == "warm"
    if warm:
        arguments["cache"] = True
    built = loader.build_training_loader(*given, **arguments)
    if warm:
        built.warm()
    return built


def source_arguments(corpus, kind, **overrides):
    """Return loader arguments reading a signal and a control of one kind of source.

    ``"regions"`` is `alignment_arguments` with the alignments read by
    region. ``"tracks"`` is the corpus's three signal tracks grouped
    one and two, with the first as the control too, under the same
    count floor.
    """

    if kind == "regions":
        return alignment_arguments(corpus, rasterize="regions", **overrides)
    return arguments(
        corpus, **dict({"controls": [corpus.tracks[0]], "min_counts": 1}, **overrides)
    )


def pooled_channel(kind, corpus, pooled):
    """Return a corpus's pooled 5' counts held as one kind of source.

    ``kind`` is ``"track"`` or ``"bigwig"`` for the paths the `pooled`
    fixture answers, or one of `quadrat.managed.RASTERIZATIONS` for the
    alignments themselves, piled up that way.
    """

    track, bigwig = pooled
    if kind == "track":
        return track
    if kind == "bigwig":
        return bigwig
    return managed.Alignments(corpus.bams, Aggregate(unstranded=True), rasterize=kind)


def stores_under(root):
    """Return the directories under ``root`` that are window cache stores."""

    return [path for path in root.iterdir() if (path / "store.json").exists()]


class HeldSource(sources.SignalSource):
    """A caller's own source: one channel, answered by a track source it holds, with no key."""

    def __init__(self, track):
        self.held = sources.TrackSource(track)

    @property
    def n_channels(self):
        return 1

    def read(self, chroms, starts, ends, *, threads=1):
        return self.held.read(chroms, starts, ends, threads=threads)


class KeyedSource(HeldSource):
    """A `HeldSource` that states a key: its own name and the key of the track it holds."""

    def key(self):
        return "keyed:" + self.held.key()


class DeferredSource(sources.SignalSource):
    """A source that reads nothing itself: `prepare` answers the track source that does.

    ``prepared`` lists the arguments of every call of `prepare`, as
    ``(sequences, verbose)``.
    """

    def __init__(self, track):
        self.track = track
        self.prepared = []

    @property
    def n_channels(self):
        return 1

    def prepare(self, sequences, *, verbose=False):
        self.prepared.append((sequences, verbose))
        return sources.TrackSource(self.track)


class WidenedSource(DeferredSource):
    """A source that says it makes one channel and is prepared as a stack of two."""

    def prepare(self, sequences, *, verbose=False):
        track = super().prepare(sequences, verbose=verbose)
        return sources.SourceStack([track, track])


def recording_loader(n_samples, fetch_size, pin=False):
    """Return a loader over two tensors of ``n_samples``, and the fetches it makes.

    The second value is a list the loader appends every collated fetch
    to, so a test can compare a sub-batch with the fetch it was cut
    from. ``pin`` pins every tensor of every fetch.
    """

    data = torch.utils.data.TensorDataset(
        torch.arange(n_samples * 3, dtype=torch.float32).reshape(n_samples, 3),
        torch.arange(n_samples, dtype=torch.int64),
    )
    fetches = []

    def collate(samples):
        fetched = torch.utils.data.default_collate(samples)
        if pin:
            fetched = [tensor.pin_memory() for tensor in fetched]
        fetches.append(fetched)
        return fetched

    inner = torch.utils.data.DataLoader(data, batch_size=fetch_size, collate_fn=collate)
    return inner, fetches


def test_outlier_mask_should_flag_a_locus_extreme_in_one_group_only():
    """Test that groups are judged apart and the flags OR-ed.

    Given:
        A hundred loci equal in two groups, one of them extreme in the
        second group alone, where the second group's counts are a
        thousand times the first's.
    When:
        The mask is taken.
    Then:
        It should flag that locus and no other.
    """

    # Arrange
    counts = torch.ones(100, 2)
    counts[:, 1] *= 1000.0
    counts[7, 1] = 10_000_000.0

    # Act
    mask = loader.outlier_mask(counts)

    # Assert
    assert mask.dtype == torch.bool
    assert mask.shape == (100,)
    assert mask.nonzero().flatten().tolist() == [7]


def test_outlier_mask_should_flag_a_locus_a_pooled_ceiling_would_miss():
    """Test that a quiet group keeps its own ceiling.

    Given:
        A locus extreme in a quiet group whose whole range sits below
        the ordinary level of a loud group beside it.
    When:
        The mask is taken.
    Then:
        It should flag the locus, which one ceiling over the two
        groups' total would not.
    """

    # Arrange
    counts = torch.ones(200, 2)
    counts[:, 1] = 100_000.0
    counts[11, 0] = 50.0

    # Act
    mask = loader.outlier_mask(counts)

    # Assert
    assert mask.nonzero().flatten().tolist() == [11]
    assert not loader.outlier_mask(counts.sum(dim=1, keepdim=True)).any()


def test_outlier_mask_should_keep_a_locus_exactly_at_the_ceiling():
    """Test that the comparison is strict.

    Given:
        Counts whose largest value is exactly the ceiling, the
        quantile being the maximum and the scale one.
    When:
        The mask is taken.
    Then:
        It should flag nothing, and flag the largest once the scale
        drops below one.
    """

    # Arrange
    counts = torch.tensor([[1.0], [2.0], [4.0]])

    # Act
    at_ceiling = loader.outlier_mask(counts, quantile=1.0, scale=1.0)
    below = loader.outlier_mask(counts, quantile=1.0, scale=0.75)

    # Assert
    assert at_ceiling.tolist() == [False, False, False]
    assert below.tolist() == [False, False, True]


def test_outlier_mask_should_return_an_empty_mask_when_there_are_no_loci():
    """Test the mask of an empty locus set.

    Given:
        Counts with no rows.
    When:
        The mask is taken.
    Then:
        It should be an empty boolean tensor rather than an error from
        the quantile.
    """

    # Act
    mask = loader.outlier_mask(torch.zeros(0, 2))

    # Assert
    assert mask.shape == (0,)
    assert mask.dtype == torch.bool


@settings(max_examples=100)
@given(arguments=outlier_arguments)
def test_outlier_mask_should_be_the_or_of_each_group_judged_alone(arguments):
    """Test the per-group ceilings over arbitrary counts.

    Given:
        Any per-group totals of up to forty loci in up to four groups,
        any quantile and any scale.
    When:
        The mask is taken over every group, and over each group alone.
    Then:
        It should be a boolean mask of one entry per locus, true
        exactly where some group alone flags the locus.
    """

    # Arrange
    counts = torch.from_numpy(arguments.pop("group_counts"))

    # Act
    mask = loader.outlier_mask(counts, **arguments)

    # Assert
    alone = [
        loader.outlier_mask(counts[:, [group]], **arguments)
        for group in range(counts.shape[1])
    ]
    assert mask.dtype == torch.bool
    assert mask.shape == (counts.shape[0],)
    assert torch.equal(mask, torch.stack(alone).any(dim=0))


@pytest.mark.parametrize("with_controls", [False, True])
def test_sample_nbytes_should_count_the_bytes_of_a_collated_sample(
    corpus, with_controls
):
    """Test the size taken from shapes against a sample actually read.

    Given:
        A dataset over three signal channels, without controls and with
        a control pair.
    When:
        The size of one sample is taken from the dataset, and one
        sample is read and collated alone.
    Then:
        The two should agree to the byte.
    """

    # Arrange
    reader = direct_dataset(
        corpus,
        corpus.tracks[:3],
        controls=corpus.tracks[3:5] if with_controls else None,
    )

    # Act
    counted = loader.sample_nbytes(reader)
    first = torch.utils.data.default_collate(
        [reader[sampling.LocusDraw(True, 0, 0, False)]]
    )

    # Assert
    assert counted == sum(tensor.nbytes for tensor in first)


@pytest.mark.parametrize(
    "field",
    [
        "n_draws",
        "batch_size",
        "num_workers",
        "bytes_per_sample",
        "prefetch_factor",
        "max_fetch_bytes",
    ],
)
def test_auto_fetch_size_should_raise_type_error_when_an_argument_is_a_bool(field):
    """Test the integer rule on every argument of the fetch-size choice.

    Given:
        Valid arguments with one of them replaced by ``True``.
    When:
        A fetch size is chosen.
    Then:
        It should raise `TypeError` naming the argument, rather than
        read ``True`` as one.
    """

    # Arrange
    arguments = dict(
        n_draws=104748,
        batch_size=64,
        num_workers=8,
        bytes_per_sample=1,
        prefetch_factor=2,
        max_fetch_bytes=10**9,
    )
    arguments[field] = True

    # Act & assert
    with pytest.raises(TypeError, match="{} must be an integer".format(field)):
        loader.auto_fetch_size(**arguments)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_auto_fetch_size_should_take_the_prefetch_factor_a_loader_holds(num_workers):
    """Test that the prefetch depth is taken as `torch.utils.data.DataLoader` holds it.

    Given:
        A loader with no workers, which holds ``prefetch_factor=None``,
        and one with two, which holds torch's default.
    When:
        A fetch size is chosen from that loader's own ``num_workers``
        and ``prefetch_factor``.
    Then:
        It should accept what the loader holds, ``None`` included, and
        answer what a depth of ``2`` answers for that loader.
    """

    # Arrange
    held = torch.utils.data.DataLoader(range(4), num_workers=num_workers)

    # Act
    chosen = loader.auto_fetch_size(
        104748, 64, held.num_workers, 1, prefetch_factor=held.prefetch_factor
    )

    # Assert
    assert chosen == loader.auto_fetch_size(
        104748, 64, num_workers, 1, prefetch_factor=2
    )


def test_auto_fetch_size_should_read_a_none_prefetch_factor_as_two():
    """Test the depth a ``None`` prefetch factor stands for.

    Given:
        Workers, and an epoch long enough that the fetch size depends
        on how many fetches each worker keeps ready.
    When:
        A fetch size is chosen with ``prefetch_factor=None``.
    Then:
        It should equal the choice at a depth of ``2``, torch's
        default, and differ from the choice at a depth of ``1``.
    """

    # Arrange
    shape = dict(n_draws=10**7, batch_size=64, num_workers=2, bytes_per_sample=1)
    shape["max_fetch_bytes"] = 10**12

    # Act
    chosen = loader.auto_fetch_size(prefetch_factor=None, **shape)

    # Assert
    assert chosen == loader.auto_fetch_size(prefetch_factor=2, **shape)
    assert chosen != loader.auto_fetch_size(prefetch_factor=1, **shape)


@pytest.mark.parametrize(
    "n_draws,num_workers,bytes_per_sample",
    [(104748, 0, 1), (0, 8, 1), (500, 8, 1), (104748, 8, 10**7)],
    ids=["no_workers", "no_draws", "too_few_batches", "one_batch_at_the_ceiling"],
)
def test_auto_fetch_size_should_return_the_batch_when_bulk_cannot_help(
    n_draws, num_workers, bytes_per_sample
):
    """Test the fetch size of a run that fetching in bulk cannot help.

    Given:
        A run of batches of sixty-four with no workers, with nothing to
        draw, with too few batches to divide among the prefetch slots,
        or with samples so large that one batch already reaches the
        byte ceiling.
    When:
        A fetch size is chosen.
    Then:
        It should be the batch size.
    """

    # Act
    chosen = loader.auto_fetch_size(n_draws, 64, num_workers, bytes_per_sample)

    # Assert
    assert chosen == 64


@pytest.mark.parametrize("batch_size,expected", [(64, 640), (8, 648)])
def test_auto_fetch_size_should_return_a_larger_multiple_when_batches_are_plenty(
    batch_size, expected
):
    """Test the fetch size of a run with batches to spare.

    Given:
        An epoch of 104748 one-byte samples read by eight workers, in
        batches of sixty-four or of eight.
    When:
        A fetch size is chosen.
    Then:
        It should be the largest whole multiple of the batch that
        leaves every prefetch slot its share of fetches.
    """

    # Act
    chosen = loader.auto_fetch_size(104748, batch_size, 8, 1)

    # Assert
    assert chosen == expected


def test_auto_fetch_size_should_cap_a_fetch_at_the_byte_ceiling():
    """Test the byte ceiling where it binds between one batch and the budget.

    Given:
        A run whose batch budget allows ten batches per fetch, and
        samples sized so the ceiling allows four.
    When:
        A fetch size is chosen under the default ceiling and under a
        named one.
    Then:
        It should be four batches under the default, and track the
        named ceiling.
    """

    # Arrange
    per_sample = loader.MAX_FETCH_BYTES // (64 * 4)

    # Act
    default = loader.auto_fetch_size(104748, 64, 8, bytes_per_sample=per_sample)
    named = loader.auto_fetch_size(
        104748, 64, 8, bytes_per_sample=per_sample, max_fetch_bytes=per_sample * 64 * 2
    )

    # Assert
    assert default == 64 * 4
    assert named == 64 * 2


@settings(max_examples=100)
@given(shape=fetch_arguments)
def test_auto_fetch_size_should_always_return_a_whole_multiple_of_the_batch(shape):
    """Test the fetch size's invariants over arbitrary runs.

    Given:
        Any draw count, batch size, worker count, sample size and
        prefetch factor.
    When:
        A fetch size is chosen.
    Then:
        It should be a positive whole multiple of the batch size,
        leave every prefetch slot its share of fetches whenever it
        exceeds one batch, and exceed the byte ceiling only as a
        single batch.
    """

    # Act
    chosen = loader.auto_fetch_size(**shape)

    # Assert
    batch_size = shape["batch_size"]
    assert chosen >= batch_size
    assert chosen % batch_size == 0
    if chosen > batch_size:
        slots = shape["num_workers"] * shape["prefetch_factor"]
        assert shape["n_draws"] // chosen >= slots * loader.FETCHES_PER_PREFETCH_SLOT
        assert chosen * shape["bytes_per_sample"] <= loader.MAX_FETCH_BYTES


def test_auto_fetch_size_should_keep_a_large_epoch_under_the_ceiling(corpus):
    """Test the default ceiling at an epoch large enough to bind it.

    Given:
        The size of one sample of a dataset over sixty-eight signal
        channels, and an epoch of a million draws read by eight
        workers.
    When:
        A fetch size is chosen for it.
    Then:
        It should be more than one batch, and one fetch of it should
        stay within `MAX_FETCH_BYTES`, where the epoch alone would
        choose a fetch past it.
    """

    # Arrange
    per_sample = loader.sample_nbytes(direct_dataset(corpus, [corpus.tracks[0]] * 68))

    # Act
    chosen = loader.auto_fetch_size(10**6, 64, 8, per_sample)

    # Assert
    assert chosen > 64
    assert chosen * per_sample <= loader.MAX_FETCH_BYTES
    assert loader.auto_fetch_size(10**6, 64, 8, 1) * per_sample > (
        loader.MAX_FETCH_BYTES
    )


class TestRechunkedLoader:
    """Fetches handed out one training batch at a time."""

    def test___init___should_raise_when_the_fetch_is_not_a_whole_multiple(self):
        """Test the refusal of a ragged fetch.

        Given:
            A loader fetching five samples and a batch size of four.
        When:
            The loader is wrapped.
        Then:
            It should raise `ValueError`, rather than leave short
            batches in the middle of an epoch.
        """

        # Arrange
        inner, _ = recording_loader(20, 5)

        # Act & assert
        with pytest.raises(ValueError, match="whole multiple"):
            loader.RechunkedLoader(inner, 4)

    @pytest.mark.parametrize("batch_size", [0, -4])
    def test___init___should_raise_when_the_batch_is_below_one(self, batch_size):
        """Test the refusal of a consumer batch that holds no sample.

        Given:
            A loader fetching eight samples, and a batch size of zero
            or below.
        When:
            The loader is wrapped.
        Then:
            It should raise `ValueError` naming ``batch_size``, rather
            than divide by zero or slice backwards.
        """

        # Arrange
        inner, _ = recording_loader(16, 8)

        # Act & assert
        with pytest.raises(ValueError, match="batch_size must be at least 1"):
            loader.RechunkedLoader(inner, batch_size)

    def test___init___should_raise_when_the_loader_has_no_batch_size(self):
        """Test the refusal of a loader batching through a batch sampler.

        Given:
            A loader whose batches come from a ``batch_sampler``, so it
            has no ``batch_size``.
        When:
            The loader is wrapped.
        Then:
            It should raise `ValueError` naming ``batch_sampler``.
        """

        # Arrange
        data = torch.utils.data.TensorDataset(torch.arange(16))
        inner = torch.utils.data.DataLoader(
            data,
            batch_sampler=torch.utils.data.BatchSampler(
                torch.utils.data.SequentialSampler(data), 8, drop_last=False
            ),
        )

        # Act & assert
        with pytest.raises(ValueError, match="batch_sampler"):
            loader.RechunkedLoader(inner, 4)

    def test___init___should_raise_when_the_loader_drops_its_last_fetch(self):
        """Test the refusal of a loader that loses its partial fetch.

        Given:
            A loader fetching eight of fourteen samples with
            ``drop_last``, which yields one fetch where a loader of
            four would yield three batches.
        When:
            The loader is wrapped at a batch of four.
        Then:
            It should raise `ValueError` naming ``drop_last``.
        """

        # Arrange
        data = torch.utils.data.TensorDataset(torch.arange(14))
        inner = torch.utils.data.DataLoader(data, batch_size=8, drop_last=True)

        # Act & assert
        with pytest.raises(ValueError, match="drop_last"):
            loader.RechunkedLoader(inner, 4)

    @pytest.mark.parametrize("batch_size", [True, 4.0], ids=repr)
    def test___init___should_raise_type_error_when_the_batch_is_not_an_integer(
        self, batch_size
    ):
        """Test the integer rule on the consumer's batch.

        Given:
            A loader fetching eight samples, and ``True`` or ``4.0`` as
            the batch size.
        When:
            The loader is wrapped.
        Then:
            It should raise `TypeError` naming ``batch_size``, rather
            than slice batches of one or of a float.
        """

        # Arrange
        inner, _ = recording_loader(16, 8)

        # Act & assert
        with pytest.raises(TypeError, match="batch_size must be an integer"):
            loader.RechunkedLoader(inner, batch_size)

    def test___init___should_raise_type_error_when_the_fetch_is_not_an_integer(self):
        """Test the integer rule on the wrapped loader's batch, the fetch.

        Given:
            A stand-in loader whose ``batch_size`` is ``True`` and that
            keeps its last fetch.
        When:
            It is wrapped at a batch of one.
        Then:
            It should raise `TypeError` naming the wrapped loader's
            ``batch_size``.
        """

        # Arrange
        inner = types.SimpleNamespace(batch_size=True, drop_last=False)

        # Act & assert
        with pytest.raises(
            TypeError, match="the wrapped loader's batch_size must be an integer"
        ):
            loader.RechunkedLoader(inner, 1)

    def test___init___should_hold_numpy_integers_as_ints(self):
        """Test that the two sizes are held as plain integers.

        Given:
            A stand-in loader fetching ``numpy.int64(12)`` samples, wrapped
            at a batch of ``numpy.int64(4)``.
        When:
            The wrapper's sizes are read.
        Then:
            It should hold both as plain `int`.
        """

        # Arrange
        inner = types.SimpleNamespace(batch_size=numpy.int64(12), drop_last=False)

        # Act
        wrapped = loader.RechunkedLoader(inner, numpy.int64(4))

        # Assert
        assert (wrapped.batch_size, wrapped.fetch_size) == (4, 12)
        assert (type(wrapped.batch_size), type(wrapped.fetch_size)) == (int, int)

    def test___init___should_record_the_two_sizes(self):
        """Test the sizes a wrapper reports.

        Given:
            A loader fetching twelve samples, wrapped at a batch of
            four.
        When:
            The wrapper's sizes are read.
        Then:
            It should report four as the batch size, twelve as the
            fetch size, and the loader it wraps.
        """

        # Arrange
        inner, _ = recording_loader(24, 12)

        # Act
        wrapped = loader.RechunkedLoader(inner, 4)

        # Assert
        assert (wrapped.batch_size, wrapped.fetch_size) == (4, 12)
        assert wrapped.loader is inner

    def test___getattr___should_reach_the_wrapped_loaders_attributes(self):
        """Test that the wrapper stays transparent.

        Given:
            A wrapped loader.
        When:
            Its dataset, its sampler and another loader attribute are
            reached for.
        Then:
            They should be the wrapped loader's own, and a name
            neither has should raise `AttributeError`.
        """

        # Arrange
        inner, _ = recording_loader(24, 12)

        # Act
        wrapped = loader.RechunkedLoader(inner, 4)

        # Assert
        assert wrapped.dataset is inner.dataset
        assert wrapped.sampler is inner.sampler
        assert wrapped.num_workers == 0
        with pytest.raises(AttributeError):
            wrapped.no_such_attribute

    def test___getattr___should_let_the_wrapper_be_copied(self):
        """Test that forwarding does not recurse on a half-built wrapper.

        Given:
            A wrapped loader.
        When:
            The wrapper is shallow-copied, which builds an instance
            with no attributes and then asks it for hooks it lacks.
        Then:
            The copy should wrap the same loader at the same sizes.
        """

        # Arrange
        inner, _ = recording_loader(24, 12)
        wrapped = loader.RechunkedLoader(inner, 4)

        # Act
        duplicate = copy.copy(wrapped)

        # Assert
        assert duplicate.loader is inner
        assert (duplicate.batch_size, duplicate.fetch_size) == (4, 12)

    @pytest.mark.parametrize(
        "n_samples,expected", [(24, 6), (26, 7), (12, 3), (3, 1), (0, 0)]
    )
    def test___len___should_count_the_batches_a_pass_yields(self, n_samples, expected):
        """Test the wrapper's length against what it yields.

        Given:
            A loader fetching twelve samples over a number of samples
            that is, or is not, a whole number of fetches and batches.
        When:
            It is wrapped at a batch of four, measured and iterated.
        Then:
            The length should be the batch count the consumer sees,
            which the fetch size cannot change.
        """

        # Arrange
        inner, _ = recording_loader(n_samples, 12)

        # Act
        wrapped = loader.RechunkedLoader(inner, 4)
        yielded = list(wrapped)

        # Assert
        assert len(wrapped) == expected
        assert len(yielded) == expected

    def test___iter___should_keep_tuple_order_and_cut_batches_in_sequence(self):
        """Test what a pass yields, tensor by tensor.

        Given:
            Twenty-six samples of a float tensor and an integer
            tensor, fetched twelve at a time.
        When:
            The wrapped loader is iterated at a batch of four.
        Then:
            Every batch should hold the two tensors in the fetch's
            order, the batches should be the samples in sequence four
            at a time, and the last should be the short remainder.
        """

        # Arrange
        inner, _ = recording_loader(26, 12)

        # Act
        batches = list(loader.RechunkedLoader(inner, 4))

        # Assert
        assert all(len(batch) == 2 for batch in batches)
        assert all(batch[0].dtype == torch.float32 for batch in batches)
        assert all(batch[1].dtype == torch.int64 for batch in batches)
        assert [batch[1].tolist() for batch in batches] == [
            list(range(start, min(start + 4, 26))) for start in range(0, 26, 4)
        ]
        assert torch.equal(
            torch.cat([batch[0] for batch in batches]),
            torch.arange(78, dtype=torch.float32).reshape(26, 3),
        )

    @settings(max_examples=50)
    @given(
        n_samples=st.integers(min_value=0, max_value=60),
        batch_size=st.integers(min_value=1, max_value=8),
        multiple=st.integers(min_value=1, max_value=5),
        seed=st.integers(min_value=0, max_value=2**16),
    )
    def test___iter___should_yield_what_a_loader_of_the_batch_size_yields(
        self, n_samples, batch_size, multiple, seed
    ):
        """Test the wrapper against a loader of the consumer's batch, tensor for tensor.

        Given:
            Any number of samples of a float tensor and an integer
            tensor, drawn in any order, any batch size, and any whole
            multiple of it as the fetch size.
        When:
            The wrapped loader is iterated and measured, and a loader of
            the batch size over the same order is iterated.
        Then:
            Both should yield the same batches, tensor for tensor, and
            the wrapper's length should be how many it yields.
        """

        # Arrange
        order = numpy.random.RandomState(seed).permutation(n_samples).tolist()
        data = torch.utils.data.TensorDataset(
            torch.arange(n_samples * 3, dtype=torch.float32).reshape(n_samples, 3),
            torch.arange(n_samples, dtype=torch.int64),
        )
        inner = torch.utils.data.DataLoader(
            data, sampler=order, batch_size=batch_size * multiple
        )
        expected = list(
            torch.utils.data.DataLoader(data, sampler=order, batch_size=batch_size)
        )

        # Act
        wrapped = loader.RechunkedLoader(inner, batch_size)
        batches = list(wrapped)

        # Assert
        assert len(wrapped) == len(batches)
        assert same_batches(batches, expected)

    @pytest.mark.parametrize("fetch_size", [12, 4])
    def test___iter___should_yield_views_of_each_fetch(self, fetch_size):
        """Test that a sub-batch copies nothing.

        Given:
            A loader that records every fetch it collates, fetching
            three batches at a time, or one, an identity rechunk.
        When:
            The wrapped loader is iterated.
        Then:
            Every tensor of every batch should share its fetch's
            memory at the offset of its slice, which is what lets a
            pinned fetch hand out pinned batches. On a platform that
            pins no memory, as the Linux CI jobs are, the pinning test
            below skips and this is what holds that.
        """

        # Arrange
        inner, fetches = recording_loader(24, fetch_size)
        per_fetch = fetch_size // 4

        # Act
        batches = list(loader.RechunkedLoader(inner, 4))

        # Assert
        assert len(fetches) == 24 // fetch_size
        for index, batch in enumerate(batches):
            fetched = fetches[index // per_fetch]
            start = (index % per_fetch) * 4
            for tensor, whole in zip(batch, fetched):
                assert tensor.data_ptr() == whole[start:].data_ptr()
                assert tensor.untyped_storage().data_ptr() == (
                    whole.untyped_storage().data_ptr()
                )

    @pytest.mark.parametrize("fetch_size", [12, 4])
    def test___iter___should_hand_out_pinned_batches_from_a_pinned_fetch(
        self, fetch_size
    ):
        """Test that pinning survives the rechunking.

        Given:
            A loader that pins its fetches, three batches at a time or
            one, on a platform where pinning is available.
        When:
            The wrapped loader is iterated.
        Then:
            Every tensor of every batch should be pinned.
        """

        # Arrange
        try:
            pinnable = torch.zeros(1).pin_memory().is_pinned()
        except RuntimeError:
            pinnable = False
        if not pinnable:
            pytest.skip("this platform pins no memory")
        inner, fetches = recording_loader(24, fetch_size, pin=True)

        # Act
        batches = list(loader.RechunkedLoader(inner, 4))

        # Assert
        assert len(batches) == 6
        assert all(tensor.is_pinned() for fetched in fetches for tensor in fetched)
        assert all(tensor.is_pinned() for batch in batches for tensor in batch)

    def test___iter___should_let_go_of_a_fetch_before_pulling_the_next(self):
        """Test that a pass holds one fetch at a time.

        Given:
            A loader fetching eight samples, which notes at each fetch
            whether the tensors of the one before are still alive.
        When:
            The wrapper is iterated at a batch of four, each batch
            dropped as soon as it is yielded.
        Then:
            No earlier fetch should be alive when a later one is
            pulled.
        """

        # Arrange
        data = torch.utils.data.TensorDataset(torch.arange(32, dtype=torch.float32))
        earlier = []
        alive_at_pull = []

        def collate(samples):
            alive_at_pull.append(any(ref() is not None for ref in earlier))
            fetched = torch.utils.data.default_collate(samples)
            earlier[:] = [weakref.ref(tensor) for tensor in fetched]
            return fetched

        inner = torch.utils.data.DataLoader(data, batch_size=8, collate_fn=collate)

        # Act
        batches = iter(loader.RechunkedLoader(inner, 4))
        while next(batches, None) is not None:
            pass

        # Assert
        assert alive_at_pull == [False, False, False, False]

    def test_warm_should_read_nothing_over_a_dataset_with_no_window_cache(self):
        """Test warming a loader whose dataset keeps no window cache.

        Given:
            A loader fetching eight samples from a tensor dataset, which
            has neither a ``signal_cache`` nor a ``control_cache``.
        When:
            The wrapper is warmed.
        Then:
            It should return ``0`` rather than raise, there being
            nothing to fill.
        """

        # Arrange
        inner, _ = recording_loader(16, 8)
        wrapped = loader.RechunkedLoader(inner, 4)

        # Act
        read = wrapped.warm()

        # Assert
        assert read == 0

    def test_warm_should_fill_each_cache_of_the_dataset_that_has_a_fill(self):
        """Test warming a dataset whose caches are not of the store's class.

        Given:
            A loader fetching eight samples from a dataset whose
            ``signal_cache`` answers ``fill``, without being a
            `quadrat.cache.WindowSignalCache`, and whose
            ``control_cache`` is ``None``.
        When:
            The wrapper is warmed with a memory budget.
        Then:
            It should call that ``fill`` once with the budget, and
            return how many windows it read.
        """

        # Arrange
        calls = []

        class Filled:
            def fill(self, *, memory_budget=None):
                calls.append(memory_budget)
                return 3

        class Kept(torch.utils.data.TensorDataset):
            signal_cache = Filled()
            control_cache = None

        inner = torch.utils.data.DataLoader(Kept(torch.arange(16)), batch_size=8)
        wrapped = loader.RechunkedLoader(inner, 4)

        # Act
        read = wrapped.warm(memory_budget=1 << 20)

        # Assert
        assert read == 3
        assert calls == [1 << 20]

    def test_warm_should_read_within_the_budget_it_is_given_over_its_own(self):
        """Test which budget a warm reads within.

        Given:
            A loader fetching eight samples from a dataset whose
            ``signal_cache`` answers ``fill``, wrapped with a
            ``memory_budget`` of its own.
        When:
            The wrapper is warmed with no budget, then with another.
        Then:
            The first ``fill`` should be given the wrapper's budget,
            and the second the budget given.
        """

        # Arrange
        calls = []

        class Filled:
            def fill(self, *, memory_budget=None):
                calls.append(memory_budget)
                return 0

        class Kept(torch.utils.data.TensorDataset):
            signal_cache = Filled()

        inner = torch.utils.data.DataLoader(Kept(torch.arange(16)), batch_size=8)
        wrapped = loader.RechunkedLoader(inner, 4, memory_budget=1 << 10)

        # Act
        wrapped.warm()
        wrapped.warm(memory_budget=1 << 20)

        # Assert
        assert calls == [1 << 10, 1 << 20]

    @pytest.mark.parametrize(
        ("memory_budget", "error"),
        [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)],
        ids=["zero", "negative", "float", "bool"],
    )
    def test___init___should_refuse_a_memory_budget_that_is_not_a_count_of_bytes(
        self, memory_budget, error
    ):
        """Test the refusal of a budget no warm could read within.

        Given:
            A loader fetching eight samples, and a ``memory_budget`` of
            zero, below zero, a float or ``True``.
        When:
            The loader is wrapped with that budget.
        Then:
            It should raise `ValueError` below one, and `TypeError` for
            what is not an integer, naming ``memory_budget``.
        """

        # Arrange
        inner, _ = recording_loader(16, 8)

        # Act & assert
        with pytest.raises(error, match="memory_budget"):
            loader.RechunkedLoader(inner, 4, memory_budget=memory_budget)


def test_build_training_loader_should_raise_when_no_signal_is_given(corpus):
    """Test the refusal of a loader with nothing to predict.

    Given:
        Loader arguments whose signals are ``None``, and then empty.
    When:
        The loader is built from each.
    Then:
        It should raise `ValueError` saying signals are required.
    """

    # Act & assert
    for signals in (None, []):
        with pytest.raises(ValueError, match="signals is required"):
            build(**arguments(corpus, signals=signals))


@pytest.mark.parametrize("label", ["signals", "controls"])
def test_build_training_loader_should_raise_when_given_a_single_track(corpus, label):
    """Test the refusal of a bare track where a list of groups belongs.

    Given:
        Loader arguments whose signals, or whose controls, are one
        path.
    When:
        The loader is built.
    Then:
        It should raise `TypeError`, rather than read the path as one
        group per character.
    """

    # Arrange
    given = arguments(corpus, **{label: corpus.tracks[0]})

    # Act & assert
    with pytest.raises(TypeError, match="one entry per group"):
        build(**given)


def test_build_training_loader_should_raise_when_chroms_names_no_locus(corpus):
    """Test that a contig filter matching nothing reaches the caller.

    Given:
        A ``chroms`` list in a naming the loci never use.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming ``chroms``, rather than
        build a loader with nothing in it.
    """

    # Act & assert
    with pytest.raises(ValueError, match="is on a contig `chroms` names"):
        build(**arguments(corpus, chroms=["1", "2"]))


def test_build_training_loader_should_raise_when_no_signal_shares_a_contig(
    corpus, tmp_path
):
    """Test that tracks naming other contigs than the windows are refused.

    Given:
        A signal track holding positions on one contig only, and a
        contig filter keeping the other.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming the signals, rather than
        train on targets that are all zero.
    """

    # Arrange
    track = builders.write_track(
        str(tmp_path / "chr2-only.track.parquet"),
        [("chr2", pos, 1.0) for pos in (500, 600, 700, 800)],
    )

    # Act & assert
    with pytest.raises(ValueError, match="no `signals` track holds a position"):
        build(**arguments(corpus, signals=[track], chroms=["chr1"]))


def test_build_training_loader_should_read_coverage_deltas_as_per_base_depth(
    peak_spans,
):
    """Test a ``"span"`` track as a signal channel and as a control.

    Given:
        A coverage track piled up at a scale of a third, from unspliced
        records or from spliced ones under a spliced ``"span"``, as the
        first of two signal channels beside a track of counts, and as
        the control; a loader that neither shuffles, jitters nor
        mirrors.
    When:
        Every batch of one epoch is drawn.
    Then:
        Each draw's coverage channel should equal pysam's per-base
        depth times the scale over its output window, its counts
        channel the counts there, and its control the same depth over
        its input window, to ``float32`` precision.
    """

    # Arrange
    corpus, track, depth = peak_spans
    built = build(
        peaks=corpus.peaks,
        negatives=None,
        sequences=corpus.fasta,
        signals=[track, corpus.tracks[0]],
        controls=[track],
        in_window=IN_WINDOW,
        out_window=OUT_WINDOW,
        max_jitter=0,
        negative_ratio=0.0,
        reverse_complement=False,
        shuffle=False,
        random_state=0,
        batch_size=BATCH_SIZE,
        num_workers=0,
        pin_memory=False,
        cache_dir=False,
    )
    counts = dense(SIGNAL_ROWS[0], CHROM_SIZES, numpy.float64)
    reference = parse_fasta(corpus.fasta)
    # Each draw is matched to its peak by the sequence it read, so the
    # check does not depend on which peaks the filters kept.
    peaks = {}
    for chrom, start, end in PEAKS:
        middle = start + (end - start) // 2
        in_lo = middle - IN_WINDOW // 2
        key = one_hot(reference[chrom][in_lo : in_lo + IN_WINDOW]).tobytes()
        peaks[key] = (chrom, middle - OUT_WINDOW // 2, in_lo)

    # Act
    batches = drain(built, n_epochs=1)

    # Assert
    sequences, controls, signals, _ = (torch.cat(column) for column in zip(*batches))
    assert len(signals) > len(PEAKS) // 2 and signals[:, 0].any()
    for index in range(len(signals)):
        chrom, out_lo, in_lo = peaks[sequences[index].numpy().tobytes()]
        numpy.testing.assert_allclose(
            signals[index, 0].numpy(),
            depth[chrom][out_lo : out_lo + OUT_WINDOW],
            rtol=1e-6,
        )
        numpy.testing.assert_allclose(
            signals[index, 1].numpy(), counts[chrom][out_lo : out_lo + OUT_WINDOW]
        )
        numpy.testing.assert_allclose(
            controls[index, 0].numpy(),
            depth[chrom][in_lo : in_lo + IN_WINDOW],
            rtol=1e-6,
        )


def test_build_training_loader_should_raise_when_no_control_shares_a_contig(
    corpus, tmp_path
):
    """Test that the contig check covers the controls as well.

    Given:
        Signals that share contigs with the windows, and a control
        track holding positions only on a contig the filter drops.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming the controls.
    """

    # Arrange
    track = builders.write_track(
        str(tmp_path / "chr2-only.track.parquet"), [("chr2", 500, 1.0)]
    )

    # Act & assert
    with pytest.raises(ValueError, match="no `controls` track holds a position"):
        build(**arguments(corpus, controls=[track], chroms=["chr1"]))


def test_build_training_loader_should_raise_when_no_peak_is_kept(corpus, tmp_path):
    """Test the refusal of a peak set the filters emptied.

    Given:
        A count floor no locus reaches, at a negative ratio of zero,
        and an empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` saying no peak is kept.
    """

    # Arrange
    cache_dir = tmp_path / "entries"

    # Act
    with pytest.raises(ValueError, match="no peak is kept"):
        build(
            **arguments(
                corpus, min_counts=10**9, negative_ratio=0.0, cache_dir=str(cache_dir)
            )
        )


def test_build_training_loader_should_raise_when_no_negative_is_kept(corpus, tmp_path):
    """Test the refusal of a positive ratio over a negative set the filters emptied.

    Given:
        An exclusion list covering every negative, a positive negative
        ratio, and an empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` saying there are no negatives to
        draw from.
    """

    # Arrange
    cache_dir = tmp_path / "entries"

    # Act
    with pytest.raises(ValueError, match="no negatives to draw from"):
        build(
            **arguments(
                corpus,
                exclusion_lists=corpus.exclusion,
                negative_ratio=0.5,
                cache_dir=str(cache_dir),
            )
        )


def test_build_training_loader_should_raise_when_a_frame_is_given_with_a_cache(corpus):
    """Test that a signal held in memory cannot be kept in a persisted cache.

    Given:
        A signal track as a frame, with the persisted cache left on.
    When:
        The loader is built from it.
    Then:
        It should raise `TypeError` saying the source has no key, and
        naming ``cache_dir=False`` as the way to read one.
    """

    # Arrange
    track = builders.track_rows_frame(SIGNAL_ROWS[0])

    # Act & assert
    with pytest.raises(TypeError, match="no key.*cache_dir=False"):
        build(**arguments(corpus, signals=[track]))


def test_build_training_loader_should_keep_peaks_held_in_memory_in_a_persisted_cache(
    corpus, tmp_path
):
    """Test peaks given as a frame with the persisted cache on.

    Given:
        The peaks as a frame, and the same peaks as a file.
    When:
        A loader is built from each over one cache directory.
    Then:
        Both should draw the same batches, a store being keyed by its
        windows rather than by the file they were read from.
    """

    # Arrange
    peaks = polars.DataFrame(
        {
            "chrom": [row[0] for row in PEAKS],
            "start": [row[1] for row in PEAKS],
            "end": [row[2] for row in PEAKS],
        }
    )
    given = arguments(corpus, cache_dir=str(tmp_path))

    # Act
    from_file = build(**given)
    from_frame = build(**dict(given, peaks=peaks))

    # Assert
    assert same_batches(drain(from_frame), drain(from_file))


def test_build_training_loader_should_report_batches_per_epoch(corpus):
    """Test the loader's length.

    Given:
        A loader.
    When:
        Its length is taken.
    Then:
        It should be the sampler's draws in batches, the last one
        partial.
    """

    # Act
    built = build(**arguments(corpus))

    # Assert
    assert len(built) == -(-len(built.sampler) // BATCH_SIZE)
    assert len(built.dataset) == len(built.sampler)
    assert built.dataset.sampler is built.sampler


def test_build_training_loader_should_carry_the_signal_grouping_to_the_dataset(corpus):
    """Test that the nesting of the signals decides the permutation.

    Given:
        Signals grouped one and two.
    When:
        The loader is built.
    Then:
        Its dataset should carry that grouping and its permutation,
        and neither for the controls.
    """

    # Act
    built = build(**arguments(corpus))

    # Assert
    assert built.dataset.signal_groups == (1, 2)
    assert torch.equal(
        built.dataset.signal_perm, groups.channel_permutation_from_groups([1, 2])
    )
    assert built.dataset.control_groups is None
    assert built.dataset.control_perm is None


def test_build_training_loader_should_carry_the_control_grouping_to_the_dataset(
    corpus,
):
    """Test that the nesting of the controls is kept beside the signals'.

    Given:
        Signals grouped one and two, and controls given as one pair.
    When:
        The loader is built.
    Then:
        Its dataset should report both groupings as they were nested.
    """

    # Act
    built = build(**arguments(corpus, controls=[[corpus.tracks[3], corpus.tracks[4]]]))

    # Assert
    assert (built.dataset.signal_groups, built.dataset.control_groups) == (
        (1, 2),
        (2,),
    )


def test_build_training_loader_should_pass_the_loader_settings_through(corpus):
    """Test the worker and pinning settings of the loader returned.

    Given:
        Loader arguments asking for two workers with a timeout, and for
        none.
    When:
        Each loader is built, and not iterated.
    Then:
        The first should hold two persistent workers and the second
        none, both should carry the batch size and the pinning asked
        for, and each the timeout asked for or none.
    """

    # Act
    workers = build(**arguments(corpus, num_workers=2, timeout=WORKER_TIMEOUT))
    inline = build(**arguments(corpus, pin_memory=True))

    # Assert
    assert (workers.num_workers, workers.persistent_workers) == (2, True)
    assert (inline.num_workers, inline.persistent_workers) == (0, False)
    assert (workers.pin_memory, inline.pin_memory) == (False, True)
    assert (workers.timeout, inline.timeout) == (WORKER_TIMEOUT, 0)
    assert workers.batch_size == BATCH_SIZE


@pytest.mark.parametrize("rank,world_size", [(0, None), (None, 2)])
def test_build_training_loader_should_raise_when_only_one_of_rank_and_world_size_is_given(
    corpus, rank, world_size
):
    """Test the refusal of half a shard.

    Given:
        A rank without a world size, and a world size without a rank.
    When:
        The loader is built from each.
    Then:
        It should raise `ValueError` naming both arguments.
    """

    # Act & assert
    with pytest.raises(ValueError, match="rank and world_size are given together"):
        build(**arguments(corpus, rank=rank, world_size=world_size))


def test_build_training_loader_should_raise_when_ranks_share_no_seed(corpus):
    """Test the refusal of ranks that would each draw their own epochs.

    Given:
        A world of two ranks and no ``random_state``.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` asking for a shared
        ``random_state``.
    """

    # Act & assert
    with pytest.raises(ValueError, match="random_state every rank shares"):
        build(**arguments(corpus, random_state=None, rank=0, world_size=2))


@pytest.mark.parametrize(
    "overrides,error,match",
    [
        ({"batch_size": 0}, ValueError, "batch_size and world_size must be at least 1"),
        (
            {"batch_size": 8, "rank": 2, "world_size": 2},
            ValueError,
            "rank must be in range",
        ),
        ({"batch_size": 6, "rank": 0, "world_size": 4}, ValueError, "must be divisible"),
        ({"negative_ratio": -0.5}, ValueError, "negative_ratio must be non-negative"),
        ({"max_jitter": -1}, ValueError, "max_jitter must be non-negative"),
        (
            {"negatives": None, "negative_ratio": 0.5},
            ValueError,
            "no negatives to draw from",
        ),
        ({"fetch_size": BATCH_SIZE + 2}, ValueError, "fetch_size must be a positive"),
        (
            {"batch_size": 8, "rank": 0, "world_size": 2, "fetch_size": 6},
            ValueError,
            "fetch_size must be a positive whole multiple of the 4 samples",
        ),
        ({"fetch_size": float(BATCH_SIZE)}, TypeError, "fetch_size must be an integer"),
        ({"fetch_size": True}, TypeError, "fetch_size must be an integer"),
        ({"batch_size": True}, TypeError, "batch_size must be an integer"),
        ({"rank": True, "world_size": 1}, TypeError, "rank must be an integer"),
        ({"world_size": 2.0, "rank": 0}, TypeError, "world_size must be an integer"),
        ({"random_state": True}, TypeError, "random_state must be an integer"),
        ({"in_window": True}, TypeError, "in_window must be an integer"),
        ({"out_window": 30.0}, TypeError, "out_window must be an integer"),
        ({"num_workers": True}, TypeError, "num_workers must be an integer"),
        ({"max_fetch_bytes": True}, TypeError, "max_fetch_bytes must be an integer"),
        ({"signals": [[]]}, ValueError, "a signal group is empty"),
        ({"num_workers": -1}, ValueError, "num_workers option should be non-negative"),
        ({"timeout": -1}, ValueError, "timeout option should be non-negative"),
        (
            {"max_jitter": True},
            TypeError,
            "max_jitter must be a Jitter or an integer",
        ),
    ],
)
def test_build_training_loader_should_refuse_an_argument_before_building(
    tmp_path, overrides, error, match
):
    """Test that a refusal needing no data is made before anything is read.

    Given:
        An argument whose value alone is refused, among locus files and
        a track that do not exist, a reference written without an
        index, and an empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise the argument's error, `ValueError` for a
        refused value and `TypeError` for a refused type, naming the
        argument rather than the missing files, and leave the reference
        unindexed, which taking the key would not, and the cache
        directory empty.
    """

    # Arrange
    fasta = builders.write_fasta(str(tmp_path / "genome.fa"), CHROM_SIZES, index=False)
    cache_dir = tmp_path / "entries"
    cache_dir.mkdir()
    given = dict(
        {
            "peaks": str(tmp_path / "absent-peaks.bed"),
            "negatives": str(tmp_path / "absent-negatives.bed"),
            "sequences": fasta,
            "signals": [str(tmp_path / "absent.track.parquet")],
            "cache_dir": str(cache_dir),
            "random_state": 0,
            "batch_size": BATCH_SIZE,
            "num_workers": 0,
            "pin_memory": False,
        },
        **overrides,
    )

    # Act
    with pytest.raises(error, match=match):
        build(**given)

    # Assert
    assert not os.path.exists(fasta + ".fai")
    assert not any(cache_dir.iterdir())


@pytest.mark.parametrize("keyed", [False, True], ids=["unkeyed", "keyed"])
def test_build_training_loader_should_raise_file_not_found_error_when_the_reference_is_missing(
    corpus, tmp_path, keyed
):
    """Test the refusal of a reference that is not there.

    Given:
        The corpus's loci and tracks, a path at which there is no
        reference, and either no cache or an empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise `FileNotFoundError` naming the path and saying
        it is not a reference, as every reader of a reference does, and
        leave the cache directory empty.
    """

    # Arrange
    entries = tmp_path / "entries"
    entries.mkdir()
    cache_dir = str(entries) if keyed else False

    # Act & assert
    with pytest.raises(FileNotFoundError, match=r"missing\.fa is not a reference"):
        build(
            **arguments(
                corpus, sequences=str(tmp_path / "missing.fa"), cache_dir=cache_dir
            )
        )
    assert not any(entries.iterdir())


@pytest.mark.parametrize("keyed", [False, True], ids=["unkeyed", "keyed"])
def test_build_training_loader_should_raise_when_a_signal_file_is_no_track(
    corpus, tmp_path, keyed
):
    """Test that a file that is no track is refused by name.

    Given:
        The corpus's loci, a signal track that begins as a big-endian
        bigWig does, and either no cache or an empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming the file and saying it is
        not a track, rather than fail later in polars' words, and leave
        the cache directory empty.
    """

    # Arrange
    track = tmp_path / "signal.bw"
    track.write_bytes(NOT_A_TRACK["big_endian_bigwig"])
    entries = tmp_path / "entries"
    entries.mkdir()
    cache_dir = str(entries) if keyed else False

    # Act & assert
    with pytest.raises(ValueError, match=r"signal\.bw is not a track"):
        build(**arguments(corpus, signals=[str(track)], cache_dir=cache_dir))
    assert not any(entries.iterdir())


@pytest.mark.parametrize("fetch_size", [0, BATCH_SIZE + 2, BATCH_SIZE // 2])
def test_build_training_loader_should_raise_when_the_fetch_is_not_a_whole_multiple(
    corpus, fetch_size
):
    """Test the refusal of a fetch that cannot be cut into batches.

    Given:
        A fetch size of zero, one that is not a multiple of the batch,
        and one smaller than the batch.
    When:
        The loader is built with each.
    Then:
        It should raise `ValueError` naming ``fetch_size``.
    """

    # Act & assert
    with pytest.raises(ValueError, match="fetch_size must be a positive whole multiple"):
        build(**arguments(corpus, fetch_size=fetch_size))


@pytest.mark.parametrize("multiple", [1, 2, 4, 8, numpy.int64(2)])
def test_build_training_loader_should_yield_one_stream_at_any_fetch_size(
    corpus, multiple
):
    """Test that fetching in bulk does not change the batch stream.

    Given:
        A loader fetching several batches per transfer, or one, the
        fetch size given as a Python or a numpy integer, and a loader
        built with the default fetch size.
    When:
        Two epochs are drained from each.
    Then:
        Each should expose the dataset and sampler it draws through,
        report the same number of batches and yield the same tensors,
        batch for batch.
    """

    # Arrange
    bulk = build(**arguments(corpus, fetch_size=BATCH_SIZE * multiple))
    reference = build(**arguments(corpus))

    # Act
    rechunked = drain(bulk)
    expected = drain(reference)

    # Assert
    assert isinstance(bulk, loader.RechunkedLoader)
    assert isinstance(reference, loader.RechunkedLoader)
    assert bulk.dataset.sampler is bulk.sampler
    assert len(bulk) == len(reference)
    assert same_batches(rechunked, expected)


def test_build_training_loader_should_fetch_less_under_a_lower_byte_ceiling(corpus):
    """Test that ``max_fetch_bytes`` reaches the fetch size chosen by default.

    Given:
        A loader of one-sample batches over a worker, built with the
        default ceiling and with one of two samples' bytes.
    When:
        The fetch size each chose is read, without iterating.
    Then:
        The default should fetch more than two samples at a time and
        the lower ceiling exactly two.
    """

    # Arrange
    given = arguments(corpus, batch_size=1, num_workers=1)
    default = build(**given)
    ceiling = 2 * loader.sample_nbytes(default.dataset)

    # Act
    lowered = build(**dict(given, max_fetch_bytes=ceiling))

    # Assert
    assert default.fetch_size > 2
    assert lowered.fetch_size == 2


def test_build_training_loader_should_advance_the_epoch_once_per_pass_in_bulk(corpus):
    """Test that a pass advances the sampler's epoch exactly once.

    Given:
        A loader fetching two batches per transfer.
    When:
        Two passes are made.
    Then:
        The sampler should be at epoch two.
    """

    # Arrange
    built = build(**arguments(corpus, fetch_size=BATCH_SIZE * 2))

    # Act
    drain(built, n_epochs=2)

    # Assert
    assert built.sampler.epoch == 2


@pytest.mark.parametrize("world_size,fetch_multiple", [(1, 1), (2, 2), (4, 1)])
def test_build_training_loader_should_let_the_ranks_together_read_one_ranks_batches(
    corpus, world_size, fetch_multiple
):
    """Test sharded loaders against the unsharded one, epoch by epoch.

    Given:
        One loader per rank of a world of one, two or four, sharing a
        global batch of eight and a seed, some fetching in bulk, and
        the unsharded loader of the same batch.
    When:
        Each rank's ``sampler`` is set to an epoch and the ranks'
        batches are concatenated step by step, for two epochs.
    Then:
        Every step should be the unsharded loader's batch of that
        epoch, the trailing partial batch being dropped.
    """

    # Arrange
    batch_size = 8
    local = batch_size // world_size
    ranks = [
        build(
            **arguments(
                corpus,
                batch_size=batch_size,
                rank=rank,
                world_size=world_size,
                fetch_size=local * fetch_multiple,
            )
        )
        for rank in range(world_size)
    ]
    unsharded = build(**arguments(corpus, batch_size=batch_size))

    # Act & assert
    for epoch in (0, 1):
        expected = drain(unsharded, n_epochs=1)
        per_rank = []
        for built in ranks:
            built.sampler.set_epoch(epoch)
            per_rank.append(drain(built, n_epochs=1))
        combined = [
            tuple(torch.cat(parts) for parts in zip(*steps)) for steps in zip(*per_rank)
        ]
        full = len(unsharded.sampler) // batch_size
        assert len(ranks[0]) == full
        assert same_batches(combined, expected[:full])


def test_build_training_loader_should_drop_the_outlier_peaks(corpus):
    """Test the outlier filter against totals taken from the rows.

    Given:
        Peaks one of which sits over a region fifty times the rest in
        a quiet channel, beside a loud pair of channels in a group of
        their own.
    When:
        The loader is built.
    Then:
        It should keep exactly the peaks the mask leaves over per-group
        totals derived from the track rows, which is all but that one
        and is not what one ceiling over the pooled total would leave,
        and every negative, the filter being over peaks only.
    """

    # Arrange
    totals = window_totals(SIGNAL_ROWS, PEAKS, MAX_JITTER)
    by_group = torch.from_numpy(
        numpy.stack([totals[:, 0], totals[:, 1] + totals[:, 2]], axis=1).astype(
            numpy.float32
        )
    )
    expected = int((~loader.outlier_mask(by_group)).sum())

    # Act
    built = build(**arguments(corpus))

    # Assert
    assert expected == len(PEAKS) - 1
    assert not loader.outlier_mask(by_group.sum(dim=1, keepdim=True)).any()
    assert built.dataset.n_peaks == expected
    assert built.dataset.n_negatives == len(NEGATIVES)


def test_build_training_loader_should_drop_loci_outside_the_count_band(corpus):
    """Test the count filter against totals taken from the rows.

    Given:
        A count floor and ceiling that are themselves the totals of
        two negatives on the first signal channel.
    When:
        The loader is built with and without them.
    Then:
        It should keep exactly the negatives whose total lies in the
        band, both ends included, and fewer peaks than without.
    """

    # Arrange
    totals = numpy.sort(window_totals(SIGNAL_ROWS[:1], NEGATIVES, 0)[:, 0])
    floor, ceiling = float(totals[5]), float(totals[-6])
    within = int(((totals >= floor) & (totals <= ceiling)).sum())
    unfiltered = build(**arguments(corpus))

    # Act
    filtered = build(**arguments(corpus, min_counts=floor, max_counts=ceiling))

    # Assert
    assert 0 < within < len(NEGATIVES)
    assert filtered.dataset.n_negatives == within
    assert 0 < filtered.dataset.n_peaks < unfiltered.dataset.n_peaks


@pytest.mark.parametrize(
    "min_counts,max_counts,expected",
    [(None, None, 6), (2.0, None, 5), (None, 4.0, 5), (2.0, 4.0, 4)],
)
def test_build_training_loader_should_keep_the_loci_extract_loci_keeps(
    tmp_path, min_counts, max_counts, expected
):
    """Test the count band through both entry points that apply it.

    Given:
        Six peaks whose counts are one to five and, for the last, not a
        number, and a count floor, a ceiling, both or neither.
    When:
        The loci are extracted, and a loader is built over them.
    Then:
        Both should keep the same number of peaks, the count that is
        not a number among them.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    centres = [105 + 100 * index for index in range(6)]
    values = [1.0, 2.0, 3.0, 4.0, 5.0, math.nan]
    given = {
        "sequences": builders.write_fasta(
            str(tmp_path / "genome.fa"), {"chr1": 1000}, index=True
        ),
        "signals": [
            builders.write_track(
                str(tmp_path / "t.track.parquet"),
                [("chr1", centre, value) for centre, value in zip(centres, values)],
            )
        ],
        "min_counts": min_counts,
        "max_counts": max_counts,
    }
    peaks = builders.write_bed(
        str(tmp_path / "peaks.bed"),
        [("chr1", centre - 5, centre + 5) for centre in centres],
    )

    # Act
    extracted = loci.extract_loci(peaks, in_window=20, out_window=10, **given)
    built = build(
        peaks,
        None,
        in_window=20,
        out_window=10,
        max_jitter=0,
        negative_ratio=0.0,
        random_state=0,
        num_workers=0,
        pin_memory=False,
        cache_dir=False,
        **given,
    )

    # Assert
    assert int(extracted.kept.sum()) == expected
    assert built.dataset.n_peaks == expected


def test_build_training_loader_should_apply_the_exclusion_lists(corpus):
    """Test that excluded regions remove the loci they cover.

    Given:
        An exclusion list covering every negative and no peak, given
        as one path and as a list of it.
    When:
        Loaders are built with it, at a negative ratio of zero.
    Then:
        Both should keep no negative and every peak the unexcluded
        loader keeps.
    """

    # Arrange
    unexcluded = build(**arguments(corpus))

    # Act
    by_path = build(
        **arguments(corpus, exclusion_lists=corpus.exclusion, negative_ratio=0.0)
    )
    by_list = build(
        **arguments(corpus, exclusion_lists=[corpus.exclusion], negative_ratio=0.0)
    )

    # Assert
    assert unexcluded.dataset.n_negatives == len(NEGATIVES)
    for built in (by_path, by_list):
        assert built.dataset.n_negatives == 0
        assert built.dataset.n_peaks == unexcluded.dataset.n_peaks


def test_build_training_loader_should_apply_an_exclusion_rule(corpus, tmp_path):
    """Test that an `Exclusion` excludes by its own end rule.

    Given:
        A region over ``[3400, 3500)`` of ``chr1``, the empty bin
        between the last peak's window and the first negative's, which
        starts in the bin beginning where the region ends; and a cache
        directory.
    When:
        Loaders are built with the region under the default rule and
        with its ends padded by one base.
    Then:
        The default rule should keep every negative, and the padded
        rule every negative but the first, both keeping the same peaks.
    """

    # Arrange
    regions = builders.write_bed(str(tmp_path / "edge.bed.gz"), [("chr1", 3400, 3500)])
    cache_dir = str(tmp_path / "entries")

    # Act
    half_open, padded = (
        build(**arguments(corpus, exclusion_lists=rule, cache_dir=cache_dir))
        for rule in (Exclusion(regions), Exclusion(regions, end_padding=1))
    )

    # Assert
    assert half_open.dataset.n_negatives == len(NEGATIVES)
    assert padded.dataset.n_negatives == len(NEGATIVES) - 1
    assert padded.dataset.n_peaks == half_open.dataset.n_peaks


def test_build_training_loader_should_draw_peaks_only_when_negatives_are_none(corpus):
    """Test a loader with no negative set.

    Given:
        Loader arguments with no negatives, at a ratio of zero.
    When:
        The loader is built and an epoch drained.
    Then:
        It should label every sample of the epoch a peak.
    """

    # Act
    built = build(**arguments(corpus, negatives=None, negative_ratio=0.0))
    labels = torch.cat([batch[2] for batch in drain(built, n_epochs=1)])

    # Assert
    assert built.dataset.n_negatives == 0
    assert len(labels) == built.dataset.n_peaks
    assert labels.all()


def test_build_training_loader_should_centre_peaks_and_not_negatives_on_summits(
    corpus, tmp_path
):
    """Test which loci the summit column moves.

    Given:
        Ten-column peaks whose summits sit off their midpoints, a
        three-column negative file, and a loader that neither shuffles,
        jitters nor mirrors.
    When:
        The loader is built with ``summits`` and its first batches
        read.
    Then:
        Each peak's sequence should be the reference centred on its
        summit, and each negative's the reference centred on its
        midpoint, the negative file having no summit column to read.
    """

    # Arrange
    summits = [("chr1", 500 + 200 * index, 560 + 200 * index, 7) for index in range(4)]
    peaks = builders.write_bed(
        str(tmp_path / "peaks.narrowPeak"),
        [
            (chrom, start, end, ".", 0, ".", 0, 0, 0, offset)
            for chrom, start, end, offset in summits
        ],
    )
    reference = parse_fasta(corpus.fasta)
    half = IN_WINDOW // 2

    # Act
    built = build(
        **arguments(
            corpus,
            peaks=peaks,
            summits=True,
            max_jitter=0,
            shuffle=False,
            reverse_complement=False,
            negative_ratio=1.0,
            batch_size=8,
        )
    )
    (sequences, _, labels) = drain(built, n_epochs=1)[0]

    # Assert
    assert built.dataset.n_peaks == 4
    peak_rows = sequences[labels == 1]
    for row, (chrom, start, _, offset) in zip(peak_rows, summits):
        centre = start + offset
        expected = torch.from_numpy(
            one_hot(reference[chrom][centre - half : centre + half])
        )
        assert torch.equal(row, expected)
    centres = {
        chrom: [
            start + (end - start) // 2 for on, start, end in NEGATIVES if on == chrom
        ]
        for chrom in CHROM_SIZES
    }
    for row in sequences[labels == 0]:
        assert any(
            torch.equal(
                row,
                torch.from_numpy(
                    one_hot(reference[chrom][centre - half : centre + half])
                ),
            )
            for chrom, mids in centres.items()
            for centre in mids
        )


def test_build_training_loader_should_read_an_ambiguity_code_as_no_base(tmp_path):
    """Test what a letter that is none of the four bases encodes to.

    Given:
        A reference carrying IUPAC ambiguity codes other than ``N``, in
        upper and lower case, inside a peak's input window.
    When:
        A loader is built over it and the peak read, unshuffled,
        unjittered and unmirrored.
    Then:
        Each ambiguous position should be an all-zero column and every
        other position should hold exactly one base, rather than the
        read being refused.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    given = one_peak_arguments(tmp_path, "RYkmSw")

    # Act
    built = build(**given)
    (sequences, _, _) = next(iter(built))

    # Assert
    per_position = sequences[0].sum(dim=0).tolist()
    first = 300 - (300 - IN_WINDOW // 2)
    assert per_position[first : first + 6] == [0] * 6
    assert per_position[:first] == [1] * first
    assert per_position[first + 6 :] == [1] * (IN_WINDOW - first - 6)


def test_build_training_loader_should_refuse_a_window_holding_a_character_that_is_no_letter(
    tmp_path,
):
    """Test what a character that is no letter does to a read.

    Given:
        A reference carrying a gap character inside a peak's input
        window.
    When:
        A loader is built over it and the peak read.
    Then:
        The build should succeed, and the read should raise
        `ValueError` saying the character is in neither the alphabet
        nor the ignored residues.
    """

    # Arrange
    pytest.importorskip("polars_bio")
    built = build(**one_peak_arguments(tmp_path, "AC-GTA"))

    # Act & assert
    with pytest.raises(ValueError, match="not in `alphabet` or in `ignore`"):
        next(iter(built))


def test_build_training_loader_should_yield_one_stream_under_an_integer_and_its_jitter(
    corpus,
):
    """Test that an integer jitter is the symmetric rule it stands for.

    Given:
        A loader with a ``max_jitter`` of 6 and one with
        ``Jitter(-6, 6)``, otherwise alike.
    When:
        Two epochs are drained from each.
    Then:
        It should yield the same tensors from both, batch for batch.
    """

    # Arrange
    bare = build(**arguments(corpus, max_jitter=6))
    rule = build(**arguments(corpus, max_jitter=Jitter(-6, 6)))

    # Act
    from_bare = drain(bare)
    from_rule = drain(rule)

    # Assert
    assert same_batches(from_bare, from_rule)


def test_build_training_loader_should_differ_between_epochs(corpus):
    """Test that a second pass is a second epoch.

    Given:
        A shuffled loader.
    When:
        Two epochs are drained.
    Then:
        They should be the same length and not the same stream, so
        that agreement between two loaders elsewhere is not two
        replays of one epoch.
    """

    # Arrange
    built = build(**arguments(corpus))

    # Act
    both = drain(built, n_epochs=2)

    # Assert
    half = len(both) // 2
    assert half == len(built)
    assert not same_batches(both[:half], both[half:])


@pytest.mark.parametrize("config_id", CONFIG_IDS)
def test_build_training_loader_should_match_the_golden_digest(golden, config_id):
    """Test that the emitted batches are the recorded ones.

    Given:
        The arithmetic corpus and one golden sampler configuration.
    When:
        The loader is built in this process and two epochs are hashed.
    Then:
        The digest should equal the one recorded for that
        configuration.
    """

    # Arrange
    built = build(**golden_arguments(golden, config_id))

    # Act
    digest = batch_digest(drain(built))

    # Assert
    assert digest == GOLDEN_BATCHES[config_id]


@pytest.mark.parametrize("config_id", CONFIG_IDS)
def test_build_training_loader_should_match_the_golden_digest_when_read_from_bigwigs(
    golden_bigwigs, config_id
):
    """Test that bigWigs of the golden rows emit the batches recorded from upstream.

    Given:
        The arithmetic corpus with its two channels written as bigWigs
        of the same rows, and one golden sampler configuration.
    When:
        The loader is built and two epochs are hashed.
    Then:
        The digest should equal the one recorded for that
        configuration, which upstream cherimoya's `PeakGenerator`
        produced, so a bigWig reaches a batch byte for byte as
        upstream reads it.
    """

    # Arrange
    built = build(**golden_arguments(golden_bigwigs, config_id))

    # Act
    digest = batch_digest(drain(built))

    # Assert
    assert digest == GOLDEN_BATCHES[config_id]


@pytest.mark.parametrize("config_id", CONFIG_IDS)
def test_build_training_loader_should_match_the_golden_digest_before_92_when_its_jitter_is_given(
    golden, config_id
):
    """Test that the batches before jmschrei/cherimoya#92 are still reachable.

    Given:
        The arithmetic corpus and one golden sampler configuration,
        its jitter bound ``m`` given as ``Jitter(-m, m - 1)``.
    When:
        The loader is built in this process and two epochs are hashed.
    Then:
        The digest should equal the one upstream recorded before #92.
    """

    # Arrange
    built = build(**golden_arguments(golden, config_id, before_92))

    # Act
    digest = batch_digest(drain(built))

    # Assert
    assert digest == GOLDEN_BATCHES_BEFORE_92[config_id]


@pytest.mark.workers
@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize("config_id", CONFIG_IDS)
def test_build_training_loader_should_return_a_dataset_and_sampler_workers_read_as_recorded(
    golden, config_id, persistent
):
    """Test the built dataset and sampler under a loader of their own with workers.

    Given:
        The dataset and sampler built for one golden sampler
        configuration over the arithmetic corpus, wrapped in a plain
        loader of two workers that persist between epochs or are
        started again for each, by ``spawn`` or ``forkserver`` as the
        built loader's docstring asks of a loader of the caller's own.
    When:
        Two epochs are hashed.
    Then:
        The digest should equal the one recorded for that
        configuration in a single process, the second epoch included,
        which a design keeping the epoch on a worker's copy of the
        dataset replays as the first once workers are started again.
    """

    # Arrange
    built = build(**golden_arguments(golden, config_id))
    workers = with_workers(built, 2, persistent)

    # Act
    digest = batch_digest(drain(workers))

    # Assert
    assert digest == GOLDEN_BATCHES[config_id]


@pytest.mark.workers
@pytest.mark.parametrize("num_workers", [1, 2])
def test_build_training_loader_should_yield_one_stream_under_any_worker_count(
    corpus, num_workers
):
    """Test the loader returned against the stream of a single process.

    Given:
        A loader built for one worker or two, with a timeout, and one
        built for none.
    When:
        Two epochs are drained from each.
    Then:
        The two streams should be equal, the second epoch included.
    """

    # Arrange
    expected = drain(build(**arguments(corpus)))
    built = build(**arguments(corpus, num_workers=num_workers, timeout=WORKER_TIMEOUT))

    # Act
    stream = drain(built)

    # Assert
    assert same_batches(stream, expected)


def test_build_training_loader_should_read_no_source_over_a_full_store(
    corpus, tmp_path, mocker
):
    """Test a loader built over the stores a warmed loader filled.

    Given:
        An empty cache directory, and loader arguments with controls.
    When:
        The loader is built and warmed, built again over the same
        directory, and built with the cache off.
    Then:
        The second build and its draws should read no source, all three
        should yield the same batches, and the directory should hold
        one store for the signals and one for the controls.
    """

    # Arrange
    cache_dir = str(tmp_path / "stores")
    given = arguments(
        corpus, controls=[[corpus.tracks[3], corpus.tracks[4]]], cache_dir=cache_dir
    )
    warmed = build(**dict(given, cache="warm"))
    read = mocker.spy(dynamic.SourceWindows, "read")
    totalled = mocker.spy(dynamic.SourceWindows, "totals")

    # Act
    again = drain(build(**given))
    reads = read.call_count + totalled.call_count
    uncached = drain(build(**dict(given, cache=False)))

    # Assert
    assert reads == 0
    assert all(len(batch) == 4 for batch in again)
    assert same_batches(again, drain(warmed))
    assert same_batches(uncached, again)
    assert len(stores_under(tmp_path / "stores")) == 2


def test_build_training_loader_should_read_an_entry_without_the_pileup_extra(
    corpus, tmp_path, mocker
):
    """Test what a hit needs installed.

    Given:
        An entry a build has written, and then an interpreter state in
        which neither module of the ``pileup`` extra will import.
    When:
        The loader is built again from the same arguments.
    Then:
        It should yield the batches the build yielded, a hit joining
        nothing.
    """

    # Arrange
    given = arguments(corpus, cache_dir=str(tmp_path / "entries"))
    cold = drain(build(**given))
    mocker.patch.dict(sys.modules, {"polars_bio": None, "giql": None})

    # Act
    hit = drain(build(**given))

    # Assert
    assert same_batches(hit, cold)


def test_build_training_loader_should_write_no_entry_when_the_cache_is_off(
    corpus, tmp_path, monkeypatch
):
    """Test that ``cache_dir=False`` touches no cache directory.

    Given:
        A default cache directory that does not exist yet.
    When:
        A loader is built with the cache off and a batch is read.
    Then:
        The directory should still not exist.
    """

    # Arrange
    root = tmp_path / "untouched"
    monkeypatch.setenv("QUADRAT_CACHE_DIR", str(root))

    # Act
    built = build(**arguments(corpus, cache_dir=False))
    first = next(iter(built))

    # Assert
    assert len(first) == 3
    assert not root.exists()


def test_build_training_loader_should_make_its_scratch_copy_in_the_scratch_dir(
    corpus, tmp_path
):
    """Test where a loader that persists nothing keeps its stores.

    Given:
        ``cache_dir=False``, and an empty scratch directory named.
    When:
        The loader is built and a batch read.
    Then:
        The scratch directory should hold the stores' scratch directory.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Act
    built = build(
        **arguments(
            corpus,
            cache_dir=False,
            scratch_dir=str(scratch),
        )
    )
    next(iter(built))

    # Assert
    assert any(name.startswith("quadrat-cache-") for name in os.listdir(scratch))


def test_build_training_loader_should_write_its_entry_to_the_default_directory(
    corpus, tmp_path, monkeypatch
):
    """Test where an entry goes when no directory is named.

    Given:
        A default cache directory named through the environment.
    When:
        A loader is built naming none.
    Then:
        The entry should be under the default directory.
    """

    # Arrange
    monkeypatch.setenv("QUADRAT_CACHE_DIR", str(tmp_path / "default"))

    # Act
    build(**arguments(corpus))

    # Assert
    entries = [name for name in os.listdir(cache.default_cache_dir()) if "." not in name]
    assert len(entries) == 1


def test_build_training_loader_should_accept_in_memory_inputs_when_the_cache_is_off(
    corpus,
):
    """Test frames for loci and tracks against the files they hold.

    Given:
        The peaks as a frame and every signal track as a frame, with
        the cache off.
    When:
        The loader is built from them and from the files.
    Then:
        Both should yield the same batches.
    """

    # Arrange
    peaks = polars.DataFrame(
        {
            "chrom": [row[0] for row in PEAKS],
            "start": [row[1] for row in PEAKS],
            "end": [row[2] for row in PEAKS],
        }
    )
    frames = [builders.track_rows_frame(rows) for rows in SIGNAL_ROWS]
    from_files = build(**arguments(corpus, cache_dir=False))

    # Act
    from_frames = build(
        **arguments(
            corpus, peaks=peaks, signals=[frames[0], frames[1:]], cache_dir=False
        )
    )

    # Assert
    assert same_batches(drain(from_frames, n_epochs=1), drain(from_files, n_epochs=1))


def test_build_training_loader_should_take_chroms_as_a_one_shot_iterable(corpus):
    """Test a contig filter that can be walked only once.

    Given:
        A contig filter as a generator, and the same filter as a list.
    When:
        A loader is built from each.
    Then:
        Both should keep the same loci, all of them on the one contig
        named.
    """

    # Arrange
    listed = build(**arguments(corpus, chroms=["chr2"]))

    # Act
    generated = build(**arguments(corpus, chroms=(name for name in ["chr2"])))

    # Assert
    on_chr2 = len([row for row in NEGATIVES if row[0] == "chr2"])
    assert generated.dataset.n_negatives == listed.dataset.n_negatives == on_chr2
    assert generated.dataset.n_peaks == listed.dataset.n_peaks


def test_build_training_loader_should_report_what_it_kept_when_verbose(corpus, capsys):
    """Test the report of a cold build.

    Given:
        Loader arguments with ``verbose`` on.
    When:
        The loader is built cold.
    Then:
        It should print the peaks kept, the peaks dropped as outliers
        and the negatives kept.
    """

    # Act
    built = build(**arguments(corpus, verbose=True, cache_dir=False))
    reported = capsys.readouterr().out

    # Assert
    dropped = len(PEAKS) - built.dataset.n_peaks
    assert (
        "Training Peaks: {} ({} dropped as outliers)".format(
            built.dataset.n_peaks, dropped
        )
        in reported
    )
    assert "Training Negatives: {}".format(len(NEGATIVES)) in reported


def test_build_training_loader_should_size_its_build_to_a_memory_budget_given(
    corpus, tmp_path, capsys
):
    """Test a memory budget given to the loader.

    Given:
        Loader arguments with ``verbose`` on, an empty cache directory,
        and a memory budget of 1 GiB.
    When:
        The loader is built.
    Then:
        It should print the budget as given, and keep it as the budget
        its ``warm`` reads within.
    """

    # Act
    built = build(
        **arguments(corpus, verbose=True, cache_dir=str(tmp_path), memory_budget=2**30)
    )
    printed = capsys.readouterr().out

    # Assert
    assert "Memory budget: 1.00 GiB, as memory_budget gives it" in printed
    assert built.memory_budget == 2**30


@pytest.mark.parametrize(
    "variables, counted_by",
    [
        ({"LOCAL_WORLD_SIZE": "2"}, "from LOCAL_WORLD_SIZE"),
        ({"SLURM_NTASKS_PER_NODE": "2"}, "from SLURM_NTASKS_PER_NODE"),
        ({}, "assumed from world_size"),
    ],
)
def test_build_training_loader_should_divide_the_node_budget_among_its_ranks(
    corpus, tmp_path, capsys, machine, monkeypatch, variables, counted_by
):
    """Test the budget of one of two ranks given no budget.

    Given:
        An 8 GiB allocation, rank 0 of
        two, no memory budget, and the ranks on this node stated by
        ``LOCAL_WORLD_SIZE``, by ``SLURM_NTASKS_PER_NODE``, or by
        neither.
    When:
        The loader is built with ``verbose`` on.
    Then:
        It should print the node's budget divided between the two
        ranks and where that count came from, and keep that share for
        its ``warm``.
    """

    # Arrange
    machine(8, 64 * 2**30, cgroup=8 * 2**30)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    share = plan.memory_budget() // 2

    # Act
    built = build(
        **arguments(corpus, verbose=True, cache_dir=str(tmp_path), rank=0, world_size=2)
    )
    printed = capsys.readouterr().out

    # Assert
    assert (
        "Memory budget: {:.2f} GiB, from the allocation, divided among 2 ranks "
        "on this node ({})".format(share / 2**30, counted_by)
    ) in printed
    assert built.memory_budget == share


def test_build_training_loader_should_keep_a_memory_budget_given_undivided_among_ranks(
    corpus, tmp_path, capsys, monkeypatch
):
    """Test a budget given to one of two ranks on a node.

    Given:
        Rank 0 of two, both on this node by ``LOCAL_WORLD_SIZE``, and a
        memory budget of 1 GiB.
    When:
        The loader is built with ``verbose`` on.
    Then:
        It should print the budget undivided, it being this rank's own,
        and keep it for its ``warm``.
    """

    # Arrange
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")

    # Act
    built = build(
        **arguments(
            corpus,
            verbose=True,
            cache_dir=str(tmp_path),
            rank=0,
            world_size=2,
            memory_budget=2**30,
        )
    )
    printed = capsys.readouterr().out

    # Assert
    assert "Memory budget: 1.00 GiB, as memory_budget gives it" in printed
    assert built.memory_budget == 2**30


@pytest.mark.parametrize("memory_budget, error", [(2.5, TypeError), (0, ValueError)])
def test_build_training_loader_should_refuse_a_memory_budget_before_building(
    corpus, tmp_path, memory_budget, error
):
    """Test the refusal of a memory budget that is not one.

    Given:
        A memory budget that is not an integer, or is below one, and an
        empty cache directory.
    When:
        The loader is built.
    Then:
        It should raise `TypeError` or `ValueError` naming
        ``memory_budget``, and persist nothing.
    """

    # Act & assert
    with pytest.raises(error, match="memory_budget"):
        build(**arguments(corpus, cache_dir=str(tmp_path), memory_budget=memory_budget))
    assert list(tmp_path.iterdir()) == []


def test_build_training_loader_should_print_nothing_when_not_verbose(corpus, capsys):
    """Test the silence of a cold build.

    Given:
        Loader arguments with ``verbose`` off.
    When:
        The loader is built cold.
    Then:
        It should print nothing.
    """

    # Act
    build(**arguments(corpus, cache_dir=False))

    # Assert
    assert capsys.readouterr().out == ""


def test_build_training_loader_should_draw_from_alignments_what_it_draws_from_their_tracks(
    alignment_corpus, tmp_path
):
    """Test that a channel given as alignments reads as the tracks they pile up into.

    Given:
        Two alignments piled up directly, stranded as the signal and
        unstranded as the control; and the same two given as
        `quadrat.managed.Alignments`, the stranded one as a group of
        its own.
    When:
        A loader is built from each, with one seed, and one epoch is
        drawn from both.
    Then:
        The two streams should be equal batch for batch, and the
        loaders' datasets should group the signal as one pair.
    """

    # Arrange
    corpus = alignment_corpus
    stranded = pileup_alignments(corpus.bams, corpus.fasta, str(tmp_path / "s"))
    (pooled,) = pileup_alignments(
        corpus.bams,
        corpus.fasta,
        str(tmp_path / "c"),
        aggregate=Aggregate(unstranded=True),
    )
    shared = arguments(corpus, cache_dir=False)
    direct = build(**dict(shared, signals=[stranded], controls=[pooled]))

    # Act
    piled = build(
        **dict(
            shared,
            signals=[managed.Alignments(corpus.bams)],
            controls=[managed.Alignments(corpus.bams, Aggregate(unstranded=True))],
        )
    )

    # Assert
    assert piled.dataset.signal_groups == direct.dataset.signal_groups == (2,)
    assert same_batches(drain(piled, n_epochs=1), drain(direct, n_epochs=1))


@pytest.mark.parametrize(
    ("fill", "cached"),
    [
        ("warm", True),
        ("warm", False),
        (True, True),
        (True, False),
        (False, False),
    ],
    ids=["warm-kept", "warm-scratch", "cache-kept", "cache-scratch", "no-cache"],
)
def test_build_training_loader_should_draw_from_bigwigs_what_it_draws_from_tracks(
    corpus, bigwigs, fill, cached, tmp_path
):
    """Test that a channel given as a bigWig reads as the track of its values.

    Given:
        The corpus's five tracks, as signals grouped one and two and a
        control pair, read into a warmed cache; and five
        bigWigs holding the same values in the same grouping, under
        each choice of ``cache``, kept in a directory of its own or
        not kept.
    When:
        A loader is built from each, with one seed, and two epochs are
        drawn from both.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        so the count filters, the outlier mask, the grouping and the
        mirroring of a pair all read a bigWig as the track of its
        values, whenever its windows are read.
    """

    # Arrange
    # A directory of its own for each build, so neither can be served
    # the other's entry.
    cache_dirs = [str(tmp_path / name) if cached else False for name in "ab"]
    signals, controls = bigwigs[:3], bigwigs[3:]
    direct = build(
        **arguments(
            corpus,
            controls=[[corpus.tracks[3], corpus.tracks[4]]],
            min_counts=1,
            cache_dir=cache_dirs[0],
        )
    )

    # Act
    read = build(
        **arguments(
            corpus,
            signals=[signals[0], [signals[1], signals[2]]],
            controls=[[controls[0], controls[1]]],
            min_counts=1,
            cache_dir=cache_dirs[1],
            cache=fill,
        )
    )

    # Assert
    assert read.dataset.n_peaks == direct.dataset.n_peaks
    assert read.dataset.n_negatives == direct.dataset.n_negatives
    assert read.dataset.signal_groups == direct.dataset.signal_groups == (1, 2)
    assert stream_bytes(drain(read)) == stream_bytes(drain(direct))


def test_build_training_loader_should_read_a_bigwig_beside_tracks_in_one_group(
    corpus, bigwigs, tmp_path
):
    """Test a group mixing a bigWig and a track.

    Given:
        The corpus's signals grouped one and two, and the same grouping
        with the pair's first channel given as the bigWig of its values.
    When:
        A loader is built from each, with one seed, and one epoch is
        drawn from both.
    Then:
        The two streams should be equal batch for batch.
    """

    # Arrange
    direct = build(**arguments(corpus, cache_dir=str(tmp_path / "a")))

    # Act
    mixed = build(
        **arguments(
            corpus,
            signals=[corpus.tracks[0], [bigwigs[1], corpus.tracks[2]]],
            cache_dir=str(tmp_path / "b"),
        )
    )

    # Assert
    assert same_batches(drain(mixed, n_epochs=1), drain(direct, n_epochs=1))


def bigwig_signals(bigwigs, root):
    """Copy the first three bigWigs under ``root``, so a test may touch them, and return them grouped."""

    copies = [shutil.copy(path, root) for path in bigwigs[:3]]
    return [copies[0], [copies[1], copies[2]]]


def test_build_training_loader_should_miss_its_entry_when_a_bigwig_is_touched(
    corpus, bigwigs, tmp_path, capsys
):
    """Test that a bigWig given a later modification time misses the window cache.

    Given:
        A loader built from bigWig signals into a cache directory of
        its own, and one of the bigWigs then given a later modification
        time and nothing else.
    When:
        It is built again.
    Then:
        It should report no reuse, and leave a second entry beside the
        first, a bigWig being keyed by its stat.
    """

    # Arrange
    signals = bigwig_signals(bigwigs, tmp_path)
    given = arguments(
        corpus, signals=signals, cache_dir=str(tmp_path / "windows"), verbose=True
    )
    build(**given)
    stat = os.stat(signals[0])
    os.utime(signals[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    capsys.readouterr()

    # Act
    build(**given)

    # Assert
    assert "Reusing the window cache" not in capsys.readouterr().out
    windows = given["cache_dir"]
    assert len([name for name in os.listdir(windows) if "." not in name]) == 2


def test_build_training_loader_should_group_alignments_beside_a_bigwig(
    alignment_corpus, tmp_path
):
    """Test a signal group holding piled-up alignments and a bigWig.

    Given:
        Two alignments as an unstranded `quadrat.managed.Alignments`
        and a bigWig, in one signal group; and the same pair with the
        alignments piled up directly.
    When:
        A loader is built from each, with one seed, and one epoch is
        drawn from both.
    Then:
        Both should group the signal as one pair, and the streams
        should be equal batch for batch.
    """

    # Arrange
    corpus = alignment_corpus
    aggregate = Aggregate(unstranded=True)
    (pooled,) = pileup_alignments(
        corpus.bams, corpus.fasta, str(tmp_path / "p"), aggregate=aggregate
    )
    bigwig = builders.write_bigwig(tmp_path / "s.bw", CHROM_SIZES, SIGNAL_ROWS[0])
    shared = arguments(corpus, cache_dir=False)
    direct = build(**dict(shared, signals=[[pooled, bigwig]]))

    # Act
    mixed = build(
        **dict(shared, signals=[[managed.Alignments(corpus.bams, aggregate), bigwig]])
    )

    # Assert
    assert mixed.dataset.signal_groups == direct.dataset.signal_groups == (2,)
    assert same_batches(drain(mixed, n_epochs=1), drain(direct, n_epochs=1))


def test_build_training_loader_should_refuse_a_bigwig_control_on_other_contig_names(
    corpus, tmp_path
):
    """Test the contig check of a control given as a bigWig.

    Given:
        The corpus's loci on ``chr`` names, and a control bigWig
        naming its contigs without the prefix.
    When:
        A loader is built.
    Then:
        It should raise `ValueError` naming the ``controls`` and the
        bigWig, before anything is grouped.
    """

    # Arrange
    sizes = {name[3:]: size for name, size in CHROM_SIZES.items()}
    control = builders.write_bigwig(
        tmp_path / "ensembl.bw", sizes, [(next(iter(sizes)), 5, 1.0)]
    )
    windows = tmp_path / "windows"

    # Act
    with pytest.raises(
        ValueError, match=r"no `controls` track holds .*`\S*ensembl\.bw`\."
    ):
        build(**arguments(corpus, controls=[control], cache_dir=str(windows)))

    # Assert
    assert not windows.exists() or not [
        name for name in os.listdir(windows) if "." not in name
    ]


def test_build_training_loader_should_reuse_piled_up_tracks_across_window_sets(
    alignment_corpus,
):
    """Test that managed tracks outlive the window entry they were grouped into.

    Given:
        A loader built from an `quadrat.managed.Alignments`, which
        persists its tracks under the default managed track directory.
    When:
        A second loader is built from it over another window geometry,
        which misses the window cache.
    Then:
        The managed track directory should hold the one entry it held
        after the first build, the same directory, and the window cache
        two entries.
    """

    # Arrange
    corpus = alignment_corpus
    given = arguments(corpus, signals=[managed.Alignments(corpus.bams)])
    build(**given)
    tracks = cache.default_cache_dir("tracks")
    (entry,) = [name for name in os.listdir(tracks) if "." not in name]
    inode = os.stat(os.path.join(tracks, entry)).st_ino

    # Act
    build(**dict(given, max_jitter=MAX_JITTER - 2))

    # Assert
    assert [name for name in os.listdir(tracks) if "." not in name] == [entry]
    assert os.stat(os.path.join(tracks, entry)).st_ino == inode
    windows = cache.default_cache_dir("windows")
    assert len([name for name in os.listdir(windows) if "." not in name]) == 2


@pytest.mark.parametrize("cache_fill", ["warm", False], ids=["warm", "no-cache"])
def test_build_training_loader_should_pile_up_into_scratch_when_the_source_keeps_no_track(
    alignment_corpus, tmp_path, monkeypatch, mocker, cache_fill
):
    """Test that a source told to keep no track piles up into a scratch directory.

    Given:
        An `quadrat.managed.Alignments` with ``track_dir=False``, in a
        loader that persists nothing, with ``QUADRAT_SCRATCH_DIR`` and
        the platform temporary directory each pointed at an empty
        directory of their own; and a loader over the same alignments
        whose tracks are kept in a named directory.
    When:
        Each is built and drawn from for one epoch, with a warmed cache
        and with none.
    Then:
        The two streams should be equal batch for batch; the
        platform's directory should be empty and nothing should exist
        under the cache root; and ``QUADRAT_SCRATCH_DIR`` should hold
        one directory, holding one committed entry of tracks, whether
        or not the loader still reads it.
    """

    # Arrange
    corpus = alignment_corpus
    variable, platform = tmp_path / "var", tmp_path / "tmp"
    for directory in (variable, platform):
        directory.mkdir()
    monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(variable))
    mocker.patch.object(tempfile, "tempdir", str(platform))
    shared = arguments(corpus, cache_dir=False, cache=cache_fill)
    kept = build(
        **dict(
            shared,
            signals=[managed.Alignments(corpus.bams, track_dir=tmp_path / "kept")],
        )
    )

    # Act
    built = build(
        **dict(shared, signals=[managed.Alignments(corpus.bams, track_dir=False)])
    )
    gc.collect()
    batches = drain(built, n_epochs=1)

    # Assert
    assert same_batches(batches, drain(kept, n_epochs=1))
    assert list(platform.iterdir()) == []
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))
    # Beside the stores' own scratch directory where there is a cache.
    (made,) = [
        path
        for path in variable.iterdir()
        if any(name.endswith(".manifest.json") for name in os.listdir(path))
    ]
    (entry,) = [path for path in made.iterdir() if "." not in path.name]
    assert (made / (entry.name + ".manifest.json")).is_file()


def test_build_training_loader_should_keep_tracks_in_the_default_directory_when_nothing_else_is_cached(
    alignment_corpus,
):
    """Test that turning the window cache off does not move the tracks.

    Given:
        A loader built from an `quadrat.managed.Alignments` that names
        no ``track_dir``, with ``cache_dir=False``.
    When:
        It is built.
    Then:
        The default managed track directory should hold one entry, and
        the cache root nothing else.
    """

    # Arrange
    corpus = alignment_corpus

    # Act
    build(
        **arguments(corpus, signals=[managed.Alignments(corpus.bams)], cache_dir=False)
    )

    # Assert
    tracks = cache.default_cache_dir("tracks")
    assert len([name for name in os.listdir(tracks) if "." not in name]) == 1
    assert os.listdir(os.path.dirname(tracks)) == ["tracks"]


def test_build_training_loader_should_raise_file_not_found_error_for_a_missing_scratch_dir(
    alignment_corpus, tmp_path
):
    """Test the refusal of a scratch directory that does not exist.

    Given:
        A loader built from an `quadrat.managed.Alignments`, whose
        tracks are kept elsewhere, with ``cache_dir=False`` and a
        ``scratch_dir`` with nothing at it.
    When:
        It is built.
    Then:
        It should raise `FileNotFoundError`.
    """

    # Arrange
    corpus = alignment_corpus
    given = arguments(
        corpus,
        signals=[managed.Alignments(corpus.bams)],
        cache_dir=False,
        scratch_dir=str(tmp_path / "absent"),
    )

    # Act & assert
    with pytest.raises(FileNotFoundError):
        build(**given)


def test_build_training_loader_should_keep_tracks_in_the_default_directory_when_cache_dir_is_named(
    alignment_corpus, tmp_path
):
    """Test that naming the window cache directory does not move the tracks.

    Given:
        A loader built from an `quadrat.managed.Alignments` with a
        named ``cache_dir``.
    When:
        It is built.
    Then:
        The default managed track directory should hold one entry, and
        the named directory's parent should hold only the named
        directory.
    """

    # Arrange
    corpus = alignment_corpus
    windows = tmp_path / "named" / "windows"

    # Act
    build(
        **arguments(
            corpus, signals=[managed.Alignments(corpus.bams)], cache_dir=str(windows)
        )
    )

    # Assert
    tracks = cache.default_cache_dir("tracks")
    assert len([name for name in os.listdir(tracks) if "." not in name]) == 1
    assert os.listdir(windows.parent) == ["windows"]


def test_build_training_loader_should_print_nothing_from_a_pileup_when_not_verbose(
    alignment_corpus, capsys
):
    """Test the silence of a build that piles up.

    Given:
        A loader built from an `quadrat.managed.Alignments`, with
        ``verbose`` off.
    When:
        It is built cold, piling the alignments up.
    Then:
        It should print nothing.
    """

    # Act
    build(
        **arguments(
            alignment_corpus,
            signals=[managed.Alignments(alignment_corpus.bams)],
            cache_dir=False,
        )
    )

    # Assert
    assert capsys.readouterr().out == ""


def test_build_training_loader_should_print_pileup_progress_when_verbose(
    alignment_corpus, capsys
):
    """Test that ``verbose`` reaches the pileup.

    Given:
        A loader built from an `quadrat.managed.Alignments`, with
        ``verbose`` on.
    When:
        It is built cold, piling the alignments up.
    Then:
        It should print the pileup's progress, which names the
        positions it wrote.
    """

    # Act
    build(
        **arguments(
            alignment_corpus,
            signals=[managed.Alignments(alignment_corpus.bams)],
            cache_dir=False,
            verbose=True,
        )
    )

    # Assert
    assert "positions" in capsys.readouterr().out


def test_build_training_loader_should_pile_up_into_a_named_track_dir(
    alignment_corpus, tmp_path
):
    """Test that a managed track directory a source names is used and kept.

    Given:
        A loader built from an `quadrat.managed.Alignments` that names
        a ``track_dir``, with ``cache_dir=False``.
    When:
        It is built.
    Then:
        The named directory should hold one committed entry, and the
        default managed track directory should not exist.
    """

    # Arrange
    corpus = alignment_corpus
    named = tmp_path / "named"

    # Act
    build(
        **arguments(
            corpus,
            signals=[managed.Alignments(corpus.bams, track_dir=named)],
            cache_dir=False,
        )
    )

    # Assert
    entries = [path for path in named.iterdir() if "." not in path.name]
    assert len(entries) == 1
    assert (named / (entries[0].name + ".manifest.json")).is_file()
    assert not os.path.exists(cache.default_cache_dir("tracks"))


@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
@pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
def test_build_training_loader_should_refuse_a_stranded_alignments_inside_a_group(
    alignment_corpus, rasterize, fill
):
    """Test the refusal of a stranded pair given inside a larger group.

    Given:
        A loader whose signals are one group of a track and a stranded
        `quadrat.managed.Alignments`, piled up whole or by region,
        under each choice of ``cache``.
    When:
        It is built.
    Then:
        It should raise `ValueError` saying a stranded `Alignments` is a
        group of its own, with nothing written under the cache root.
    """

    # Arrange
    corpus = alignment_corpus
    given = arguments(
        corpus,
        signals=[
            [corpus.tracks[0], managed.Alignments(corpus.bams, rasterize=rasterize)]
        ],
        cache=fill,
    )

    # Act & assert
    with pytest.raises(
        ValueError, match="a source of several channels is a signal group of its own"
    ):
        build(**given)
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


def test_build_training_loader_should_refuse_a_source_of_several_channels_inside_a_group(
    corpus,
):
    """Test the refusal of any source of several channels given inside a larger group.

    Given:
        A loader whose signals are one group of a track and a
        `quadrat.sources.SourceStack` of two tracks.
    When:
        It is built.
    Then:
        It should raise `ValueError` saying a source of several
        channels is a group of its own, with nothing written under the
        cache root.
    """

    # Arrange
    pair = sources.SourceStack(
        [sources.TrackSource(track) for track in corpus.tracks[1:3]]
    )
    given = arguments(corpus, signals=[[corpus.tracks[0], pair]])

    # Act & assert
    with pytest.raises(
        ValueError, match="a source of several channels is a signal group of its own"
    ):
        build(**given)
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


def test_build_training_loader_should_refuse_a_control_group_before_piling_up_signals(
    alignment_corpus,
):
    """Test that a refused control group piles nothing up for the signals.

    Given:
        A loader whose signals are one stranded
        `quadrat.managed.Alignments`, which would be piled up, and whose
        controls are one group of a track and a stranded `Alignments`.
    When:
        It is built.
    Then:
        It should raise `ValueError` saying a stranded `Alignments` is a
        group of its own, with nothing written under the cache root.
    """

    # Arrange
    corpus = alignment_corpus
    given = arguments(
        corpus,
        signals=[managed.Alignments(corpus.bams)],
        controls=[[corpus.tracks[0], managed.Alignments(corpus.bams[:1])]],
    )

    # Act & assert
    with pytest.raises(ValueError, match="a signal group of its own"):
        build(**given)
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


@pytest.mark.parametrize("scale", [1.0, 1 / 3], ids=["whole-scale", "third-scale"])
@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
@pytest.mark.parametrize("rasterize", managed.RASTERIZATIONS)
def test_build_training_loader_should_yield_one_stream_however_alignments_are_piled_up_and_cached(
    alignment_corpus, tmp_path, rasterize, fill, scale
):
    """Test that alignments draw the same batches however they are piled up and cached.

    Given:
        Alignments as a stranded signal and a pooled control at a whole
        or a fractional scale, a count floor, and one seed.
    When:
        A loader is built with the alignments piled up whole and an
        warmed cache, and with each way of piling them up under
        each choice of ``cache``, and two epochs are drawn from each.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    corpus = alignment_corpus

    def given(rasterize, **overrides):
        return alignment_arguments(
            corpus,
            signals=[
                managed.Alignments(
                    corpus.bams, Aggregate(scale_factor=scale), rasterize=rasterize
                )
            ],
            controls=[
                managed.Alignments(
                    corpus.bams,
                    Aggregate(position="span", unstranded=True, scale_factor=scale),
                    rasterize=rasterize,
                )
            ],
            **overrides,
        )

    piled = build(**given("whole", cache_dir=str(tmp_path / "reference")))

    # Act
    read = build(**given(rasterize, cache=fill, cache_dir=str(tmp_path / "cell")))

    # Assert
    assert read.dataset.n_peaks == piled.dataset.n_peaks
    assert read.dataset.n_negatives == piled.dataset.n_negatives
    assert read.dataset.signal_groups == piled.dataset.signal_groups == (2,)
    assert stream_bytes(drain(read)) == stream_bytes(drain(piled))


@pytest.mark.parametrize(
    "workers",
    [0, pytest.param(2, marks=pytest.mark.workers)],
    ids=["in-process", "two-workers"],
)
@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
def test_build_training_loader_should_yield_one_stream_through_oxbow2_as_through_the_default_reader(
    alignment_corpus, tmp_path, oxbow2, fill, workers
):
    """Test that alignments read by region through oxbow2 draw what the default reader draws.

    Given:
        Alignments as a stranded signal and as a pooled, scaled coverage
        control, both read by region, and one seed.
    When:
        A loader is built reading them through `quadrat.managed.OxbowRegions`,
        with the cache warmed, filled or off, in process or under two workers,
        beside one reading them through the default reader in process,
        and two epochs are drawn from each.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    corpus = alignment_corpus

    def given(reader, **overrides):
        return alignment_arguments(
            corpus,
            signals=[
                managed.Alignments(corpus.bams, rasterize="regions", reader=reader)
            ],
            controls=[
                managed.Alignments(
                    corpus.bams,
                    Aggregate(position="span", unstranded=True, scale_factor=1 / 3),
                    rasterize="regions",
                    reader=reader,
                )
            ],
            **overrides,
        )

    default = build(**given(None, cache_dir=str(tmp_path / "default")))
    extra = {"num_workers": workers, "timeout": WORKER_TIMEOUT} if workers else {}

    # Act
    read = build(
        **given(
            managed.OxbowRegions,
            cache=fill,
            cache_dir=str(tmp_path / "oxbow2"),
            **extra,
        )
    )

    # Assert
    assert read.dataset.n_peaks == default.dataset.n_peaks
    assert read.dataset.n_negatives == default.dataset.n_negatives
    assert stream_bytes(drain(read)) == stream_bytes(drain(default))


@pytest.fixture(scope="module")
def shared_store_run(alignment_corpus, tmp_path_factory):
    """Draw two epochs from alignments read by region into shared stores, under two workers.

    Answers ``(stores, built, batches, piled)``: the store directories,
    the control store's window index as the loader was built, the
    batches drawn, and those of the same alignments piled up whole into
    a warmed cache and drawn in process.
    """

    root = tmp_path_factory.mktemp("shared-store") / "cache"
    piled = build(
        **alignment_arguments(
            alignment_corpus, cache="warm", cache_dir=str(root.parent / "piled")
        )
    )
    read = build(
        **alignment_arguments(
            alignment_corpus,
            rasterize="regions",
            cache=True,
            cache_dir=str(root),
            num_workers=2,
            timeout=WORKER_TIMEOUT,
        )
    )
    stores = stores_under(root)
    (control,) = [
        store
        for store in stores
        if json.loads((store / "store.json").read_text())["n_channels"] == 1
    ]
    built = numpy.load(control / "index.npy").copy()
    return stores, built, drain(read), drain(piled)


@pytest.mark.workers
def test_build_training_loader_should_yield_the_warmed_stream_from_workers_sharing_one_store(
    shared_store_run,
):
    """Test a cache shared by workers against a warmed one.

    Given:
        Alignments as a stranded signal and a pooled control, and one
        seed.
    When:
        A loader is built over the alignments read by region, with
        ``cache=True`` and two workers, and two epochs are drawn,
        beside a loader over the alignments piled up whole into a
        warmed cache, drawn in process.
    Then:
        The two streams should hold the same bytes.
    """

    # Act
    _, _, batches, piled = shared_store_run

    # Assert
    assert stream_bytes(batches) == stream_bytes(piled)


@pytest.mark.workers
def test_build_training_loader_should_fill_one_store_per_reader_from_workers(
    shared_store_run,
):
    """Test what workers sharing the stores of a cache write.

    Given:
        Alignments as a stranded signal and a pooled control, and one
        seed.
    When:
        A loader is built over the alignments read by region, with
        ``cache=True`` and two workers, and two epochs are drawn.
    Then:
        There should be two stores, the control's (its one pooled
        channel) holding the one window the calling process reads when
        the loader is built, the totals reading only the signal's, and
        filled by the workers; and each store should hold one record per
        window it filled, end to end, in the layout
        `quadrat.cache.WindowSignalCache` states.
    """

    # Act
    stores, built, _, _ = shared_store_run

    # Assert
    assert len(stores) == 2
    assert numpy.count_nonzero(built) == 1
    for store in stores:
        index = numpy.load(store / "index.npy")
        assert (index > 0).any()
        starts = numpy.sort(index[index > 0] - 1)
        with open(store / "sites.bin", "rb") as handle:
            data = handle.read()
        # Walk the records end to end: one per filled window, no gaps.
        n_channels = json.loads((store / "store.json").read_text())["n_channels"]
        at, walked = 0, []
        while at < len(data):
            walked.append(at)
            n = int(numpy.frombuffer(data, dtype="<i8", count=2, offset=at)[1])
            at += 16 + 8 * n_channels + 10 * n
        assert walked == starts.tolist()


@pytest.mark.workers
def test_build_training_loader_should_yield_the_warmed_stream_from_workers_reading_every_draw(
    alignment_corpus,
):
    """Test alignments read by region with no cache, under workers.

    Given:
        Alignments as a stranded signal and a pooled control, and one
        seed.
    When:
        A loader is built over the alignments read by region, with
        ``cache=False`` and two workers, and two epochs are drawn,
        beside a loader over the alignments piled up whole into a
        warmed cache, drawn in process.
    Then:
        The two streams should hold the same bytes.
    """

    # Arrange
    piled = build(**alignment_arguments(alignment_corpus, cache_dir=False))
    read = build(
        **alignment_arguments(
            alignment_corpus,
            rasterize="regions",
            cache=False,
            num_workers=2,
            timeout=WORKER_TIMEOUT,
        )
    )

    # Act
    batches = drain(read)

    # Assert
    assert stream_bytes(batches) == stream_bytes(drain(piled))


@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_write_nothing_when_reading_every_draw(
    alignment_corpus, tmp_path, kind
):
    """Test that a loader with no cache writes no file.

    Given:
        A signal and a control, as alignments read by region or as
        tracks, and a named ``cache_dir`` and ``scratch_dir``.
    When:
        A loader is built with ``cache=False`` and drawn from.
    Then:
        Neither directory nor the cache root should exist.
    """

    # Arrange
    named = {name: tmp_path / name for name in ("cache_dir", "scratch_dir")}

    # Act
    built = build(
        **source_arguments(
            alignment_corpus,
            kind,
            cache=False,
            **{name: str(path) for name, path in named.items()},
        )
    )
    drain(built, n_epochs=1)

    # Assert
    for path in named.values():
        assert not path.exists()
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_keep_one_store_for_signals_and_one_for_controls_with_the_cache(
    alignment_corpus, tmp_path, kind
):
    """Test what a cache writes.

    Given:
        A signal and a control, as alignments read by region or as
        tracks, and a named ``cache_dir``.
    When:
        A loader is built with ``cache=True`` and drawn from.
    Then:
        ``cache_dir`` should hold one store for the signals and one for
        the controls and no other entry, so no window cache filled
        ahead, and the default managed track directory should not
        exist.
    """

    # Arrange
    root = tmp_path / "cache"

    # Act
    built = build(
        **source_arguments(alignment_corpus, kind, cache=True, cache_dir=str(root))
    )
    drain(built, n_epochs=1)

    # Assert
    stores = stores_under(root)
    assert len(stores) == 2
    assert sorted(path for path in root.iterdir() if path.is_dir()) == sorted(stores)
    assert not os.path.exists(cache.default_cache_dir("tracks"))


@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_store_every_kept_window_when_warmed(
    alignment_corpus, tmp_path, kind
):
    """Test what `quadrat.loader.RechunkedLoader.warm` stores.

    Given:
        A signal and a control, as alignments read by region or as
        tracks, and a named ``cache_dir``.
    When:
        A loader is built with ``cache=True`` and warmed, before any
        draw.
    Then:
        Each of its two stores should hold every window the loader
        keeps, and warming again should read nothing.
    """

    # Arrange
    root = tmp_path / "cache"
    built = build(
        **source_arguments(alignment_corpus, kind, cache=True, cache_dir=str(root))
    )

    # Act
    built.warm()

    # Assert
    stores = (built.dataset.signal_cache, built.dataset.control_cache)
    for store in stores:
        assert store.n_filled() == store.n_windows
    assert all(store.fill() == 0 for store in stores)


@pytest.mark.workers
def test_build_training_loader_should_draw_the_same_when_warmed_between_passes(
    alignment_corpus, tmp_path
):
    """Test `quadrat.loader.RechunkedLoader.warm` called while workers run.

    Given:
        Two loaders over alignments read by region, each with two
        workers and a ``cache_dir`` of its own.
    When:
        The first is warmed and drained for two passes; the second is
        drained for one pass, warmed, and drained for another.
    Then:
        The two streams should be equal, and the second's store should
        hold every window it keeps.
    """

    # Arrange
    first, second = (
        build(
            **source_arguments(
                alignment_corpus,
                "regions",
                cache=True,
                cache_dir=str(tmp_path / name),
                num_workers=2,
                timeout=WORKER_TIMEOUT,
            )
        )
        for name in ("first", "second")
    )
    first.warm()
    expected = drain(first)

    # Act
    stream = drain(second, n_epochs=1)
    second.warm()
    stream += drain(second, n_epochs=1)

    # Assert
    assert same_batches(stream, expected)
    store = second.dataset.signal_cache
    assert store.n_filled() == store.n_windows


def test_build_training_loader_should_warm_nothing_with_the_cache_off(
    alignment_corpus, mocker
):
    """Test `quadrat.loader.RechunkedLoader.warm` with ``cache=False``.

    Given:
        A loader built over alignments read by region with
        ``cache=False``.
    When:
        It is warmed.
    Then:
        It should read no window, there being nowhere to keep one.
    """

    # Arrange
    built = build(**source_arguments(alignment_corpus, "regions", cache=False))
    read = mocker.spy(dynamic.SourceWindows, "read")

    # Act
    built.warm()

    # Assert
    assert read.call_count == 0


def test_build_training_loader_should_resume_its_stores_on_a_second_build(
    alignment_corpus, tmp_path, mocker
):
    """Test that a second build with the cache reads the stores the first filled.

    Given:
        A loader over alignments read by region, with
        ``cache=True``, built and drawn from for two epochs.
    When:
        A second is built with the same arguments and drawn from for
        the same two epochs.
    Then:
        Its stream should equal the first's; the stores should be the
        same, each the same file, grown by nothing; and no alignment
        should be registered with the engine, every window being read
        from a store.
    """

    # Arrange
    root = tmp_path / "cache"
    given = alignment_arguments(
        alignment_corpus, rasterize="regions", cache=True, cache_dir=str(root)
    )
    first = drain(build(**given))
    files = {
        name: (stat.st_ino, stat.st_size)
        for name in os.listdir(root)
        for stat in [os.stat(root / name / "sites.bin")]
    }
    registered = mocker.spy(managed, "register_alignments")

    # Act
    second = drain(build(**given))

    # Assert
    assert stream_bytes(second) == stream_bytes(first)
    assert sorted(os.listdir(root)) == sorted(files)
    assert registered.call_count == 0
    assert {
        name: (stat.st_ino, stat.st_size)
        for name in files
        for stat in [os.stat(root / name / "sites.bin")]
    } == files


@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_keep_its_stores_in_scratch_when_nothing_persists(
    alignment_corpus, tmp_path, kind
):
    """Test a cache with ``cache_dir=False``.

    Given:
        A signal and a control, as alignments read by region or as
        tracks, ``cache_dir=False`` and a named ``scratch_dir``.
    When:
        A loader is built with ``cache=True`` and drawn from.
    Then:
        Its stores should be in one directory under ``scratch_dir``,
        and nothing should exist under the cache root.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Act
    built = build(
        **source_arguments(
            alignment_corpus,
            kind,
            cache=True,
            cache_dir=False,
            scratch_dir=str(scratch),
        )
    )
    drain(built, n_epochs=1)

    # Assert
    (made,) = scratch.iterdir()
    assert len(stores_under(made)) == 2
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


def test_build_training_loader_should_remove_its_scratch_store_once_its_dataset_is_collected(
    alignment_corpus, tmp_path
):
    """Test when the scratch stores of a loader with ``cache_dir=False`` go.

    Given:
        Two loaders built over alignments read by region with
        ``cache=True``, ``cache_dir=False`` and one named
        ``scratch_dir``, each drawn from once.
    When:
        The first loader is dropped and collected.
    Then:
        Its scratch directory should be gone, and the second's should
        remain.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    built = [
        build(
            **source_arguments(
                alignment_corpus,
                "regions",
                cache=True,
                cache_dir=False,
                scratch_dir=str(scratch),
            )
        )
        for _ in range(2)
    ]
    for each in built:
        drain(each, n_epochs=1)
    first, second = (os.path.dirname(each.dataset.signal_cache.root) for each in built)

    # Act
    del built[0], each
    gc.collect()

    # Assert
    assert not os.path.exists(first)
    assert os.path.isdir(second)


def test_build_training_loader_should_remove_its_scratch_store_when_the_build_fails(
    alignment_corpus, tmp_path
):
    """Test that a failed build with the cache and ``cache_dir=False`` keeps nothing.

    Given:
        Alignments read by region as signal and control,
        ``cache_dir=False``, a named ``scratch_dir`` and a count floor
        no window meets.
    When:
        A loader is built with ``cache=True``.
    Then:
        It should raise `ValueError`, and ``scratch_dir`` should be
        empty.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Act & assert
    with pytest.raises(ValueError, match="no peak is kept"):
        build(
            **alignment_arguments(
                alignment_corpus,
                rasterize="regions",
                cache=True,
                cache_dir=False,
                scratch_dir=str(scratch),
                min_counts=10**9,
            )
        )
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("fill", ["lazy", "dynamic", None, 1])
def test_build_training_loader_should_raise_value_error_when_cache_is_no_choice_of_cache(
    alignment_corpus, fill
):
    """Test the refusal of a ``cache`` that is neither on nor off.

    Given:
        A ``cache`` that is neither ``True`` nor ``False``, over
        alignments that would be piled up.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming the choices, with nothing
        written under the cache root.
    """

    # Arrange
    given = alignment_arguments(alignment_corpus, cache=fill)

    # Act & assert
    with pytest.raises(ValueError, match="cache is True or False"):
        build(**given)
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


@pytest.mark.parametrize("fill", ["eager", "on_draw"])
def test_build_training_loader_should_name_what_replaced_a_removed_cache_choice(
    alignment_corpus, fill
):
    """Test the refusal of the ``cache`` values the window cache took before it was on or off.

    Given:
        ``cache="eager"`` or ``cache="on_draw"``, over alignments that
        would be piled up.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` saying the cache is on or off and
        naming ``warm()`` as what fills it before the first draw, with
        nothing written under the cache root.
    """

    # Arrange
    given = alignment_arguments(alignment_corpus, cache=fill)

    # Act & assert
    with pytest.raises(ValueError, match="cache is True or False.*warm\\(\\)"):
        build(**given)
    assert not os.path.exists(os.path.dirname(cache.default_cache_dir("tracks")))


def test_build_training_loader_should_keep_its_stores_under_the_default_directory(
    alignment_corpus,
):
    """Test a cache with ``cache_dir`` left at its default.

    Given:
        Alignments read by region as signal and control, and no
        ``cache_dir``.
    When:
        A loader is built with ``cache=True`` and drawn from.
    Then:
        `quadrat.cache.default_cache_dir` should hold a store for the
        signal and one for the control, and no track should be written.
    """

    # Act
    built = build(
        **alignment_arguments(alignment_corpus, rasterize="regions", cache=True)
    )
    drain(built, n_epochs=1)

    # Assert
    root = cache.default_cache_dir()
    stores = [
        name
        for name in os.listdir(root)
        if os.path.exists(os.path.join(root, name, "store.json"))
    ]
    assert len(stores) == 2
    assert not os.path.exists(cache.default_cache_dir("tracks"))


@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
def test_build_training_loader_should_refuse_a_control_before_reading_any_alignment(
    alignment_corpus, tmp_path, mocker, fill
):
    """Test that every source is prepared before any is read.

    Given:
        A valid signal read by region, and a control read by region
        that counts midpoints with no template-length ceiling.
    When:
        The loader is built under each choice of ``cache``, with a
        named ``cache_dir``.
    Then:
        It should raise `ValueError` naming ``max_template_length``,
        having registered no alignment and made no entry and no store.
    """

    # Arrange
    registered = mocker.spy(managed, "register_alignments")
    root = tmp_path / "cache"
    given = alignment_arguments(
        alignment_corpus,
        rasterize="regions",
        cache=fill,
        cache_dir=str(root),
        controls=[
            managed.Alignments(
                alignment_corpus.bams,
                Aggregate(position="midpoint"),
                rasterize="regions",
            )
        ],
    )

    # Act & assert
    with pytest.raises(ValueError, match="max_template_length"):
        build(**given)
    assert registered.call_count == 0
    assert not root.exists()


@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_start_workers_that_read_sources_without_forking(
    alignment_corpus, tmp_path, kind, fill
):
    """Test how workers that read the sources are started.

    Given:
        A signal and a control, as alignments read by region or as
        tracks, and two workers.
    When:
        The loader is built with ``cache=True`` or ``cache=False``.
    Then:
        Its workers should start by ``forkserver`` or ``spawn``.
    """

    # Act
    built = build(
        **source_arguments(
            alignment_corpus,
            kind,
            cache=fill,
            cache_dir=str(tmp_path / "cache"),
            num_workers=2,
        )
    )

    # Assert
    assert built.loader.multiprocessing_context.get_start_method() in (
        "forkserver",
        "spawn",
    )


def test_build_training_loader_should_start_workers_that_read_sources_by_spawn_on_macos(
    alignment_corpus, tmp_path, monkeypatch
):
    """Test how workers that read the sources are started on macOS.

    Given:
        A signal and a control as tracks, two workers, and a platform
        reported as macOS.
    When:
        The loader is built with ``cache=False``.
    Then:
        Its workers should start by ``spawn``, not ``forkserver``.
    """

    # Arrange
    monkeypatch.setattr(sys, "platform", "darwin")

    # Act
    built = build(
        **source_arguments(
            alignment_corpus,
            "tracks",
            cache=False,
            cache_dir=str(tmp_path / "cache"),
            num_workers=2,
        )
    )

    # Assert
    assert built.loader.multiprocessing_context.get_start_method() == "spawn"


# A program run as a script, importing quadrat at the top as a caller's
# training script does, polars among them. The crash this guards happens
# only then: workers started by `forkserver` are forked from a server that
# has imported the script, so what the script imports at the top (polars,
# which quadrat itself imports only on first use) has initialised there
# first, and macOS refuses such a fork. Under pytest the script is pytest's
# own, which imports neither.
WORKER_SCRIPT = """\
import json
import sys

import polars  # noqa: F401
from quadrat.loader import build_training_loader


def main():
    with open(sys.argv[1]) as handle:
        arguments = json.load(handle)
    built = build_training_loader(**arguments)
    next(iter(built.loader))
    print("drew a batch")


if __name__ == "__main__":
    main()
"""


def test_build_training_loader_should_draw_from_workers_in_a_script_that_imports_quadrat(
    alignment_corpus, tmp_path
):
    """Test drawing from workers that read the sources, in a caller's own script.

    Given:
        A script that imports quadrat at the top and builds a loader
        over tracks with ``cache=False`` and two workers.
    When:
        The script is run as a program and draws a batch.
    Then:
        It should exit cleanly having drawn the batch, on every
        platform: on macOS a worker forked from a process that has
        imported the script crashes.
    """

    # Arrange
    script = tmp_path / "train.py"
    script.write_text(WORKER_SCRIPT)
    arguments = tmp_path / "arguments.json"
    arguments.write_text(
        json.dumps(
            source_arguments(
                alignment_corpus,
                "tracks",
                cache=False,
                cache_dir=False,
                num_workers=2,
            ),
            default=str,
        )
    )

    # Act
    result = run_child(
        [sys.executable, str(script), str(arguments)],
        "the script drawing from workers failed",
        cwd=tmp_path,
    )

    # Assert
    assert "drew a batch" in result.stdout


@pytest.mark.parametrize(
    ("fill", "num_workers"),
    [(True, 0), (False, 0)],
    ids=["cache-in-process", "no-cache-in-process"],
)
@pytest.mark.parametrize("kind", ["regions", "tracks"])
def test_build_training_loader_should_name_no_start_method_when_no_worker_reads_a_source(
    alignment_corpus, tmp_path, kind, fill, num_workers
):
    """Test how a loader whose workers read no source starts them.

    Given:
        A signal and a control, as alignments read by region or as
        tracks.
    When:
        The loader is built with ``cache=True`` or ``cache=False`` and
        no worker.
    Then:
        It should name no start method, so any worker starts by the
        default.
    """

    # Act
    built = build(
        **source_arguments(
            alignment_corpus,
            kind,
            cache=fill,
            cache_dir=str(tmp_path / "cache"),
            num_workers=num_workers,
        )
    )

    # Assert
    assert built.loader.multiprocessing_context is None


@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
@pytest.mark.parametrize("kind", ["whole", "regions", "track", "bigwig"])
def test_build_training_loader_should_yield_one_stream_from_every_source_of_one_signal(
    alignment_corpus, pooled, tmp_path, kind, fill
):
    """Test that sources holding the same signal draw the same batches, cached or not.

    Given:
        The pooled 5' counts of two alignments, as signal and as
        control, held four ways: the alignments piled up whole, the
        alignments read by region, the track piled up from them, and a
        bigWig of that track; a count floor, and one seed.
    When:
        A loader is built over the track with a warmed cache,
        and over each source under each choice of ``cache``, and two
        epochs are drawn from each.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    corpus = alignment_corpus
    track, _ = pooled
    given = arguments(
        corpus,
        signals=[track],
        controls=[track],
        min_counts=1,
        cache_dir=str(tmp_path / "reference"),
    )
    reference = build(**given)

    # Act
    read = build(
        **dict(
            given,
            signals=[pooled_channel(kind, corpus, pooled)],
            controls=[pooled_channel(kind, corpus, pooled)],
            cache=fill,
            cache_dir=str(tmp_path / "cell"),
        )
    )

    # Assert
    assert read.dataset.n_peaks == reference.dataset.n_peaks
    assert read.dataset.n_negatives == reference.dataset.n_negatives
    assert stream_bytes(drain(read)) == stream_bytes(drain(reference))


@pytest.mark.parametrize("fill", [True, False], ids=CACHE_IDS[1:])
def test_build_training_loader_should_yield_the_warmed_stream_from_tracks_read_as_they_are_drawn(
    corpus, tmp_path, fill
):
    """Test that tracks given as paths draw the same batches without a cache filled ahead.

    Given:
        The corpus's five tracks as paths, signals grouped one and two
        and a control pair, a count floor, and one seed.
    When:
        A loader is built with a warmed cache, and with
        ``cache=True`` or ``cache=False``, and two epochs are
        drawn from each.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    given = arguments(
        corpus, controls=[[corpus.tracks[3], corpus.tracks[4]]], min_counts=1
    )
    warmed = build(**dict(given, cache="warm", cache_dir=str(tmp_path / "warm")))

    # Act
    read = build(**dict(given, cache=fill, cache_dir=str(tmp_path / "drawn")))

    # Assert
    assert read.dataset.n_peaks == warmed.dataset.n_peaks
    assert read.dataset.n_negatives == warmed.dataset.n_negatives
    assert read.dataset.signal_groups == warmed.dataset.signal_groups == (1, 2)
    assert stream_bytes(drain(read)) == stream_bytes(drain(warmed))


@pytest.mark.parametrize("fill", [True, False], ids=CACHE_IDS[1:])
def test_build_training_loader_should_yield_the_warmed_stream_from_coverage_read_as_it_is_drawn(
    peak_spans, tmp_path, mocker, fill
):
    """Test that a coverage track draws the same batches read a few windows at a time.

    Given:
        A coverage track piled up at a scale of a third, from unspliced
        records or from spliced ones, as the first of two signal
        channels beside a track of counts, and as the control; a count
        floor and one seed; a fetch of one batch; and
        `quadrat.sources.FILTERED_READS` and the spacing of a track
        source's coverage checkpoints both lowered, so that a build
        filled ahead reads each contig from one scan and a fetch reads
        each of its windows forwards from a checkpoint inside the
        contig.
    When:
        A loader is built with a warmed cache, and with
        ``cache=True`` or ``cache=False``, and two epochs are
        drawn from each.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    corpus, track, _ = peak_spans
    mocker.patch.object(sources, "FILTERED_READS", 8)
    mocker.patch.object(sources, "ROW_GROUP_SIZE", 64)
    given = {
        "peaks": corpus.peaks,
        "negatives": None,
        "sequences": corpus.fasta,
        "signals": [track, corpus.tracks[0]],
        "controls": [track],
        "in_window": IN_WINDOW,
        "out_window": OUT_WINDOW,
        "max_jitter": MAX_JITTER,
        "negative_ratio": 0.0,
        "min_counts": 1,
        "random_state": 0,
        "batch_size": BATCH_SIZE,
        "fetch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": False,
    }
    warmed = build(**dict(given, cache="warm", cache_dir=str(tmp_path / "warm")))

    # Act
    read = build(**dict(given, cache=fill, cache_dir=str(tmp_path / "drawn")))

    # Assert
    assert read.dataset.n_peaks == warmed.dataset.n_peaks > BATCH_SIZE
    assert stream_bytes(drain(read)) == stream_bytes(drain(warmed))


@pytest.mark.workers
@pytest.mark.parametrize("fill", [True, False], ids=CACHE_IDS[1:])
def test_build_training_loader_should_yield_the_warmed_stream_from_workers_reading_tracks_as_they_are_drawn(
    corpus, tmp_path, fill
):
    """Test tracks read as they are drawn, under workers.

    Given:
        The corpus's five tracks as paths, signals grouped one and two
        and a control pair, a count floor, and one seed.
    When:
        A loader is built with ``cache=True`` or ``cache=False``
        and two workers, and two epochs are drawn, beside a loader with
        a warmed cache, drawn in process.
    Then:
        The two streams should hold the same bytes.
    """

    # Arrange
    given = arguments(
        corpus, controls=[[corpus.tracks[3], corpus.tracks[4]]], min_counts=1
    )
    warmed = build(**dict(given, cache="warm", cache_dir=str(tmp_path / "warm")))
    read = build(
        **dict(
            given,
            cache=fill,
            cache_dir=str(tmp_path / "drawn"),
            num_workers=2,
            timeout=WORKER_TIMEOUT,
        )
    )

    # Act
    batches = drain(read)

    # Assert
    assert stream_bytes(batches) == stream_bytes(drain(warmed))


@pytest.mark.parametrize("fill", [True, False], ids=CACHE_IDS[1:])
def test_build_training_loader_should_yield_the_warmed_stream_from_sources_of_three_kinds(
    alignment_corpus, pooled, tmp_path, fill
):
    """Test one loader over alignments, a track and a bigWig, read as they are drawn.

    Given:
        Three signal groups: stranded alignments read by region, a
        track, and a bigWig; the pooled alignments read by region as
        the control; a count floor, and one seed.
    When:
        A loader is built with a warmed cache, and with
        ``cache=True`` or ``cache=False``, and two epochs are
        drawn from each.
    Then:
        Both should group the signal as a pair and two single channels,
        and the two streams should hold the same bytes, tensor for
        tensor.
    """

    # Arrange
    corpus = alignment_corpus
    _, bigwig = pooled
    given = alignment_arguments(
        corpus,
        rasterize="regions",
        signals=[
            managed.Alignments(corpus.bams, rasterize="regions"),
            corpus.tracks[0],
            bigwig,
        ],
    )
    warmed = build(**dict(given, cache="warm", cache_dir=str(tmp_path / "warm")))

    # Act
    read = build(**dict(given, cache=fill, cache_dir=str(tmp_path / "drawn")))

    # Assert
    assert read.dataset.n_peaks == warmed.dataset.n_peaks
    assert read.dataset.n_negatives == warmed.dataset.n_negatives
    assert read.dataset.signal_groups == warmed.dataset.signal_groups == (2, 1, 1)
    assert stream_bytes(drain(read)) == stream_bytes(drain(warmed))


@pytest.mark.workers
@pytest.mark.parametrize("fill", [True, False])
def test_build_training_loader_should_draw_from_a_callers_source_in_workers_what_it_draws_from_tracks(
    corpus, tmp_path, fill
):
    """Test a loader over sources of the caller's own, read by worker processes.

    Given:
        The corpus's tracks, signals grouped one and two and one
        control, read into a warmed cache in this process; and the same channels
        each given as a keyed `quadrat.sources.SignalSource` of the
        test's own that answers what a track source it holds answers,
        read as windows are drawn.
    When:
        A loader is built from the sources with two workers and one
        seed, and two epochs are drawn from both.
    Then:
        The two streams should hold the same bytes, tensor for tensor.
    """

    # Arrange
    given = arguments(corpus, controls=[corpus.tracks[3]], min_counts=1)
    direct = build(**dict(given, cache_dir=str(tmp_path / "direct")))
    first, second, third, control = (KeyedSource(track) for track in corpus.tracks[:4])

    # Act
    read = build(
        **dict(
            given,
            signals=[first, [second, third]],
            controls=[control],
            cache=fill,
            cache_dir=str(tmp_path / "own"),
            num_workers=2,
            timeout=WORKER_TIMEOUT,
        )
    )
    streams = stream_bytes(drain(read)), stream_bytes(drain(direct))

    # Assert
    assert streams[0] == streams[1]


@pytest.mark.parametrize(
    ("source", "fill", "kept"),
    [
        (HeldSource, "warm", False),
        (HeldSource, True, False),
        (HeldSource, False, False),
        (KeyedSource, "warm", False),
        (KeyedSource, "warm", True),
        (KeyedSource, True, True),
        (KeyedSource, False, True),
    ],
    ids=[
        "unkeyed-warm-scratch",
        "unkeyed-cache-scratch",
        "unkeyed-no-cache",
        "keyed-warm-scratch",
        "keyed-warm-kept",
        "keyed-cache-kept",
        "keyed-no-cache",
    ],
)
def test_build_training_loader_should_draw_from_a_callers_source_what_it_draws_from_tracks(
    corpus, tmp_path, source, fill, kept
):
    """Test a loader over sources of the caller's own.

    Given:
        The corpus's tracks, signals grouped one and two and one
        control; and the same channels each given as a
        `quadrat.sources.SignalSource` of the test's own that answers
        what a track source it holds answers, with or without a key,
        under each choice of ``cache`` that accepts it.
    When:
        A loader is built from each, with one seed, and two epochs are
        drawn from both.
    Then:
        The two streams should hold the same bytes, tensor for tensor,
        and the loaders should keep the same loci.
    """

    # Arrange
    given = arguments(corpus, controls=[corpus.tracks[3]], min_counts=1)
    direct = build(**dict(given, cache_dir=str(tmp_path / "direct")))
    first, second, third, control = (source(track) for track in corpus.tracks[:4])

    # Act
    read = build(
        **dict(
            given,
            signals=[first, [second, third]],
            controls=[control],
            cache=fill,
            cache_dir=str(tmp_path / "own") if kept else False,
        )
    )

    # Assert
    assert read.dataset.n_peaks == direct.dataset.n_peaks
    assert read.dataset.n_negatives == direct.dataset.n_negatives
    assert read.dataset.signal_groups == direct.dataset.signal_groups == (1, 2)
    assert stream_bytes(drain(read)) == stream_bytes(drain(direct))


@pytest.mark.parametrize(
    ("fill", "kept"),
    [("warm", True), (True, True)],
    ids=["warm-kept", "cache-kept"],
)
@pytest.mark.parametrize("label", ["signals", "controls"])
def test_build_training_loader_should_raise_type_error_when_a_source_to_be_keyed_states_no_key(
    corpus, tmp_path, label, fill, kept
):
    """Test the refusal of a source with no key where what is read from it is kept under one.

    Given:
        A signal or a control given as a source of the caller's own
        that states no key, with the cache kept under a ``cache_dir``,
        warmed or not.
    When:
        The loader is built.
    Then:
        It should raise `TypeError` naming the source's class, keeping
        no store and no scratch directory.
    """

    # Arrange
    root = tmp_path / "cache"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    given = arguments(
        corpus,
        controls=[corpus.tracks[3]],
        cache=fill,
        cache_dir=str(root) if kept else False,
        scratch_dir=str(scratch),
    )
    given[label] = [HeldSource(corpus.tracks[0])]

    # Act & assert
    with pytest.raises(TypeError, match="HeldSource states no key"):
        build(**given)
    entries = [path for path in root.iterdir() if path.is_dir()] if root.exists() else []
    assert entries == []
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize("fill", CACHES, ids=CACHE_IDS)
def test_build_training_loader_should_read_through_what_a_source_prepares(
    corpus, tmp_path, fill
):
    """Test that a source is prepared once and read through what `prepare` answers.

    Given:
        The corpus's tracks, signals grouped one and two and one
        control; and the same channels each given as a source that
        reads nothing itself, and whose ``prepare`` answers the track
        source that does, under each choice of ``cache``.
    When:
        A loader is built from each, with one seed, and two epochs are
        drawn from both.
    Then:
        Each source should have been prepared once, with the loader's
        reference and ``verbose`` off, and the two streams should hold
        the same bytes, tensor for tensor.
    """

    # Arrange
    given = arguments(corpus, controls=[corpus.tracks[3]], min_counts=1)
    direct = build(**dict(given, cache_dir=str(tmp_path / "direct")))
    deferred = [DeferredSource(track) for track in corpus.tracks[:4]]

    # Act
    read = build(
        **dict(
            given,
            signals=[deferred[0], [deferred[1], deferred[2]]],
            controls=[deferred[3]],
            cache=fill,
            cache_dir=str(tmp_path / "deferred"),
        )
    )
    batches = drain(read)

    # Assert
    assert [source.prepared for source in deferred] == [[(corpus.fasta, False)]] * 4
    assert stream_bytes(batches) == stream_bytes(drain(direct))


def test_build_training_loader_should_refuse_a_source_prepared_as_other_channels(corpus):
    """Test a source whose `prepare` answers another number of channels.

    Given:
        A source that says it makes one channel and whose ``prepare``
        answers a source of two.
    When:
        The loader is built.
    Then:
        It should raise `ValueError` naming both counts, the groups
        having been laid out from the count the source stated.
    """

    # Arrange
    given = arguments(corpus, signals=[WidenedSource(corpus.tracks[0])], cache_dir=False)

    # Act & assert
    with pytest.raises(ValueError, match="said it makes 1 channels .* which makes 2"):
        build(**given)


@pytest.mark.parametrize("cache", ["warm", True, False])
def test_build_training_loader_should_prepare_the_sources_a_stack_holds(
    alignment_corpus, cache
):
    """Test alignments given inside a stack of sources.

    Given:
        Two unstranded `Alignments` given as one stack, and the same
        two given as a group of two entries.
    When:
        The loader is built over each, under each cache choice.
    Then:
        The stack should be read through what each of its sources
        prepares, and draw the stream the group draws.
    """

    # Arrange
    aggregate = Aggregate(unstranded=True)
    channels = [
        managed.Alignments(bam, aggregate, rasterize="regions")
        for bam in alignment_corpus.bams
    ]
    shared = alignment_arguments(alignment_corpus, cache=cache)
    stacked = dict(shared, signals=[sources.SourceStack(channels)])
    grouped = dict(shared, signals=[channels])

    # Act
    from_stack = stream_bytes(drain(build(**stacked)))
    from_group = stream_bytes(drain(build(**grouped)))

    # Assert
    assert from_stack == from_group


def test_build_training_loader_should_find_the_entry_of_scratch_tracks_again(
    alignment_corpus, tmp_path, monkeypatch
):
    """Test a persisted window cache over tracks piled up into scratch.

    Given:
        An `quadrat.managed.Alignments` with ``track_dir=False`` and a
        named ``cache_dir``, with the scratch root named in the
        environment.
    When:
        The loader is built twice.
    Then:
        ``cache_dir`` should hold one entry, the second build's tracks
        being in another scratch directory and keyed as the first's.
    """

    # Arrange
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("QUADRAT_SCRATCH_DIR", str(scratch))
    entries = tmp_path / "entries"
    given = arguments(
        alignment_corpus,
        signals=[managed.Alignments(alignment_corpus.bams, track_dir=False)],
        cache_dir=str(entries),
    )

    # Act
    first = stream_bytes(drain(build(**given), n_epochs=1))
    second = stream_bytes(drain(build(**given), n_epochs=1))

    # Assert
    assert first == second
    assert len([path for path in entries.iterdir() if path.is_dir()]) == 1
    assert len(list(scratch.iterdir())) == 2
