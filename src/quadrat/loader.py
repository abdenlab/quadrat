"""The training loader: locus files and tracks in, batches out.

Provides `build_training_loader`, which assembles a window cache, a
sampler and a dataset behind a `torch.utils.data.DataLoader`, and
`ALIGNMENT_MODES`, the ways it can read a channel of alignments;
`outlier_mask`, the peak filter it applies; and `auto_fetch_size`,
`sample_nbytes` and `RechunkedLoader`, which move samples between
processes in larger units than a training step consumes.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`. Importing this module
imports ``torch``, which `import quadrat` does not.
"""

import contextlib
import multiprocessing
import os

import numpy
import torch

from quadrat._engine import require_integer
from quadrat.cache import (
    default_cache_dir,
    joint_windows,
    owned_scratch_dir,
    resolve_memory_budget,
    resolve_residency,
    window_cache,
    window_cache_key,
    window_group_sums,
)
from quadrat.dataset import LocusDataset
from quadrat.dynamic import (
    AlignmentWindows,
    FilledWindows,
    group_totals,
    require_alignment_channels,
)
from quadrat.groups import normalize_signal_groups
from quadrat.loci import readable_windows, require_track_contigs, within_counts
from quadrat.managed import (
    alignment_groups,
    managed_track_dir_factory,
    resolve_alignments,
)
from quadrat.rules import as_jitter
from quadrat.sampling import PeakNegativeMixSampler, ShardedEpochSampler
from quadrat.stores import SequenceStore

#: How `build_training_loader` reads a channel given as a
#: `quadrat.managed.Alignments`, provisional until issue #40 replaces the
#: modes with signal sources, in the order its docstring states them:
#: piled up genome-wide ahead of the first batch, the default; counted
#: per window at its first read and kept; or counted per window at every
#: draw.
ALIGNMENT_MODES = ("pileup", "dynamic_cached", "dynamic")

#: How many windows a dynamic loader's totals read at once, which bounds
#: the sites a read holds.
_TOTALS_CHUNK = 1024

#: How many fetches an epoch leaves each prefetch slot, as
#: `auto_fetch_size` states. Fewer, larger fetches amortise the
#: per-transfer cost further, until there are too few of them to keep
#: every slot filled; this many leaves the slots fed.
FETCHES_PER_PREFETCH_SLOT = 10


#: The default ceiling on one fetch, in bytes. Up to ``num_workers *
#: prefetch_factor`` fetches wait between the workers and the
#: consumer, and the consumer holds the fetch its current batch was cut
#: from for as long as it keeps any batch cut from it, a batch being
#: a view; what a `RechunkedLoader` itself holds, its docstring
#: states. So host memory in flight is a small multiple of this, set
#: by the worker count and the prefetch factor rather than by the
#: epoch, wherever one batch is itself within it. Pinning copies each
#: fetch once more on its way to the consumer.
MAX_FETCH_BYTES = 64 * 1024**2


#: The residues a training read encodes as all-zero columns, as
#: `build_training_loader` states under ``sequences``.
_IGNORED_RESIDUES = tuple("QWERYUIOPSDFHJKLZXVBNM")


class RechunkedLoader(object):
    """Hand out a loader's fetches one training batch at a time.

    Wraps a loader whose own batch size, the fetch size, is a whole
    multiple of the batch a consumer wants, and slices each fetch back
    down in order. The batches are exactly those the same sampler
    yields through a loader of the consumer's batch size, tensor for
    tensor, so only the number of transfers changes.

    Each batch is a `list` holding, in the fetch's own order, one
    slice per tensor of the fetch. Each slice shares its fetch's
    storage at the slice's offset, so nothing is copied, and a slice of
    a pinned fetch lies in pinned memory.

    A pass holds one fetch at a time: it lets go of each before it
    pulls the next, so a fetch outlives that pull only through a batch
    the consumer still holds.

    Iterating starts the wrapped loader exactly once per pass. The
    length is the number of batches a pass yields, given that the
    wrapped loader keeps its last partial fetch. Any other attribute is
    the wrapped loader's, ``dataset`` and ``sampler`` included.

    :param loader: The loader to wrap, as a
        `torch.utils.data.DataLoader` whose ``batch_size`` is the fetch
        size, which keeps its last partial fetch, and whose batches are
        sequences of tensors.
    :param batch_size: The batch to hand the consumer, as an integer
        `quadrat._engine.require_integer` takes. Kept as the attribute of
        the same name, beside ``fetch_size`` and ``loader``.
    :raises TypeError: if ``batch_size`` or ``loader``'s
        ``batch_size`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises ValueError: if ``batch_size`` is below ``1``; if
        ``loader`` has no ``batch_size``, as one batching through a
        ``batch_sampler`` has not; if ``loader`` drops its last partial
        fetch; or if ``batch_size`` does not divide the fetch size.

    .. rubric:: Implementation notes

    A transfer from a worker costs a collate, a pickle and a pipe write
    whatever it carries, so moving several batches at once pays that
    once rather than once per batch, while the consumer still steps on
    the batch size it was tuned for.

    A fetch that is not a whole multiple is refused because it would
    leave short batches in the middle of an epoch, and a training loop
    that skips odd-sized batches would then drop data without saying
    so.

    A loader that drops its last partial fetch is refused because it
    drops up to a fetch of samples where a loader of the consumer's
    batch size drops less than a batch, so the stream would differ and
    the length would overstate it.

    Once per pass matters because a sampler may advance its epoch each
    time it is iterated, as `quadrat.sampling.PeakNegativeMixSampler`
    does, so a wrapper that restarted the loader would step the epoch
    out of time with the consumer.
    """

    def __init__(self, loader, batch_size):
        batch_size = require_integer("batch_size", batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1, got {}".format(batch_size))
        fetch_size = getattr(loader, "batch_size", None)
        if fetch_size is None:
            raise ValueError(
                "RechunkedLoader slices the fetches of a loader with a "
                "batch_size, and this one has none; it batches through a "
                "batch_sampler, whose fetches need not be one size"
            )
        fetch_size = require_integer("the wrapped loader's batch_size", fetch_size)
        # Refused for the reason in the notes.
        if getattr(loader, "drop_last", False):
            raise ValueError(
                "RechunkedLoader needs a loader that keeps its last partial "
                "fetch; one with drop_last=True loses up to a fetch of "
                "samples a loader of the batch size would yield"
            )
        if fetch_size % batch_size != 0:
            raise ValueError(
                "fetch size ({}) must be a whole multiple of batch size "
                "({}); anything else leaves short batches mid-epoch".format(
                    fetch_size, batch_size
                )
            )

        self.loader = loader
        self.batch_size = batch_size
        self.fetch_size = fetch_size

    def __getattr__(self, name):
        # Reached only for a name this object does not hold. `loader`
        # is one only while the object is half-built, as under `copy`
        # or `pickle`, and forwarding it would recurse without end.
        if name == "loader":
            raise AttributeError(name)
        return getattr(self.loader, name)

    def __len__(self):
        return -(-len(self.loader.sampler) // self.batch_size)

    def __iter__(self):
        step = self.batch_size
        for fetched in self.loader:
            for start in range(0, len(fetched[0]), step):
                yield [tensor[start : start + step] for tensor in fetched]
            # Let go as the docstring states.
            del fetched


def build_training_loader(
    peaks,
    negatives,
    sequences,
    signals,
    controls=None,
    chroms=None,
    in_window=2114,
    out_window=1000,
    max_jitter=500,
    negative_ratio=0.25,
    reverse_complement=True,
    shuffle=True,
    min_counts=None,
    max_counts=None,
    summits=False,
    exclusion_lists=None,
    random_state=None,
    pin_memory=True,
    num_workers=1,
    batch_size=64,
    verbose=False,
    cache_residency=None,
    cache_dir=None,
    track_dir=None,
    fetch_size=None,
    rank=None,
    world_size=None,
    max_fetch_bytes=MAX_FETCH_BYTES,
    scratch_dir=None,
    timeout=0,
    memory_budget=None,
    alignment_mode="pileup",
):
    """Build the loader that turns locus files and tracks into training batches.

    Nothing is read densely. The loci become windows, the positions
    the tracks hold inside those windows are collected into a
    `quadrat.cache.WindowSignalCache`, or in a dynamic mode read from
    the alignments per window, as **Alignments read per window**
    states, and each sample's tensors are assembled when its batch is
    drawn.

    **Which loci are drawn.** A peak is kept when all of these hold,
    tested in this order, and a negative when the first three do:

    1. its windows lie on its contig, as `quadrat.loci.load_windows`
       marks ``in_bounds``, a peak's being the jitter's margin wider on
       both sides and a negative's not;
    2. `quadrat.loci.exclusion_mask` does not flag it;
    3. its count is within ``min_counts`` and ``max_counts`` as
       `quadrat.loci.within_counts` decides, the count being the total
       of the first signal track over its output window, a peak's
       jitter margin included, as `quadrat.cache.window_group_sums`
       totals it;
    4. `outlier_mask` does not flag it among the peaks still standing,
       on their totals per signal group.

    The first two are the test `quadrat.loci.readable_windows` makes.

    Between the second test and the third,
    `quadrat.loci.require_track_contigs` is applied to the signals and
    to the controls over the contigs of the loci still standing.

    **The persisted entry.** In the ``"pileup"`` mode, the kept
    windows and both caches are read from an entry under ``cache_dir`` where one matches these
    arguments, as `quadrat.cache.window_cache` reads it, and built and
    written there otherwise. A hit runs none of the tests above and
    answers the batches the build it was written by answers.
    `quadrat.cache.window_cache_key` states which arguments decide the
    entry, and `quadrat.cache.default_cache_dir` that nothing here
    reclaims one.

    **Tracks piled up here.** A channel can be given as a
    `quadrat.managed.Alignments` instead of a track. In the ``"pileup"``
    mode, the default, each is piled up
    with `quadrat.pileup_alignments` into an entry under ``track_dir``,
    as `quadrat.managed.managed_tracks` states, or found there from an
    earlier call, before anything above runs, and is then read as the
    tracks it piled up into. An entry is keyed as
    `quadrat.managed.alignments_key` states, and not by the windows,
    so a change to the window geometry, the exclusions, the filters or
    the loci regroups the tracks it finds and piles nothing up again.
    A pileup runs after every refusal below that is made before
    anything is read, and what `quadrat.pileup_alignments` raises for
    it is raised unchanged.

    **Alignments read per window.** ``alignment_mode`` chooses how a
    `quadrat.managed.Alignments` is read. Given the same arguments and
    seed, the three keep the same loci and draw the same batches, byte
    for byte, wherever each builds and draws without a refusal: a
    dynamic mode totals each window as `quadrat.cache.window_group_sums`
    totals the tracks, to the bit, as `quadrat.cache.rows_window_totals`
    states.

    ``"pileup"``
        As above: every alignment is piled up genome-wide before the
        first batch, and the window cache is built from its tracks.
    ``"dynamic_cached"``
        Nothing is piled up ahead of the draws. A window's signal is
        piled up from its alignments the first time it is read, by the
        totals below or at its first draw, over
        its whole width and over that region alone, as
        `quadrat.dynamic.AlignmentWindows` reads it, every window of a
        fetch in one read, and its sites are kept in a store, as
        `quadrat.dynamic.FilledWindows` keeps them; every later draw of
        the window, at any jitter and either orientation, is read from
        the store. One store holds the signals and one the controls,
        under ``cache_dir`` or `quadrat.cache.default_cache_dir` where
        it is ``None``, keyed as `quadrat.dynamic.AlignmentWindows.key`
        states, and found and filled further by a later call over the
        same windows, shared as `quadrat.dynamic.FilledWindows` states;
        ranks on several nodes should each name a ``cache_dir`` of their
        own host's. With ``cache_dir=False`` the stores are made in a scratch directory under
        ``scratch_dir``, removed when this process exits.
    ``"dynamic"``
        Nothing is piled up ahead of the draws and nothing is kept:
        every fetch is piled up from the alignments over its windows'
        regions, as `quadrat.dynamic.AlignmentWindows` reads them, and
        nothing is written, but for the faidx index a reference with
        none has built beside it in every mode, as
        `quadrat.stores.SequenceStore` states.

    In both dynamic modes every channel, signal and control, is an
    `quadrat.managed.Alignments`, a stranded one a group of its own;
    every alignment is indexed; and a midpoint aggregate has a
    ``max_template_length``; all of which are checked before anything
    is read. How far a window's region reaches is read from the
    alignments as `quadrat.dynamic.AlignmentWindows` states, once a
    process at its first read; in ``"dynamic"``, where every draw reads,
    the controls' is read before the first batch too, so loader workers
    inherit it rather than each reading it again. The loci are kept by
    the tests above but the track check, the third and fourth weighing
    totals read from the signal alignments over every peak window, and
    over every negative window too where a count band is given, each
    window once, before the first batch; in the cached mode that read
    fills those windows' signal stores. A record an unspliced
    ``"span"`` refuses is refused at the read that reaches it, which
    for a window the totals do not read is its first draw, in a loader
    worker where there are workers, where ``"pileup"`` refuses it before
    the first batch. Nothing is reused from a window cache entry, and
    loci held in memory are accepted whatever ``cache_dir`` is, a store
    being keyed by its windows rather than by its files. An argument a
    dynamic mode has no use for is ignored, as ``track_dir`` is where
    no channel is an `quadrat.managed.Alignments`: ``track_dir``,
    ``cache_residency`` and ``memory_budget`` in both, and
    ``cache_dir`` and ``scratch_dir`` in ``"dynamic"``.
    ``cache_residency`` and ``memory_budget`` are still checked, as in
    every mode, before the mode is acted on; the others are not looked
    at where they are ignored. Loader workers
    are started with ``forkserver``, or ``spawn`` where there is none,
    as the notes say, so a script that builds a dynamic loader with
    workers must import without side effects, its work under ``if
    __name__ == "__main__":``, as either start method requires. Both
    dynamic modes need the ``pileup`` extra.

    **The batches.** Each is the default collation of what
    `quadrat.dataset.LocusDataset` reads, in the order
    `quadrat.sampling.PeakNegativeMixSampler` plans. Given a
    ``random_state``, the sequence of batches is a function of the
    arguments and the epoch alone: it is the same for any
    ``num_workers`` and any ``fetch_size``, and the same again from a
    loader over the returned ``dataset`` and ``sampler`` whose workers
    do not persist, in a dynamic mode one whose workers are started by
    ``forkserver`` or ``spawn``, as this loader starts its own: a forked
    worker's first read waits forever, as the notes say. Unsharded,
    each pass over the loader is the next epoch.

    **Fetching in bulk.** Workers hand samples over ``fetch_size`` at
    a time, and a `RechunkedLoader` cuts each fetch back into batches,
    which changes how many transfers there are and nothing about the
    batches. By default the fetch size is what `auto_fetch_size`
    chooses for this loader's draws, its workers, the size
    `sample_nbytes` gives a sample and ``max_fetch_bytes``, which one
    fetch exceeds only where one batch does.

    **Sharding.** Given ``rank`` and ``world_size``, the loader draws
    through a `quadrat.sampling.ShardedEpochSampler` over global batches
    of ``batch_size``, which states what each rank reads and that a
    pass reads the epoch its ``set_epoch`` last named: call it on the
    loader's ``sampler`` before each pass. Without them the loader's
    ``sampler`` is the `quadrat.sampling.PeakNegativeMixSampler`, whose
    ``set_epoch`` resumes or pins an epoch.

    A build needs the ``pileup`` extra where `quadrat.loci.load_windows`
    or `quadrat.loci.extract_loci` states it does, and is unsupported
    concurrently in one process, as `quadrat.cache.group_track` states.
    Reading an entry needs neither.

    :param peaks: The peak loci, as `quadrat.loci.load_windows` takes
        them. In the ``"pileup"`` mode a frame can be given only with
        ``cache_dir=False``, an entry being keyed by its files.
    :param negatives: The negative loci, likewise, or ``None`` for
        none, which needs a ``negative_ratio`` of ``0``.
    :param sequences: The reference, as a `str`, `bytes` or
        `os.PathLike`. A letter other than the four bases, in either
        case, reads as an all-zero column; any other character is
        refused, with `ValueError`, by the read of a window that holds
        it, which under workers is a worker's read. Where ``cache_dir``
        is ``False`` and no channel is a `quadrat.managed.Alignments`, a
        reference with no index and nowhere to write one is refused with
        `OSError` by the first read, as `quadrat.stores.SequenceStore`
        states.
    :param signals: The signal tracks, as
        `quadrat.groups.normalize_signal_groups` takes them, each track
        of any shape `quadrat.stores.open_track` accepts, a bigWig
        among them, an in-memory one only with ``cache_dir=False``, or
        a `quadrat.managed.Alignments`, piled up or read per window as
        ``alignment_mode`` chooses, as stated above. A
        bigWig is read as `quadrat.cache.group_track` states and keyed
        as `quadrat.cache.window_cache_key` states.
    :param controls: The control tracks, in the same form, or ``None``
        or empty for none.
    :param chroms: The contigs to keep, as `quadrat.loci.load_windows`
        takes them.
    :param in_window: The input window's width, in bases.
    :param out_window: The output window's width, in bases.
    :param max_jitter: The peaks' jitter, as `quadrat.rules.as_jitter`
        takes it. Negatives are not jittered.
    :param negative_ratio: Negative draws per peak, per epoch.
    :param reverse_complement: Whether to mirror about half the draws.
    :param shuffle: Whether to permute the peak order every epoch.
    :param min_counts: The lowest count a kept locus may have, or
        ``None`` for no floor. On a track of coverage the count is
        what `quadrat.cache.window_group_sums` states, and so is how it
        moves this floor and ``max_counts``.
    :param max_counts: The highest count a kept locus may have, or
        ``None`` for no ceiling.
    :param summits: Whether peaks are centred on their summits, as
        `quadrat.loci.load_windows` takes it. Negatives never are.
    :param exclusion_lists: The exclusions, as
        `quadrat.loci.exclusion_mask` takes them, or ``None`` to
        exclude nothing. In the ``"pileup"`` mode their regions are
        files only, unless ``cache_dir=False``.
    :param random_state: The sampler's seed, or ``None`` to draw one.
    :param pin_memory: Whether the loader pins the batches it yields.
    :param num_workers: How many worker processes read samples; ``0``
        reads in the calling process. Workers persist between epochs.
    :param batch_size: How many samples a batch holds. With
        ``world_size`` it is the global batch, summed over ranks, and
        not the batch this rank's loader yields, which holds
        ``batch_size // world_size``.
    :param verbose: Whether to print the memory budget and where it came
        from, as `quadrat.cache.resolve_memory_budget` prints it; how
        many loci were kept, or that an entry was reused; where the
        window caches are held and why, and how a build of them split
        its work, as `quadrat.cache.window_cache` takes ``verbose``; and
        the progress of any pileup, as `quadrat.pileup_alignments`
        takes ``verbose``; and in the cached dynamic mode, where each
        store is kept.
    :param cache_residency: Where the caches keep their arrays,
        ``"memory"`` or ``"mapped"``, or ``None`` to choose by the rule
        `quadrat.cache.window_cache` states, which weighs the caches'
        size against ``memory_budget``.
    :param cache_dir: The directory holding entries, and in the cached
        dynamic mode its stores, as above; ``None`` for
        `quadrat.cache.default_cache_dir`, or ``False`` to neither
        read nor write one. A build that persists nothing, whether for
        ``False`` or because its entry could not be committed, keeps
        its caches in a scratch directory until the process exits
        where ``cache_residency`` resolves to ``"mapped"``, as
        `quadrat.cache.WindowSignalCache.from_arrays` states.
    :param track_dir: The directory tracks piled up from a
        `quadrat.managed.Alignments` are kept in, or ``None``:
        ``quadrat.cache.default_cache_dir("tracks")``, or where
        ``cache_dir`` is ``False`` a scratch directory removed before
        this returns, as `quadrat.managed.managed_track_dir_factory`
        makes one and states who it belongs to. A ``cache_dir`` that is
        named does not move them.
    :param fetch_size: How many samples a worker hands over at once, a
        whole multiple of the batches the loader yields, or ``None``
        to choose one as above. Equal to that batch, it fetches one
        batch at a time.
    :param rank: This process's rank, counting from ``0``, or ``None``
        not to shard. Given together with ``world_size`` or not at all.
    :param world_size: How many ranks share each global batch, or
        ``None`` not to shard. Above ``1``, every rank has to draw the
        same epochs, so ``random_state`` is required.
    :param max_fetch_bytes: The ceiling on one fetch, in bytes, as
        `auto_fetch_size` takes it, which a fetch size chosen by
        default exceeds only where one batch does. Unused where
        ``fetch_size`` is given.
    :param scratch_dir: Where a build that persists nothing makes its
        scratch directory, as `quadrat.cache.WindowSignalCache.build`
        takes it, and where tracks piled up into a scratch directory, as
        ``track_dir`` states, are kept, as
        `quadrat.managed.managed_track_dir_factory` takes it; and where
        the cached dynamic mode with ``cache_dir=False`` makes its
        stores, as above.
    :param timeout: How long to wait for a fetch from a worker, in
        seconds, as `torch.utils.data.DataLoader` takes it; ``0`` waits
        for as long as it takes.
    :param memory_budget: The bytes this process may use, used as
        given; or ``None`` for the node's budget divided among the ranks
        on this node, both as `quadrat.cache.resolve_memory_budget`
        resolves them. The window cache is built, totalled and held to
        it, as `quadrat.cache.window_cache` takes it. A pileup the
        loader runs is planned against the node's budget, as
        `quadrat.pileup_alignments` states. The dynamic modes ignore it,
        as above.
    :param alignment_mode: How a `quadrat.managed.Alignments` channel is
        read, one of `ALIGNMENT_MODES`, as above: ``"pileup"``,
        ``"dynamic_cached"`` or ``"dynamic"``. Provisional: issue #40
        replaces it with a signal source per channel and one choice of
        whether to cache, so nothing should depend on it outside this
        package.
    :returns: A `RechunkedLoader` whose ``dataset`` is the
        `quadrat.dataset.LocusDataset`, whose ``sampler`` is the
        sampler it draws through, whose ``batch_size`` is the batch it
        yields, this rank's under sharding, and whose length is the
        batches it yields per pass.
    :raises ValueError: if ``signals`` is ``None`` or empty; for a
        group in ``signals`` or ``controls``
        `quadrat.groups.normalize_signal_groups` refuses; if only one of
        ``rank`` and ``world_size`` is given; if ``world_size`` is above
        ``1`` without a ``random_state``; if ``fetch_size`` is not a
        positive whole multiple of the batches the loader yields; for
        anything
        `quadrat.sampling.PeakNegativeMixSampler.validate_arguments`
        refuses by value of ``negative_ratio`` and ``max_jitter``,
        ``negatives`` being ``None`` counting as no negative; for anything
        `quadrat.sampling.ShardedEpochSampler.validate_arguments`
        refuses by value of ``batch_size``, ``rank`` and ``world_size``, not
        sharding counting as rank ``0`` of a world of ``1``; for a
        ``cache_residency`` `quadrat.cache.resolve_residency` refuses;
        if ``memory_budget`` is less than one; where ``memory_budget``
        is ``None``, if ``QUADRAT_MEMORY_BUDGET`` holds a value
        `quadrat.pileup_alignments` refuses;
        for a ``num_workers`` or ``timeout``
        `torch.utils.data.DataLoader` refuses; if a stranded
        `quadrat.managed.Alignments` shares its group with another
        track, as `quadrat.managed.resolve_alignments` refuses it; if no
        peak is kept; if ``negative_ratio`` is positive and no negative
        is kept; or for
        anything `quadrat.loci.load_windows` or
        `quadrat.loci.require_track_contigs` refuses by value. Each of
        these refusals but the last three is made before anything is
        read or keyed, and the last three before anything is grouped or
        a window entry is persisted, though in the ``"pileup"`` mode
        after every `quadrat.managed.Alignments` has been piled up into
        its entry.
        An ``alignment_mode`` outside `ALIGNMENT_MODES` is refused before
        anything is read. In a dynamic mode no track is checked, and
        also refused, before anything is read, is a midpoint aggregate
        with no ``max_template_length``, or an alignment whose header
        cannot be read as a BAM's; the refusals of no peak or no negative
        kept are made once the windows the filters weigh are read and,
        in the cached mode, kept in its stores; and a read of a window
        refuses a record a ``"span"`` aggregate without ``spliced``
        refuses; and a store found under its key that records another,
        as `quadrat.dynamic.FilledWindows.open` refuses it.
        A pileup also refuses a ``QUADRAT_MEMORY_BUDGET`` that
        `quadrat.pileup_alignments` refuses where ``memory_budget`` is
        given, raised as that function raises it, after the pileup's
        entry is keyed.
    :raises TypeError: if ``signals`` or ``controls`` is anything but
        ``None``, a `list` or a `tuple`; if a locus set, an exclusion
        list or a track is held in memory while ``cache_dir`` is not
        ``False``, in the ``"pileup"`` mode; for a ``max_jitter``
        `quadrat.sampling.PeakNegativeMixSampler.validate_arguments`
        refuses by type; for a ``batch_size``, ``rank`` or
        ``world_size``
        `quadrat.sampling.ShardedEpochSampler.validate_arguments`
        refuses by type; if ``in_window``, ``out_window``,
        ``num_workers``, ``max_fetch_bytes`` or ``memory_budget`` is
        not an integer as
        `quadrat._engine.require_integer` takes one; if ``fetch_size``
        or ``random_state`` is given and is not one; if ``track_dir``
        is neither ``None`` nor a path, in the ``"pileup"`` mode; in a
        dynamic mode, if a channel is not a
        `quadrat.managed.Alignments`, before anything is read; or for
        anything
        `quadrat.loci.load_windows` refuses by type. Each is made before
        anything is read or keyed, except the second, which is made as
        the cache is keyed, and the last.
    :raises FileNotFoundError: for a reference, a locus file or an
        exclusion list `quadrat.loci.readable_windows` finds nothing
        at, or a track `quadrat.loci.require_track_contigs` finds
        nothing at, whether or not ``cache_dir`` is ``False``; for an
        alignment of a `quadrat.managed.Alignments` that does not exist;
        in a dynamic mode, for an alignment with no index, before
        anything is read;
        or for a ``scratch_dir`` that does not exist, where a build that
        persists nothing, a pileup into a scratch directory, or a
        cached dynamic mode with ``cache_dir=False``, makes its scratch
        directory there.
    :raises OSError: for a reference `quadrat.cache.window_cache_key`
        refuses, where ``cache_dir`` is not ``False``, one
        `quadrat.managed.alignments_key` refuses, whatever ``cache_dir``
        is, where a channel is a `quadrat.managed.Alignments`, or one
        `quadrat.loci.load_windows` cannot examine; for a track
        `quadrat.stores.open_track` cannot read; for an entry
        `quadrat.managed.managed_tracks` cannot write; or where a build
        that persists nothing, in either residency, cannot make or
        write its scratch directory; and where the cached dynamic mode
        cannot make its stores, as `quadrat.dynamic.FilledWindows.open`
        raises.
    :raises ImportError: if a pileup is needed, or a build needs the
        ``pileup`` extra as stated above, and it is not installed.

    .. rubric:: Implementation notes

    Everything that decides how many loci there are happens before the
    first batch, in the calling process, because the sampler sizes
    every draw of an epoch from the peak count. One peak's
    disagreement about a filter would therefore change every batch.

    The outlier test is over peaks only: negatives are drawn from a
    background set, where an extreme locus is not the same kind of
    problem.

    The track check is placed where `quadrat.loci.extract_loci` places
    it, for the reason its notes give.

    A fetch of one batch is still wrapped, its rechunk an identity, so
    the type returned does not depend on the worker count and the
    epoch size that decide the default fetch.

    Workers persist for the cost of starting one rather than for
    correctness, the epoch being the sampler's and the sampler the
    calling process's.

    A dynamic mode's workers are not forked from the calling process,
    because the calling process has run the engine by then, to total
    the peaks, and a forked child inherits the engine's runtime without
    the threads that run it: its first query waits forever. A worker
    started by ``forkserver`` or ``spawn`` starts its own.

    Sharded, the dataset still holds the
    `quadrat.sampling.PeakNegativeMixSampler`, and resolves each
    ``(epoch, index)`` pair the shard yields against its plan, so the
    shard decides which slots this rank reads and the plan what they
    hold. That is why every rank needs one seed: each plans the epoch
    for itself, and ranks with different seeds would read slices of
    different epochs.
    """

    if (rank is None) != (world_size is None):
        raise ValueError(
            "rank and world_size are given together or not at all; got "
            "rank={!r} and world_size={!r}".format(rank, world_size)
        )
    for label, value in (
        ("in_window", in_window),
        ("out_window", out_window),
        ("num_workers", num_workers),
        ("max_fetch_bytes", max_fetch_bytes),
    ):
        require_integer(label, value)
    if random_state is not None:
        require_integer("random_state", random_state)
    # Refused for the reason in the notes.
    if world_size is not None and world_size > 1 and random_state is None:
        raise ValueError(
            "a world_size of {} needs a random_state every rank shares; "
            "without one each rank draws its own seed and reads a slice "
            "of a different epoch".format(world_size)
        )
    PeakNegativeMixSampler.validate_arguments(
        negative_ratio, max_jitter, 0 if negatives is None else None
    )
    jitter = as_jitter(max_jitter)
    ShardedEpochSampler.validate_arguments(
        batch_size,
        0 if rank is None else rank,
        1 if world_size is None else world_size,
    )
    step = batch_size // (1 if world_size is None else world_size)
    if fetch_size is not None:
        fetch_size = require_integer("fetch_size", fetch_size)
        if fetch_size < 1 or fetch_size % step != 0:
            raise ValueError(
                "fetch_size must be a positive whole multiple of the {} samples "
                "a batch holds here, got {!r}".format(step, fetch_size)
            )
    resolve_residency(cache_residency)
    if alignment_mode not in ALIGNMENT_MODES:
        raise ValueError(
            "alignment_mode is one of {}, got {!r}.".format(
                ", ".join(repr(mode) for mode in ALIGNMENT_MODES), alignment_mode
            )
        )
    dynamic = alignment_mode != "pileup"
    memory_budget = resolve_memory_budget(memory_budget, world_size, verbose=verbose)
    # A loader over nothing, for the refusals `torch.utils.data.DataLoader`
    # makes of these two, so they come before the build and not after.
    torch.utils.data.DataLoader((), num_workers=num_workers, timeout=timeout)
    signal_tracks, signal_groups = normalize_signal_groups(signals)
    control_tracks, control_groups = normalize_signal_groups(controls)
    if not signal_tracks:
        raise ValueError("signals is required; there is nothing to predict")
    if not control_tracks:
        control_tracks, control_groups = None, None
    if dynamic:
        signal_groups = _alignment_group_sizes("signals", signal_tracks, signal_groups)
        if control_tracks is not None:
            control_groups = _alignment_group_sizes(
                "controls", control_tracks, control_groups
            )
    if negatives is None:
        negatives = []
    # Walked more than once below, by the key and by each locus set.
    if chroms is not None and not isinstance(chroms, (str, bytes)):
        chroms = list(chroms)

    def readable(loci, widening, centred):
        windows, keep = readable_windows(
            loci,
            sequences,
            in_window,
            out_window,
            chroms=chroms,
            summits=centred,
            max_jitter=widening,
            exclusion_lists=exclusion_lists,
        )
        return windows.filter(keep)

    def kept(peak_windows, negative_windows, count_totals, pooled_totals):
        if min_counts is not None or max_counts is not None:
            peak_windows, negative_windows = (
                windows.filter(
                    within_counts(count_totals(windows), min_counts, max_counts)
                )
                for windows in (peak_windows, negative_windows)
            )
        outliers = outlier_mask(pooled_totals(peak_windows))
        peak_windows = peak_windows.filter(~outliers.numpy())
        # Refused here, ahead of the grouping and the commit, so a
        # configuration that keeps nothing persists no entry.
        if len(peak_windows) == 0:
            raise ValueError(
                "no peak is kept by the filters; there is nothing to draw from"
            )
        PeakNegativeMixSampler.validate_arguments(
            negative_ratio, jitter, len(negative_windows)
        )
        return peak_windows, negative_windows, int(outliers.sum())

    def kept_windows():
        peak_windows = readable(peaks, jitter, summits)
        negative_windows = readable(negatives, 0, False)

        on = sorted(
            set(peak_windows["chrom"].to_list())
            | set(negative_windows["chrom"].to_list())
        )
        require_track_contigs(on, signal_tracks, "signals")
        if control_tracks is not None:
            require_track_contigs(on, control_tracks, "controls")

        return kept(
            peak_windows,
            negative_windows,
            lambda windows: window_group_sums(
                windows, signal_tracks[:1], [1], memory_budget=memory_budget
            )[:, 0].numpy(),
            lambda windows: window_group_sums(
                windows, signal_tracks, signal_groups, memory_budget=memory_budget
            ),
        )

    key = None
    if dynamic:
        # A scratch store is removed at once if the build fails, and
        # otherwise kept until the process exits, as `owned_scratch_dir`
        # states.
        with contextlib.ExitStack() as stack:
            store_dir = None
            if alignment_mode == "dynamic_cached":
                if cache_dir is False:
                    store_dir = stack.enter_context(owned_scratch_dir(scratch_dir))
                elif cache_dir is None:
                    store_dir = default_cache_dir()
                else:
                    store_dir = os.fspath(cache_dir)
            peak_windows, negative_windows, signal_cache, control_cache, n_outliers = (
                _dynamic_windows(
                    readable(peaks, jitter, summits),
                    readable(negatives, 0, False),
                    kept,
                    signal_tracks,
                    signal_groups,
                    control_tracks,
                    sequences,
                    store_dir,
                    verbose,
                )
            )
    else:
        # The default the docstring states: scratch, i.e., `None` to the
        # block below, only where nothing persists.
        if track_dir is None and cache_dir is not False:
            track_dir = default_cache_dir("tracks")
        # Every track is read by the end of the block, so tracks piled up
        # into a scratch directory are not needed past it.
        with managed_track_dir_factory(track_dir, scratch_dir) as track_dir_factory:
            (signal_tracks, signal_groups), (control_tracks, control_groups) = (
                resolve_alignments(
                    [(signal_tracks, signal_groups), (control_tracks, control_groups)],
                    sequences,
                    track_dir_factory,
                    verbose=verbose,
                )
            )
            if cache_dir is not False:
                key = window_cache_key(
                    signal_tracks,
                    sequences,
                    peaks,
                    negatives,
                    chroms=chroms,
                    in_window=in_window,
                    out_window=out_window,
                    max_jitter=jitter,
                    summits=summits,
                    exclusion_lists=exclusion_lists,
                    min_counts=min_counts,
                    max_counts=max_counts,
                    signal_groups=signal_groups,
                    controls=control_tracks,
                    control_groups=control_groups,
                )
            peak_windows, negative_windows, signal_cache, control_cache, n_outliers = (
                window_cache(
                    key,
                    kept_windows,
                    signal_tracks,
                    control_tracks,
                    cache_dir=None if cache_dir is False else cache_dir,
                    residency=cache_residency,
                    scratch_dir=scratch_dir,
                    verbose=verbose,
                    memory_budget=memory_budget,
                    world_size=world_size,
                )
            )

    if verbose and n_outliers is not None:
        print(
            "\nTraining Peaks: {} ({} dropped as outliers)".format(
                len(peak_windows), n_outliers
            )
        )
        print("Training Negatives: {}".format(len(negative_windows)))
    elif verbose:
        print(
            "\nReusing the window cache at {}".format(
                os.path.join(cache_dir or default_cache_dir(), key)
            )
        )

    sampler = PeakNegativeMixSampler(
        n_peaks=len(peak_windows),
        n_negatives=len(negative_windows),
        negative_ratio=negative_ratio,
        max_jitter=jitter,
        reverse_complement=reverse_complement,
        shuffle=shuffle,
        random_state=random_state,
    )
    dataset = LocusDataset(
        peak_windows,
        negative_windows,
        SequenceStore(sequences, ignore=_IGNORED_RESIDUES),
        signal_cache,
        in_window,
        out_window,
        control_cache=control_cache,
        signal_groups=signal_groups,
        control_groups=control_groups,
        sampler=sampler,
    )

    draws = sampler
    if world_size is not None:
        draws = ShardedEpochSampler(
            len(dataset), batch_size, rank=rank, world_size=world_size
        )
    if fetch_size is None:
        fetch_size = auto_fetch_size(
            len(draws),
            step,
            num_workers,
            sample_nbytes(dataset),
            max_fetch_bytes=max_fetch_bytes,
        )

    loader = torch.utils.data.DataLoader(
        dataset,
        sampler=draws,
        batch_size=int(fetch_size),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        timeout=timeout,
        # Workers that never inherit the engine; the notes say why.
        multiprocessing_context=(
            _engine_free_context() if dynamic and num_workers > 0 else None
        ),
    )
    return RechunkedLoader(loader, step)


def outlier_mask(group_counts, quantile=0.99, scale=1.2):
    """Return which loci are extreme in any one signal group.

    A locus is flagged when its count in some group is strictly above
    ``scale`` times that group's ``quantile`` over all the loci. Each
    group has its own ceiling and the flags are OR-ed over groups.

    :param group_counts: The total signal per locus per group, as a
        floating `torch.Tensor` of shape ``(loci, groups)``, e.g., from
        `quadrat.cache.window_group_sums`.
    :param quantile: The quantile each group's ceiling is taken from,
        in ``[0, 1]``.
    :param scale: The multiplier applied to that quantile.
    :returns: A boolean `torch.Tensor` of shape ``(loci,)``, true where
        the locus is an outlier. Empty for no loci.

    .. rubric:: Implementation notes

    One ceiling over the groups' total would let a high-coverage
    modality set it for a quiet one read beside it, e.g., a stranded
    factor two orders of magnitude above an accessibility track would
    decide the filter for both.
    """

    if group_counts.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool)
    thresholds = torch.quantile(group_counts, quantile, dim=0) * scale
    return (group_counts > thresholds).any(dim=1)


def auto_fetch_size(
    n_draws,
    batch_size,
    num_workers,
    bytes_per_sample,
    prefetch_factor=2,
    max_fetch_bytes=MAX_FETCH_BYTES,
):
    """Return how many samples a loader should fetch per transfer.

    Always a whole multiple of ``batch_size``, so a `RechunkedLoader`
    can slice it back down, and ``batch_size`` itself wherever fetching
    in bulk cannot help: with no workers, there being no transfer to
    amortise, or with too few draws to divide.

    The multiple is the largest that still leaves an epoch
    `FETCHES_PER_PREFETCH_SLOT` fetches for each of the ``num_workers *
    prefetch_factor`` prefetch slots and keeps one fetch within
    ``max_fetch_bytes``. It is never less than ``1``, so a single batch
    larger than the ceiling is still fetched whole.

    :param n_draws: How many samples one epoch holds.
    :param batch_size: The batch the consumer steps on.
    :param num_workers: How many worker processes the loader runs.
    :param bytes_per_sample: The size of one sample's tensors, in
        bytes, as `sample_nbytes` gives it.
    :param prefetch_factor: How many fetches each worker keeps ready,
        as `torch.utils.data.DataLoader` takes it, ``None`` included,
        which is ``2`` as it is to torch.
    :param max_fetch_bytes: The ceiling on one fetch, in bytes.
    :returns: The fetch size, as an `int`.
    :raises TypeError: if any argument but a ``None``
        ``prefetch_factor`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    """

    n_draws, batch_size, num_workers, bytes_per_sample, max_fetch_bytes = (
        require_integer(label, value)
        for label, value in (
            ("n_draws", n_draws),
            ("batch_size", batch_size),
            ("num_workers", num_workers),
            ("bytes_per_sample", bytes_per_sample),
            ("max_fetch_bytes", max_fetch_bytes),
        )
    )
    # `None` is what a loader without workers holds, and torch's own
    # default for one with them.
    prefetch_factor = (
        2
        if prefetch_factor is None
        else require_integer("prefetch_factor", prefetch_factor)
    )
    if num_workers <= 0 or n_draws <= 0:
        return batch_size

    n_batches = n_draws // batch_size
    budget = max(1, num_workers * prefetch_factor * FETCHES_PER_PREFETCH_SLOT)
    multiple = max(1, n_batches // budget)

    by_memory = max(1, int(max_fetch_bytes // (bytes_per_sample * batch_size)))
    return int(min(multiple, by_memory) * batch_size)


def sample_nbytes(dataset):
    """Return how many bytes one sample of a dataset occupies once collated.

    Taken from the shapes and dtypes of the tensors
    `quadrat.dataset.LocusDataset` reads rather than from a sample, so
    nothing is read; the label collates to one ``int64``.

    :param dataset: A `quadrat.dataset.LocusDataset` over a
        `quadrat.stores.SequenceStore` of the four bases and caches
        that report ``n_channels``, as `build_training_loader` builds
        one.
    :returns: The size, as an `int`.
    """

    floats = dataset.signal_cache.n_channels * dataset.out_window
    if dataset.control_cache is not None:
        floats += dataset.control_cache.n_channels * dataset.in_window
    return int(
        4 * dataset.in_window * torch.int8.itemsize
        + floats * torch.float32.itemsize
        + torch.int64.itemsize
    )


def _alignment_group_sizes(label, tracks, group_sizes):
    """The channel group sizes a specification read per window reads as.

    Every track must be a `quadrat.managed.Alignments` that
    `quadrat.dynamic.require_alignment_channels` accepts, and a stranded
    one is a group of its own, as `quadrat.managed.alignment_groups`
    refuses it otherwise; each group is as wide as the channels its
    alignments make. Nothing is read.
    """

    require_alignment_channels(tracks, label)
    return [
        sum(track.n_channels for track in group)
        for group in alignment_groups(tracks, group_sizes)
    ]


def _engine_free_context():
    """A start method whose workers inherit no engine runtime: ``forkserver`` where there is one."""

    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context(
        "forkserver" if "forkserver" in methods else "spawn"
    )


def _dynamic_windows(
    peak_windows,
    negative_windows,
    kept,
    signals,
    signal_groups,
    controls,
    sequences,
    store_dir,
    verbose,
):
    """The kept windows and their readers, for a loader reading alignments per window.

    ``kept`` is `build_training_loader`'s filter over the readable
    windows, given their totals as the readers' ``read`` answers them,
    each window read once however many filters weigh it, `_TOTALS_CHUNK`
    windows at a time. ``store_dir`` is where the readers keep their stores, or
    ``None`` to keep nothing and read every draw from the alignments.

    :returns: ``(peak_windows, negative_windows, signal_reader,
        control_reader, n_outliers)``, the fourth ``None`` without
        controls.
    """

    # Each window's row of the readers below, carried through the
    # filters; negatives follow the peaks, as `joint_windows` lays
    # them out.
    peak_windows = peak_windows.with_row_index("_row")
    negative_windows = negative_windows.with_row_index("_row", offset=len(peak_windows))
    joint = joint_windows(peak_windows, negative_windows)

    def reader(channels, bound_columns, kind):
        windows = AlignmentWindows(
            channels,
            sequences,
            joint["chrom"].to_list(),
            joint[bound_columns[0]].to_numpy(),
            joint[bound_columns[1]].to_numpy(),
        )
        if store_dir is None:
            return windows
        store = FilledWindows.open(windows, store_dir)
        if verbose:
            print("Keeping each window's {} sites at {}".format(kind, store.root))
        return store

    signal_reader = reader(signals, ("sig_start", "sig_end"), "signal")
    control_reader = (
        None if controls is None else reader(controls, ("in_start", "in_end"), "control")
    )
    if store_dir is None and control_reader is not None:
        # Read here, where every draw needs it, so the workers' copies
        # inherit it; the signals' is read by the totals below.
        control_reader.reaches()

    # Each window's per-channel totals, read once and shared by the
    # count band and the outlier mask.
    read = numpy.zeros((len(joint), signal_reader.n_channels), dtype=numpy.float64)
    filled = numpy.zeros(len(joint), dtype=bool)

    def totals(windows):
        rows = windows["_row"].to_numpy().astype(numpy.int64)
        missing = rows[~filled[rows]]
        for first in range(0, len(missing), _TOTALS_CHUNK):
            chunk = missing[first : first + _TOTALS_CHUNK]
            for row, (_, row_totals) in zip(chunk, signal_reader.read(chunk)):
                read[row] = row_totals
            filled[chunk] = True
        return read[rows]

    peak_windows, negative_windows, n_outliers = kept(
        peak_windows,
        negative_windows,
        lambda windows: totals(windows)[:, 0].astype(numpy.float32),
        lambda windows: group_totals(totals(windows), signal_groups),
    )
    picked = numpy.concatenate(
        [peak_windows["_row"].to_numpy(), negative_windows["_row"].to_numpy()]
    )
    return (
        peak_windows.drop("_row"),
        negative_windows.drop("_row"),
        signal_reader.subset(picked),
        None if control_reader is None else control_reader.subset(picked),
        n_outliers,
    )
