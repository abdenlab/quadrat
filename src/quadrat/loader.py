"""The training loader: locus files and signal sources in, batches out.

Provides `build_training_loader`, which assembles a sampler, a dataset
and readers of its signal sources behind a
`torch.utils.data.DataLoader`, and `CACHE_FILLS`, the ways it can fill
a window cache; `outlier_mask`, the peak filter it applies; and
`auto_fetch_size`, `sample_nbytes` and `RechunkedLoader`, which move
samples between processes in larger units than a training step
consumes.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`. Importing this module
imports ``torch``, which `import quadrat` does not.
"""

import contextlib
import multiprocessing
import os
import sys

import numpy
import torch

from quadrat._engine import require_integer
from quadrat.cache import (
    default_cache_dir,
    joint_windows,
    owned_scratch_dir,
    pooled_totals,
    resolve_memory_budget,
    resolve_residency,
    source_totals,
    window_cache,
    window_cache_key,
)
from quadrat.dataset import LocusDataset
from quadrat.dynamic import FilledWindows, SourceWindows
from quadrat.groups import normalize_signal_groups
from quadrat.loci import readable_windows, require_track_contigs, within_counts
from quadrat.rules import as_jitter
from quadrat.sampling import PeakNegativeMixSampler, ShardedEpochSampler
from quadrat.sources import SignalSource, as_sources
from quadrat.stores import SequenceStore

#: When `build_training_loader` fills its window cache, where it keeps
#: one, in the order its docstring states them: every window before the
#: first batch, the default, or each window as it is first read.
CACHE_FILLS = ("eager", "on_draw")

#: How many windows a loader filling its stores as it draws totals at
#: once, which bounds the sites a read holds on their way into a store.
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
    fetch_size=None,
    rank=None,
    world_size=None,
    max_fetch_bytes=MAX_FETCH_BYTES,
    scratch_dir=None,
    timeout=0,
    memory_budget=None,
    cache="eager",
):
    """Build the loader that turns locus files and signal sources into training batches.

    Nothing is read densely. The loci become windows, each channel is
    read through a signal source, and each sample's tensors are
    assembled when its batch is drawn: from a
    `quadrat.cache.WindowSignalCache` holding the positions the sources
    hold inside the windows, or from the sources themselves, as
    ``cache`` chooses.

    **Sources.** Each entry of ``signals`` and ``controls`` is a
    `quadrat.sources.SignalSource`, built by the caller with whatever
    arguments apply to it: a `quadrat.sources.TrackSource`, a
    `quadrat.sources.BigWigSource`, a `quadrat.managed.Alignments`, or
    the caller's own. A path or an in-memory frame is shorthand for the
    built-in source of what it is, as `quadrat.sources.as_source` reads
    it. Nothing here depends on what a source reads from, and no
    argument of this function applies to one kind of source alone. A
    source of several channels, as a stranded
    `quadrat.managed.Alignments` is, is a group of its own. Each source
    is prepared, as `quadrat.sources.SignalSource.prepare` states, once,
    in order, signals first, after every refusal below that is made
    before anything is read; a `quadrat.managed.Alignments` piled up
    whole is piled up then, and what `quadrat.pileup_alignments` raises
    for it is raised unchanged.

    **The window cache.** ``cache`` is the one choice made here about
    how signal is read, and it is the same choice whatever the sources.
    Given the same arguments and seed, the three keep the same loci and
    draw the same batches, byte for byte, wherever each builds and
    draws without a refusal.

    ``"eager"``
        The default. Every kept window is read from the sources before
        the first batch, into a `quadrat.cache.WindowSignalCache` for
        the signals and one for the controls, and every draw is served
        from them. The kept windows and both caches are read from an
        entry under ``cache_dir`` where one matches these arguments, as
        `quadrat.cache.window_cache` reads it, and built and written
        there otherwise. A hit runs none of the tests below, reads no
        source, and answers the batches the build it was written by
        answers; the sources are still prepared first, an entry being
        keyed by what they prepare as, so a
        `quadrat.managed.Alignments` piled up whole finds its tracks or
        piles them up, hit or not. `quadrat.cache.window_cache_key` states which
        arguments decide the entry, and `quadrat.cache.default_cache_dir`
        that nothing here reclaims one. ``cache_residency`` and
        ``memory_budget`` say where the caches are held and what a
        build may hold, as `quadrat.cache.window_cache` states.
    ``"on_draw"``
        Nothing is read ahead of the draws but the totals the tests
        below weigh. A window is read from the sources the first time
        it is read at all, by those totals or at its first draw, every
        window of a fetch in one read, and its sites are kept in a
        store, as `quadrat.dynamic.FilledWindows` keeps them; every
        later draw of the window, at any jitter and either orientation,
        is served from the store. One store holds the signals and one
        the controls, under ``cache_dir`` or
        `quadrat.cache.default_cache_dir` where it is ``None``, keyed
        as `quadrat.dynamic.SourceWindows.key` states, and found and
        filled further by a later call over the same windows, shared as
        `quadrat.dynamic.FilledWindows` states; ranks on several nodes
        should each name a ``cache_dir`` of their own host's. With
        ``cache_dir=False`` the stores are made in a scratch directory
        under ``scratch_dir``, removed when this process exits. A store
        is on disk and is read through the page cache, so
        ``cache_residency`` and ``memory_budget`` decide nothing about
        it; both are still checked.
    ``False``
        No cache: every fetch is read from the sources, as
        `quadrat.dynamic.SourceWindows` reads it, and nothing is kept.
        ``cache_dir``, ``scratch_dir``, ``cache_residency`` and
        ``memory_budget`` then decide nothing; the last two are still
        checked. Nothing is written here, but for the faidx index a
        reference with none has built beside it, as
        `quadrat.stores.SequenceStore` states, and whatever a source
        writes of its own.

    Where a window is read as it is drawn, i.e., under ``"on_draw"`` and
    ``False``, a refusal a source makes at a read is made at the read
    that reaches it, which for a window the totals do not read is its
    first draw, in a loader worker where there are workers. Loader
    workers are then started with ``spawn`` on macOS and ``forkserver``
    elsewhere, ``spawn`` where there is no ``forkserver``, as the notes
    say, so a script that builds such a loader with workers must import
    without side effects, its work under ``if __name__ ==
    "__main__":``, as either start method requires. Loci held in memory are then accepted whatever
    ``cache_dir`` is, a store being keyed by its windows rather than by
    its files, but every source must state a key under ``"on_draw"``.

    **Which loci are drawn.** A peak is kept when all of these hold,
    tested in this order, and a negative when the first three do:

    1. its windows lie on its contig, as `quadrat.loci.load_windows`
       marks ``in_bounds``, a peak's being the jitter's margin wider on
       both sides and a negative's not;
    2. `quadrat.loci.exclusion_mask` does not flag it;
    3. its count is within ``min_counts`` and ``max_counts`` as
       `quadrat.loci.within_counts` decides, the count being the total
       of the first signal channel over its output window, a peak's
       jitter margin included, as its source totals it;
    4. `outlier_mask` does not flag it among the peaks still standing,
       on their totals per signal group, as
       `quadrat.cache.pooled_totals` pools them.

    The first two are the test `quadrat.loci.readable_windows` makes.

    Between the second test and the third,
    `quadrat.loci.require_track_contigs` is applied to the signals and
    to the controls over the contigs of the loci still standing.

    Unless an eager entry is found, the totals are read from the
    sources before the first batch: over every peak window, and over
    every negative window too where a count band is given. Under ``"on_draw"`` they are read through the
    stores, which keeps those windows' signal sites.

    **The batches.** Each is the default collation of what
    `quadrat.dataset.LocusDataset` reads, in the order
    `quadrat.sampling.PeakNegativeMixSampler` plans. Given a
    ``random_state``, the sequence of batches is a function of the
    arguments and the epoch alone: it is the same for any
    ``num_workers`` and any ``fetch_size``, and the same again from a
    loader over the returned ``dataset`` and ``sampler`` whose workers
    do not persist and, where windows are read as they are drawn, are
    started by ``spawn`` on macOS and ``forkserver`` elsewhere, as this
    loader starts its own. Unsharded, each pass over the loader is the next
    epoch.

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
    states it does, and where a source does, as
    `quadrat.managed.Alignments` does. Reading an entry needs the
    extra only where preparing a source does.

    :param peaks: The peak loci, as `quadrat.loci.load_windows` takes
        them. Under ``cache="eager"`` a frame can be given only with
        ``cache_dir=False``, an entry being keyed by its files.
    :param negatives: The negative loci, likewise, or ``None`` for
        none, which needs a ``negative_ratio`` of ``0``.
    :param sequences: The reference, as a `str`, `bytes` or
        `os.PathLike`. A letter other than the four bases, in either
        case, reads as an all-zero column; any other character is
        refused, with `ValueError`, by the read of a window that holds
        it, which under workers is a worker's read. Where nothing
        indexes it sooner, a reference with no index and nowhere to
        write one is refused with `OSError` by the first read, as
        `quadrat.stores.SequenceStore` states.
    :param signals: The signal channels, as
        `quadrat.groups.normalize_signal_groups` takes them, each a
        source or shorthand for one, as stated above. A source with no
        key, an in-memory frame among them, can be given under
        ``cache="eager"`` only with ``cache_dir=False``, and not at all
        under ``"on_draw"``.
    :param controls: The control channels, in the same form, or
        ``None`` or empty for none.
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
        ``None`` for no floor. On a channel of coverage the count is
        what `quadrat.cache.window_group_sums` states, and so is how it
        moves this floor and ``max_counts``.
    :param max_counts: The highest count a kept locus may have, or
        ``None`` for no ceiling.
    :param summits: Whether peaks are centred on their summits, as
        `quadrat.loci.load_windows` takes it. Negatives never are.
    :param exclusion_lists: The exclusions, as
        `quadrat.loci.exclusion_mask` takes them, or ``None`` to
        exclude nothing. Under ``cache="eager"`` their regions are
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
        its work, as `quadrat.cache.window_cache` takes ``verbose``;
        what each source prints as it is prepared, as
        `quadrat.sources.SignalSource.prepare` takes ``verbose``; and
        under ``"on_draw"``, where each store is kept.
    :param cache_residency: Where the eagerly filled caches keep their
        arrays, ``"memory"`` or ``"mapped"``, or ``None`` to choose by
        the rule `quadrat.cache.window_cache` states, which weighs the
        caches' size against ``memory_budget``.
    :param cache_dir: The directory holding entries, and under
        ``"on_draw"`` the stores, as above; ``None`` for
        `quadrat.cache.default_cache_dir`, or ``False`` to read none
        and persist none, ``"on_draw"`` then keeping its stores in a
        scratch directory, as above. An eager build that persists nothing,
        whether for ``False`` or because its entry could not be
        committed, keeps its caches in a scratch directory until the
        process exits where ``cache_residency`` resolves to
        ``"mapped"``, as `quadrat.cache.WindowSignalCache.from_arrays`
        states.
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
    :param scratch_dir: Where an eager build that persists nothing
        makes its scratch directory, as
        `quadrat.cache.WindowSignalCache.build` takes it; and where
        ``"on_draw"`` with ``cache_dir=False`` makes its stores, as
        above.
    :param timeout: How long to wait for a fetch from a worker, in
        seconds, as `torch.utils.data.DataLoader` takes it; ``0`` waits
        for as long as it takes.
    :param memory_budget: The bytes this process may use, used as
        given; or ``None`` for the node's budget divided among the ranks
        on this node, both as `quadrat.cache.resolve_memory_budget`
        resolves them. An eagerly filled cache is built, totalled and
        held to it, as `quadrat.cache.window_cache` takes it.
    :param cache: When the window cache is filled, one of `CACHE_FILLS`,
        ``"eager"`` or ``"on_draw"``, or ``False`` to keep none, as
        above.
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
        for a ``cache`` that is neither one of `CACHE_FILLS` nor
        ``False``; if ``memory_budget`` is less than one; where
        ``memory_budget`` is ``None``, if ``QUADRAT_MEMORY_BUDGET``
        holds a value `quadrat.pileup_alignments` refuses; for a
        ``num_workers`` or ``timeout`` `torch.utils.data.DataLoader`
        refuses; if a source of several channels shares its group with
        another; if a source is prepared as one of another number of
        channels; if no peak is kept; if ``negative_ratio`` is positive
        and no negative is kept; or for anything
        `quadrat.loci.load_windows` or
        `quadrat.loci.require_track_contigs` refuses by value. Each of
        these refusals but the last four is made before anything is
        read, keyed or prepared. That of a source prepared as another
        number of channels is made as the source is prepared, and the
        last three before anything is grouped or a window entry is
        persisted, though after every source is prepared, and under
        ``"on_draw"`` after the windows the filters weigh are kept in
        the stores. Also whatever a
        source refuses by value when it is prepared, as
        `quadrat.managed.Alignments.prepare` states for one, or read;
        and a store found under its key that records another, as
        `quadrat.dynamic.FilledWindows.open` refuses it.
    :raises TypeError: if ``signals`` or ``controls`` is anything but
        ``None``, a `list` or a `tuple`; if a locus set, an exclusion
        list or a source with no key is given under ``cache="eager"``
        while ``cache_dir`` is not ``False``, or a source with no key
        under ``"on_draw"``; for a ``max_jitter``
        `quadrat.sampling.PeakNegativeMixSampler.validate_arguments`
        refuses by type; for a ``batch_size``, ``rank`` or
        ``world_size``
        `quadrat.sampling.ShardedEpochSampler.validate_arguments`
        refuses by type; if ``in_window``, ``out_window``,
        ``num_workers``, ``max_fetch_bytes`` or ``memory_budget`` is
        not an integer as
        `quadrat._engine.require_integer` takes one; if ``fetch_size``
        or ``random_state`` is given and is not one; for an entry of
        ``signals`` or ``controls`` `quadrat.sources.as_source`
        refuses; or for anything `quadrat.loci.load_windows` refuses by
        type. Each is made before anything is read or keyed, except
        those of a key, which are made as the cache or a store is
        keyed, that of an entry that is no source, which is made where
        it is first read or keyed, and the last.
    :raises FileNotFoundError: for a reference, a locus file or an
        exclusion list `quadrat.loci.readable_windows` finds nothing
        at, or a track `quadrat.sources.as_source` finds nothing at,
        whether or not ``cache_dir`` is ``False``; for an alignment a
        `quadrat.managed.Alignments` cannot find when it is prepared,
        or one read by region that has no index;
        or for a ``scratch_dir`` that does not exist, where an eager
        build that persists nothing, or ``"on_draw"`` with
        ``cache_dir=False``, makes its scratch directory there.
    :raises OSError: for a reference `quadrat.cache.window_cache_key`
        refuses, under ``cache="eager"`` where ``cache_dir`` is not
        ``False``, or one `quadrat.loci.load_windows` cannot examine;
        for a track `quadrat.sources.as_source` cannot read; for
        whatever a source cannot read or write as it is prepared, as
        `quadrat.managed.managed_tracks` states for an entry of tracks;
        where an eager build that persists nothing, in either
        residency, cannot make or write its scratch directory; and
        where ``"on_draw"`` cannot make its stores, as
        `quadrat.dynamic.FilledWindows.open` raises.
    :raises ImportError: if the ``pileup`` extra is needed, as stated
        above, and is not installed.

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

    Workers that read sources are not forked from the calling process,
    because the calling process has read the sources by then, to total
    the peaks, and whatever a source runs to read, e.g., the engine an
    `quadrat.managed.Alignments` read by region runs, may leave threads
    a forked child inherits the state of and not the threads
    themselves: its first read waits forever. A worker started by
    ``forkserver`` or ``spawn`` starts its own. On macOS it is
    ``spawn``: a ``forkserver`` server imports the calling script, and
    forks every worker from itself, so where the script imports polars
    at the top, the server has initialised what the Objective-C runtime
    refuses to fork, and every worker crashes at its start. Without a cache the
    calling process also reads one control window before the workers
    start, so whatever a control source learns at its first read, as
    `quadrat.sources.SignalSource` states a source may, is learnt once
    and copied rather than learnt again by every worker; the signals'
    is learnt by the totals.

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
    if cache is not False and cache not in CACHE_FILLS:
        raise ValueError(
            "cache is one of {}, or False to keep none; got {!r}.".format(
                ", ".join(repr(fill) for fill in CACHE_FILLS), cache
            )
        )
    memory_budget = resolve_memory_budget(memory_budget, world_size, verbose=verbose)
    # A loader over nothing, for the refusals `torch.utils.data.DataLoader`
    # makes of these two, so they come before the build and not after.
    torch.utils.data.DataLoader((), num_workers=num_workers, timeout=timeout)
    signal_channels, signal_groups = normalize_signal_groups(signals)
    control_channels, control_groups = normalize_signal_groups(controls)
    if not signal_channels:
        raise ValueError("signals is required; there is nothing to predict")
    if not control_channels:
        control_channels, control_groups = None, None
    signal_groups = _group_widths(signal_channels, signal_groups)
    if control_channels is not None:
        control_groups = _group_widths(control_channels, control_groups)
    if negatives is None:
        negatives = []
    # Walked more than once below, by the key and by each locus set.
    if chroms is not None and not isinstance(chroms, (str, bytes)):
        chroms = list(chroms)

    # After every refusal above, as the docstring states.
    signal_channels = _prepared(signal_channels, sequences, verbose)
    if control_channels is not None:
        control_channels = _prepared(control_channels, sequences, verbose)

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

    def readable_sets():
        peak_windows = readable(peaks, jitter, summits)
        negative_windows = readable(negatives, 0, False)

        on = sorted(
            set(peak_windows["chrom"].to_list())
            | set(negative_windows["chrom"].to_list())
        )
        require_track_contigs(on, signal_channels, "signals")
        if control_channels is not None:
            require_track_contigs(on, control_channels, "controls")
        return peak_windows, negative_windows

    def kept(peak_windows, negative_windows, count_totals, pooled):
        if min_counts is not None or max_counts is not None:
            peak_windows, negative_windows = (
                windows.filter(
                    within_counts(count_totals(windows), min_counts, max_counts)
                )
                for windows in (peak_windows, negative_windows)
            )
        outliers = outlier_mask(pooled(peak_windows))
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
        peak_windows, negative_windows = readable_sets()
        signal_sources = as_sources("build_training_loader", "signals", signal_channels)
        return kept(
            peak_windows,
            negative_windows,
            lambda windows: source_totals(
                windows, signal_sources[:1], memory_budget=memory_budget
            )[:, 0].astype(numpy.float32),
            lambda windows: pooled_totals(
                source_totals(windows, signal_sources, memory_budget=memory_budget),
                signal_sources,
                signal_groups,
            ),
        )

    key = None
    if cache == "eager":
        if cache_dir is not False:
            key = window_cache_key(
                signal_channels,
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
                controls=control_channels,
                control_groups=control_groups,
            )
        peak_windows, negative_windows, signal_cache, control_cache, n_outliers = (
            window_cache(
                key,
                kept_windows,
                signal_channels,
                control_channels,
                cache_dir=None if cache_dir is False else cache_dir,
                residency=cache_residency,
                scratch_dir=scratch_dir,
                verbose=verbose,
                memory_budget=memory_budget,
                world_size=world_size,
            )
        )
    else:
        # A scratch store is removed at once if the build fails, and
        # otherwise kept until the process exits, as `owned_scratch_dir`
        # states.
        with contextlib.ExitStack() as stack:
            store_dir = None
            if cache == "on_draw":
                if cache_dir is False:
                    store_dir = stack.enter_context(owned_scratch_dir(scratch_dir))
                elif cache_dir is None:
                    store_dir = default_cache_dir()
                else:
                    store_dir = os.fspath(cache_dir)
            peak_windows, negative_windows, signal_cache, control_cache, n_outliers = (
                _drawn_windows(
                    *readable_sets(),
                    kept,
                    as_sources("build_training_loader", "signals", signal_channels),
                    signal_groups,
                    None
                    if control_channels is None
                    else as_sources(
                        "build_training_loader", "controls", control_channels
                    ),
                    store_dir,
                    verbose,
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
        # Workers that inherit no reader's state; the notes say why.
        multiprocessing_context=(
            _unforked_context() if cache != "eager" and num_workers > 0 else None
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


def _group_widths(channels, group_sizes):
    """The channels each group of a specification pools, refusing a wide source grouped with another.

    ``channels`` and ``group_sizes`` are as
    `quadrat.groups.normalize_signal_groups` answers them. A source of
    several channels is a group of its own, since a mirrored draw
    reverses a group as a whole; shorthand for a source is one channel.
    Nothing is read.

    :raises ValueError: if a source of several channels shares its
        group with another entry.
    """

    widths, position = [], 0
    for size in group_sizes:
        group = [
            channel.n_channels if isinstance(channel, SignalSource) else 1
            for channel in channels[position : position + size]
        ]
        if size > 1 and max(group) > 1:
            wide = next(
                channel
                for channel in channels[position : position + size]
                if isinstance(channel, SignalSource) and channel.n_channels > 1
            )
            raise ValueError(
                "a source of several channels is a signal group of its own, "
                "and {!r} makes {}: give it as an entry by itself rather than "
                "inside a group of {}.".format(wide, wide.n_channels, size)
            )
        widths.append(sum(group))
        position += size
    return widths


def _prepared(channels, sequences, verbose):
    """Each source prepared, in order; shorthand for one is left to be read where it is needed.

    :raises ValueError: if what a source's ``prepare`` answers makes
        another number of channels than the source said it would.
    """

    prepared = []
    for channel in channels:
        if isinstance(channel, SignalSource):
            source = channel.prepare(sequences, verbose=verbose)
            if source.n_channels != channel.n_channels:
                raise ValueError(
                    "{!r} said it makes {} channels and was prepared as {!r}, "
                    "which makes {}; a source's groups are laid out from the "
                    "channels it states before it is prepared.".format(
                        channel, channel.n_channels, source, source.n_channels
                    )
                )
            channel = source
        prepared.append(channel)
    return prepared


def _unforked_context():
    """A start method whose workers inherit no reader's state: ``spawn`` on macOS, else ``forkserver`` where there is one."""

    if sys.platform == "darwin":
        return multiprocessing.get_context("spawn")
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context(
        "forkserver" if "forkserver" in methods else "spawn"
    )


def _drawn_windows(
    peak_windows,
    negative_windows,
    kept,
    signals,
    signal_groups,
    controls,
    store_dir,
    verbose,
):
    """The kept windows and their readers, for a loader reading its sources as it draws.

    ``kept`` is `build_training_loader`'s filter over the readable
    windows, given their totals as the signal reader's ``totals``
    answers them, each window totalled once however many filters weigh
    it: through a store `_TOTALS_CHUNK` windows at a time, in contig
    order, and without one all at once. ``store_dir`` is where the
    readers keep their stores, or ``None`` to keep nothing and read
    every draw from the sources.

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

    def windows(sources, bound_columns):
        return SourceWindows(
            sources,
            joint["chrom"].to_list(),
            joint[bound_columns[0]].to_numpy(),
            joint[bound_columns[1]].to_numpy(),
        )

    def stored(reader, kind):
        store = FilledWindows.open(reader, store_dir)
        if verbose:
            print("Keeping each window's {} sites at {}".format(kind, store.root))
        return store

    signal_reader = windows(signals, ("sig_start", "sig_end"))
    control_reader = (
        None if controls is None else windows(controls, ("in_start", "in_end"))
    )
    if store_dir is not None:
        # Both keyed before either store is made, so a source with no
        # key is refused with nothing left behind.
        signal_reader.key()
        if control_reader is not None:
            control_reader.key()
        signal_reader = stored(signal_reader, "signal")
        if control_reader is not None:
            control_reader = stored(control_reader, "control")

    # Each window's per-channel totals, read once and shared by the
    # count band and the outlier mask.
    read = numpy.zeros((len(joint), signal_reader.n_channels), dtype=numpy.float64)
    filled = numpy.zeros(len(joint), dtype=bool)

    # In contig order, then by start, so a chunk's windows lie together
    # and a source reads them at the cost of the stretch they cover.
    order = numpy.lexsort((joint["sig_start"].to_numpy(), joint["chrom"].to_numpy()))
    rank = numpy.empty(len(joint), dtype=numpy.int64)
    rank[order] = numpy.arange(len(joint))
    # A store keeps the sites of what it totals, so it totals a bounded
    # run of windows at a time; without one nothing but the totals is
    # held, and the sources are asked for all of them at once.
    chunk_size = max(len(joint), 1) if store_dir is None else _TOTALS_CHUNK

    def totals(windows):
        rows = windows["_row"].to_numpy().astype(numpy.int64)
        missing = rows[~filled[rows]]
        missing = missing[numpy.argsort(rank[missing], kind="stable")]
        for first in range(0, len(missing), chunk_size):
            chunk = missing[first : first + chunk_size]
            read[chunk] = signal_reader.totals(chunk.tolist())
            filled[chunk] = True
        return read[rows]

    peak_windows, negative_windows, n_outliers = kept(
        peak_windows,
        negative_windows,
        lambda windows: totals(windows)[:, 0].astype(numpy.float32),
        lambda windows: pooled_totals(totals(windows), signals, signal_groups),
    )
    picked = numpy.concatenate(
        [peak_windows["_row"].to_numpy(), negative_windows["_row"].to_numpy()]
    )
    signal_reader = signal_reader.subset(picked)
    if control_reader is not None:
        control_reader = control_reader.subset(picked)
        if store_dir is None:
            # One window, read here, for the reason in
            # `build_training_loader`'s notes.
            control_reader.totals([0])
    # What this process opened to total is let go: its workers open
    # their own, and a loader with none opens it again at its first
    # draw.
    for source in [*signals, *(controls or ())]:
        source.release()
    return (
        peak_windows.drop("_row"),
        negative_windows.drop("_row"),
        signal_reader,
        control_reader,
        n_outliers,
    )
