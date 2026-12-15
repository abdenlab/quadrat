"""The sparse window cache, the grouping that fills it, and its entries on disk.

Provides `WindowSignalCache`, `group_track` that produces the arrays a
cache holds within a memory budget, `window_group_sums`,
`source_totals` and `pooled_totals` for per-window totals of the same
sources, the functions that key, write and read a persisted entry,
`window_cache` that reads an entry or builds it, `joint_windows` that
lays peaks and negatives out as one window set,
`resolve_memory_budget` that resolves the bytes a process may use,
`resolve_residency` that resolves where a cache whose size nothing
weighs keeps its arrays, `default_cache_dir` and `make_scratch_dir`
that decide where entries and scratch directories go, `hash_reference`
that a key folds a reference in with, `owned_scratch_dir` that makes a
scratch directory reaped at exit, `SiteReader`, the reader interface
every reader of a window's sites answers through, and
`require_windows`, `require_index`, `require_perm`, `channel_groups`,
`window_columns` and `scatter_sites`, the argument checks, the window
decomposition and the draw this package's readers of window sets
share.

Every channel is read through a `quadrat.sources.SignalSource`; nothing
here knows what a source reads from.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import atexit
import contextlib
import dataclasses
import functools
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy

from quadrat._engine import (
    fspath_or_none,
    import_on_first_use,
    item_list,
    n_cpus,
    require_integer,
)
from quadrat.pileup.plan import memory_budget_and_source
from quadrat.rules import as_exclusions, as_jitter
from quadrat.sources import (
    SITE_DTYPES,
    SignalSource,
    SourceStack,
    as_source,
    as_sources,
    by_contig,
    framed_key,
    leaves,
    path_key,
    site_order,
    track_list,
)
from quadrat.stores import BIGWIG_CHUNK_BYTES, ProcessLocalHandles, SequenceStore
from quadrat.tables import (
    MANIFEST_VERSION,
    commit_directory,
    read_manifest,
    require_complete,
    stage_directory,
)

#: Bumped when the layout of an entry changes, or when anything that
#: shapes the cached bytes without being part of the key does. An
#: entry built under a different value is a miss rather than an error,
#: so bumping it retires every entry without touching any of them.
CACHE_VERSION = 2


#: The legal domain of the ``residency`` argument `WindowSignalCache`
#: takes. A module-level name rather than a literal inside the
#: function that validates it, because a caller cannot check an
#: argument against a membership test written somewhere private.
#: ``None`` is also accepted there and is not a member, because it
#: names a resolution rather than a residency -- see
#: `WindowSignalCache.build`.
#:
#: ``"mapped"`` is named for what the arrays are, not for where they
#: sit: a cold build puts them in a scratch directory it owns and a
#: hit maps a persisted entry it must never delete, and both are this
#: residency. ``scratch_dir`` and ``QUADRAT_SCRATCH_DIR`` keep the
#: other word, for the only thing here that is actually scratch.
RESIDENCIES = ("memory", "mapped")


#: Where entries go when no directory is named. Read on every call
#: rather than once, so a process that sets it after importing this
#: package is not left pointed at the real user cache.
_CACHE_DIR_ENV = "QUADRAT_CACHE_DIR"


#: The kinds of persisted entry `default_cache_dir` resolves a
#: directory for, each a directory of its own under one root.
_CACHE_KINDS = ("windows", "tracks")


#: Where a scratch directory is made when none is named. Read on every
#: call, as `_CACHE_DIR_ENV` is and for the same reason. It exists
#: because the platform temporary directory is a tmpfs on many compute
#: nodes -- i.e., RAM -- and an entry is gigabytes, so the mapped
#: residency would silently become the in-memory one plus a filesystem
#: there, inverting the measurement that chose it.
_SCRATCH_DIR_ENV = "QUADRAT_SCRATCH_DIR"


#: The four arrays a grouped result is written as, in the order
#: `group_track` returns them, each with its byte width and whether
#: its length is one more than the window count rather than the site
#: count.
#:
#: One table because it is one file layout. Together with the ``.npy``
#: header -- a fixed 128 bytes for every one of these, because every
#: dtype and shape here is fixed -- a name's width gives the only size
#: that name's file can legitimately have, which is what lets
#: `WindowSignalCache.adopt` refuse a truncated entry without reading
#: a byte of it. The order is `write_cache_arrays`' argument order and
#: has to stay that way.
_ARRAY_WIDTHS = (
    ("offsets", 8, True),
    ("pos", 4, False),
    ("val", 4, False),
    ("chan", 2, False),
)


#: Derived rather than written out again. A name in one list and not
#: the other would be written by nothing and read as absent, or
#: verified by half the mechanism that exists to verify it; deriving
#: makes both impossible rather than merely documented.
_ARRAY_NAMES = tuple(name for name, _, _ in _ARRAY_WIDTHS)


_NPY_HEADER_BYTES = 128

#: The most sources that set ``concurrent`` a grouping or a total reads
#: at once. Either reads fewer where its budget or the cores this
#: process may use hold fewer, as `_build_sizes` fits them; what each
#: holds while it reads is in `group_track`'s docstring.
_READS_AT_ONCE = 8

#: The most threads one of those reads is given. A reader's buffers
#: grow with its threads, as figwig's do, up to 256 decompressed data
#: blocks a thread, so sizing this to the cores left over would let
#: them grow with the machine; capped, they are bounded by these two
#: constants rather than by the core count.
_THREADS_PER_READ = 8

#: How many sources that set ``concurrent`` a grouping or a total reads
#: before it releases them; `_concurrent_groups` says why they are read
#: a group at a time.
_SOURCES_PER_GROUP = 32

#: What one read of a source that sets ``concurrent`` is allowed to
#: hold, besides its sites: for a bigWig, a chunk, its mask at a
#: quarter of its size, and figwig's buffers, as `group_track` itemises
#: them.
_CONCURRENT_READ_BYTES = BIGWIG_CHUNK_BYTES * 5 // 4 + (64 << 20)

#: The share of the memory budget a grouping holds, whether
#: `window_cache` is given the budget or reads it. The rest is the
#: process's own -- the window frames, torch, and whatever reads the
#: cache afterwards. A budget read from the machine has already set
#: aside a pileup's cost per core, which a grouping does not run, and
#: that is left set aside as headroom rather than the allocation read a
#: second way; a budget given or stated outright has none, and the
#: other half is the process's whole margin.
_BUILD_SHARE = 0.5

#: The memory budget `resolve_memory_budget` assumes where
#: `quadrat.pileup.plan.memory_budget` answers none.
_UNKNOWN_BUDGET_BYTES = 4 << 30

#: The share of the memory budget a window cache may take and still be
#: held in memory, where `window_cache` chooses its residency. The share
#: `_BUILD_SHARE` gives a build, so a cache held in memory stays within
#: what its build held.
_RESIDENT_SHARE = _BUILD_SHARE

#: The exit hook `owned_scratch_dir` registered for each scratch
#: directory this process owns, by path, so a directory removed early
#: drops its hook rather than leaving it registered until exit. A live
#: registry, not a constant: an entry for a cache left mapped lasts as
#: long as its hook and its directory, until the process exits.
_scratch_reaps = {}

#: The most a site costs, in bytes, while a run or a block of them is
#: put in order, as measured with `tracemalloc` over 4M sites: a run
#: peaks at 38 bytes a site, 42 where a channel of counts has the sort
#: check for ties, and a block gathered from eight runs at 38.
_ORDERING_BYTES_PER_SITE = 42

#: The bytes `_open_array` writes zeros in where it cannot allocate a
#: file's blocks without writing them.
_ZERO_FILL_BYTES = 1 << 20

#: The refusal of an input a key cannot hold.
_NO_KEY = (
    "a persisted window cache is keyed by files, so every item "
    "of `{}` must be a str, bytes or os.PathLike; got {}. An "
    "input held in memory has no key: pass cache_dir=False to "
    "build without an entry."
)

#: The bounds a control is grouped over, i.e., the input window, where
#: `group_track` defaults to the output window a signal is grouped
#: over.
_CONTROL_BOUND_COLUMNS = ("in_start", "in_end")

#: Prefixed to every key. `window_cache_key`'s notes say why.
_KEY_DOMAIN = b"quadrat-window-cache\x00"


class _CacheWriteError(OSError):
    """Raised when a write to a cache directory fails: the one fault an entry's build swallows.

    `_writing` raises it in place of whatever a write raised, so a build
    can tell a directory it cannot write, which is a slower run, from a
    track it cannot read, which is the caller's to hear about. It never
    reaches a caller: an entry's build swallows it, and a grouping that
    persists nothing raises what the write raised, through
    `_unwrapped_writes`.
    """


# Defined ahead of the readers that derive from it, against the
# public-first ordering, because a base class has to exist before its
# subclasses do.
class SiteReader(ProcessLocalHandles):
    """Answer draws of a fixed set of windows from each window's sites.

    The one place a draw is made of a window's sites, for every reader
    that holds or reads them as ``(pos, val, chan)``: each position
    holding anything, as its offset from the window's start, its value
    and its channel, over the window's whole width. A subclass answers
    ``n_channels``, ``n_windows`` and ``read_sites(indices)``, a `list`
    of those triples, one per index, in order, refusing an index as
    `require_index` refuses it, which `window`'s refusals rest on; this
    answers `windows` and `window` from them, the reader interface
    `quadrat.dataset.LocusDataset` reads signal through.
    `WindowSignalCache` slices its arrays, and `quadrat.dynamic`'s
    readers read their windows' sites from their sources, or keep them.

    Handles a subclass opens are kept per process, as
    `quadrat.stores.ProcessLocalHandles` keeps them.
    """

    def windows(self, indices, jitters, length, reverse_complements, perm=None):
        """Return the dense signal of several draws, read in one ``read_sites``.

        The form `quadrat.dataset.LocusDataset` reads a fetch through:
        every draw's window is read in one call to ``read_sites``, so a
        reader that reads several windows for the cost of one, as
        `quadrat.managed.AlignmentRegions` does, is read once a fetch.
        ``perm`` is checked once for the call and applied to the
        mirrored draws alone, each draw read as `window` states.

        :param indices: Each draw's window, as `window` takes one.
        :param jitters: Each draw's jitter, likewise.
        :param length: The span every draw answers, in bases.
        :param reverse_complements: Whether each draw is mirrored.
        :param perm: The channel permutation a mirrored draw applies, in
            scatter form, as `window` takes it.
        :returns: A `list` of what `window` returns, one per draw, in
            order.
        :raises ValueError: if ``indices``, ``jitters`` and
            ``reverse_complements`` differ in length; and what `window`
            raises for any draw.
        """

        torch = import_on_first_use("torch")
        # Checked once for the call rather than once per draw.
        perm = require_perm(perm, self.n_channels)
        length = require_integer("length", length)
        indices, jitters, reverse_complements = (
            list(indices),
            list(jitters),
            list(reverse_complements),
        )
        if not len(indices) == len(jitters) == len(reverse_complements):
            raise ValueError(
                "windows takes one jitter and one orientation per index; got {} "
                "indices, {} jitters and {} orientations.".format(
                    len(indices), len(jitters), len(reverse_complements)
                )
            )
        return [
            torch.from_numpy(
                scatter_sites(
                    pos,
                    val,
                    chan,
                    self.n_channels,
                    require_integer("jitter", jitter),
                    length,
                    flip,
                    perm,
                )
            )
            for (pos, val, chan), jitter, flip in zip(
                self.read_sites(indices), jitters, reverse_complements, strict=True
            )
        ]

    def window(self, index, jitter, length, reverse_complement=False, perm=None):
        """Return the dense signal for window ``index`` at ``jitter``, every channel.

        :param index: The window, as its row in the set the reader was
            built for, counting from ``0``, as `require_index` takes
            one.
        :param jitter: The draw's offset into its window, as
            `quadrat.sampling.LocusDraw` carries it. A position shifted
            outside ``[0, length)`` is dropped, which is what makes a
            window near a contig edge read as zeros there rather than
            raise.
        :param length: The span to answer, in bases.
        :param reverse_complement: Whether to mirror the draw.
        :param perm: The channel permutation a mirrored draw applies,
            or ``None`` to leave channels alone. A stranded pair swaps
            under reverse-complement; an unstranded channel does not.
            It must be a permutation of ``range(n_channels)``.
        :returns: A `torch.Tensor` of shape ``(n_channels, length)``
            and dtype ``float32``. Two rows landing on one position --
            which a mirrored draw can also produce from a malformed
            track -- are added, as every other reader of a track adds
            them.
        :raises TypeError: if ``index`` is not an integer as
            `require_index` takes one, or ``jitter`` or ``length`` is not
            one as `quadrat._engine.require_integer` takes one.
        :raises ValueError: if ``perm`` is given and is not a
            permutation of ``range(n_channels)``, whether or not the
            draw is mirrored.
        :raises IndexError: if ``index`` is negative or past the last
            window.
        :raises: also what the reader's ``read_sites`` raises.

        .. rubric:: Implementation notes

        ``perm`` is checked rather than trusted because a mirrored draw
        would otherwise answer for almost every wrong permutation: a
        negative entry indexes from the end, a repeated entry sums two
        channels into one row and leaves another empty, and a long one
        has its extra entries ignored. Only an entry past the last
        channel, or a permutation too short for a channel the window
        holds, can raise, and then from numpy, naming nothing.

        The scatter and the mirror are `scatter_sites`', whose notes say
        why they are made as they are.
        """

        return self.windows([index], [jitter], length, [reverse_complement], perm)[0]


class WindowSignalCache(SiteReader):
    """Hold signal for one fixed set of windows, read by draw rather than by place.

    A read is a slice and a scatter. The sampler has already chosen the
    window and the jitter offset, and this cache was built for exactly
    those windows, so there is nothing to look up.

    The layout is the one `group_track` returns and documents.

    Never authoritative. A cache depends on the locus set, the contig
    split, the exclusion rules and the jitter's margin, and can always be
    rebuilt from the tracks, so a persisted entry is an optimisation
    and a miss is never an error.

    Built through `build`, `from_arrays` or `adopt` rather than
    directly; the constructor takes whatever those three assembled.

    :param offsets: The window boundaries into the other three arrays,
        as `group_track`'s return value lays them out, or ``None``
        when ``mapped_dir`` holds the arrays.
    :param pos: Each row's offset within its window, likewise.
    :param val: Each row's value, likewise.
    :param chan: Each row's channel index, likewise.
    :param n_channels: How many channels a read answers with, which
        the arrays cannot recover themselves.
    :param mapped_dir: A directory holding the four arrays, which
        every process memory-maps, or ``None`` to hold them in memory.
        Named for what it is rather than for one of its two sources:
        `from_arrays` makes a scratch directory and owns it, `adopt`
        is handed a persisted entry and must never delete it, and both
        arrive here.
    :param meta: What a reader may want to know without touching the
        arrays, or ``None``.

    .. rubric:: Implementation notes

    Looking nothing up also means there is no binary search to degrade
    once the data outgrows page cache, as a search over one large
    sorted array does.

    Sparse because the dense form does not fit. One entry per recorded
    position costs about 5.6 GB of proportional set size over a whole
    process tree for 57,742 windows of 2,000 bp over 68 channels, where
    the dense ``windows x span x channels`` array for the same inputs
    is 31.4 GB. That is also what makes the cost insensitive to channel
    count: pooling changes how positions are labelled rather than how
    many there are, so ten channels cost 4.86 GB against sixty-eight at
    5.71 GB, where dense would be 4.6 GB against 31.4 GB. Those figures
    are channels of counts; a channel of coverage costs what
    `group_track` states.
    """

    def __init__(
        self,
        offsets=None,
        pos=None,
        val=None,
        chan=None,
        n_channels=None,
        mapped_dir=None,
        meta=None,
    ):
        self.mapped_dir = mapped_dir
        self.meta = meta
        self._offsets = offsets
        self._pos = pos
        self._val = val
        self._chan = chan
        self._n_channels = n_channels
        self._local = None

    @property
    def n_channels(self):
        """Return how many channels a read of this cache answers with."""

        return int(self._n_channels)

    @property
    def n_windows(self):
        """Return how many windows this cache was built for, as `array_meta` counts them.

        Read from ``meta``, which every cache `build`, `from_arrays` and
        `adopt` make carries, so nothing is mapped to answer it; a cache
        constructed with no ``meta`` is counted from its arrays.
        """

        meta = self.meta
        if meta is None:
            meta = array_meta((*self._arrays(), self.n_channels))
        return int(meta["n_windows"])

    @classmethod
    def build(
        cls,
        windows,
        tracks,
        bound_columns=("sig_start", "sig_end"),
        residency=None,
        scratch_dir=None,
        *,
        budget=None,
    ):
        """Group ``tracks`` over ``windows`` and hold the result.

        The grouping is `group_track`'s. A mapped cache's arrays are grouped straight into its scratch
        directory, the files `write_cache_arrays` writes for the same
        arrays, and never held, and the directory lives as long as
        `from_arrays` states a scratch directory does; an in-memory
        cache holds what `group_track` answers.

        :param windows: As `group_track` takes it.
        :param tracks: One entry per source, in channel order, as
            `group_track` takes them.
        :param bound_columns: The window's start and end column names.
        :param residency: ``"memory"``, ``"mapped"``, or ``None`` to
            choose from the multiprocessing start method. ``None``
            resolves to ``"memory"`` under ``fork`` and to ``"mapped"``
            under any other start method, and a program that has not
            yet chosen one resolves as the platform's default method
            would. The choice is made on every call, so a start method
            set after this package was imported is the one that counts.
            It weighs nothing else, the cache's size included.
        :param scratch_dir: Where a scratch directory is made, or
            ``None`` to read ``QUADRAT_SCRATCH_DIR`` and fall back to
            the platform's temporary directory -- which on many compute
            nodes is a tmpfs not sized for a cache.
        :param budget: The bytes the grouping is sized to, as
            `group_track` takes it.
        :raises ValueError: if ``residency`` is neither a member of
            `RESIDENCIES` nor ``None``, and otherwise as `group_track`
            raises, which states every other refusal.
        """

        residency = resolve_residency(residency)
        sources = _checked_sources("WindowSignalCache.build", "tracks", tracks)
        require_windows("WindowSignalCache.build", windows)
        budget = _checked_budget(budget)
        return _built_cache(
            windows, sources, bound_columns, residency, scratch_dir, budget
        )[0]

    @classmethod
    def from_arrays(cls, arrays, residency=None, scratch_dir=None):
        """Hold arrays `group_track` has already produced.

        Separate from `build` so a caller that wants the arrays
        themselves (e.g., to persist them) does not group twice to also
        get a cache.

        **A scratch directory's lifetime is the building process's.**
        It is removed when that process exits, not when the cache is
        collected, so dropping the cache while workers still hold
        copies of it is safe and a caller has nothing to keep alive.
        The cost of that is the other direction: a process that builds
        many scratch-resident caches holds every directory until it
        ends, so a long-lived process building caches in a loop should
        persist them instead.

        For the multiprocess case, prefer `write_window_cache` and
        `adopt`, which write the bytes once where persisting a
        scratch-resident cache writes them twice; `adopt` states what it
        verifies and what it never deletes, and the example below shows
        the call.

        :param arrays: The five values `group_track` returns, or five
            a caller assembled to the same invariants: ``pos``, ``val``
            and ``chan`` of one length, ``offsets`` non-decreasing from
            zero to that length, and every ``chan`` inside
            ``range(n_channels)``.
        :param residency: As `build` takes it.
        :param scratch_dir: As `build` takes it.
        :raises ValueError: if the arrays break one of those
            invariants.

        Persisting and adopting instead::

            root = write_window_cache(cache_dir, key, ...)
            signal = WindowSignalCache.adopt(
                os.path.join(root, "signal"), n_channels, meta
            )

        where ``meta`` is what `array_meta` returned for those arrays,
        which `read_window_cache` reads back out of the entry's
        record.

        .. rubric:: Implementation notes

        The directory is reaped by an `atexit` hook registered against
        the building process, which is what keeps the API design
        guide's rule that a value must not own a resource: the cache is
        a value, and nothing about its lifetime decides the
        directory's. The guide's own remedy -- a caller-supplied
        directory this function never creates -- would have cost more
        than it bought: ``residency`` resolves to ``"mapped"`` whenever
        the start method is not ``fork``, so requiring the directory
        would make the two-argument `build` raise by default, which
        costs the trivial case the ceremony the same guide forbids it.

        Ownership is one process's, as `_reap_scratch` documents. What a
        hook cannot cover is a process that never exits normally (e.g.,
        ``SIGKILL``, an OOM kill, ``os._exit``), and for those the
        directory outlives the run. That is a leak of scratch space rather than a wrong
        answer, and the same is true of the entry directory, whose
        growth `default_cache_dir` documents.
        """

        resolved = resolve_residency(residency)
        offsets, pos, val, chan, n_channels = arrays
        _refuse_inconsistent_arrays(offsets, pos, val, chan, n_channels)
        if resolved == "memory":
            return cls(
                offsets=offsets,
                pos=pos,
                val=val,
                chan=chan,
                n_channels=n_channels,
                meta=array_meta(arrays),
            )

        meta = array_meta(arrays)
        with owned_scratch_dir(scratch_dir) as root:
            write_cache_arrays(root, offsets, pos, val, chan)
        return cls(mapped_dir=root, n_channels=n_channels, meta=meta)

    @classmethod
    def adopt(cls, root, n_channels, meta):
        """Read arrays already on disk without taking responsibility for them.

        The persistent-entry constructor. Nothing here registers
        ``root`` for reaping and nothing here deletes it, so the
        directory outlives every cache that reads it.

        The arrays are verified against ``meta`` before any of them is
        mapped, so a truncated entry or one numpy refuses the header of
        is refused by this call rather than by the first draw.

        :param root: The directory holding the four arrays.
        :param n_channels: The channel count the arrays were grouped
            at, which they cannot recover themselves.
        :param meta: The counts the entry recorded, as `array_meta`
            returns them.
        :raises ValueError: if ``meta`` carries no array counts, if an
            array's size disagrees with them, or if numpy refuses an
            array's header.
        :raises OSError: if the directory is missing an array.

        .. rubric:: Implementation notes

        An entry is read by every run whose key matches it, so a cache
        that deleted its directory would have the first run to finish
        delete the entry every later run is counting on.

        ``meta`` is required rather than optional because an `adopt`
        that cannot verify is one whose result a caller has no way to
        trust.
        """

        directory = str(root)
        _refuse_wrong_sizes(directory, meta)
        # Mapped now, for the refused-by-this-call guarantee above.
        for name in _ARRAY_NAMES:
            numpy.load(os.path.join(directory, name + ".npy"), mmap_mode="r")
        return cls(mapped_dir=directory, n_channels=int(n_channels), meta=meta)

    def nbytes(self):
        """Return how many bytes the four arrays occupy.

        Counted from ``meta`` where the cache carries it, so a mapped
        cache is sized without mapping anything, and from the arrays
        otherwise.

        :raises ValueError: if ``meta`` carries no array counts, or
            counts that are not counts, as `array_meta` records them.
        """

        if self.meta is None:
            return int(sum(array.nbytes for array in self._arrays()))
        return sum(width * length for _, width, length in _array_lengths(self.meta))

    def read_sites(self, indices):
        """Return each window's rows, as `SiteReader` reads a draw from them.

        :param indices: The windows, as rows of the set this cache was
            built for, each as `require_index` takes one.
        :returns: A `list` of ``(pos, val, chan)`` slices of the arrays,
            one per window in the order given.
        :raises TypeError: if an index is not an integer as
            `require_index` takes one.
        :raises IndexError: if an index is negative or past the last
            window.

        .. rubric:: Implementation notes

        A negative index is refused because the index is an absolute
        row with no reading from the end: the two offset lookups wrap
        independently, so an unchecked ``-1`` would pair the last offset
        with the first and answer an empty slice.
        """

        offsets, pos, val, chan = self._arrays()
        sites = []
        for index in indices:
            # Refused rather than read from the end; the notes say why.
            index = require_index(
                "index", index, len(offsets) - 1, "the windows this cache was built for"
            )
            first, last = int(offsets[index]), int(offsets[index + 1])
            sites.append((pos[first:last], val[first:last], chan[first:last]))
        return sites

    def _arrays(self):
        """The four arrays, memory-mapped per process when on disk."""

        if self.mapped_dir is None:
            return self._offsets, self._pos, self._val, self._chan

        local = self._handles()
        arrays = local.get("arrays")
        if arrays is None:
            arrays = local["arrays"] = tuple(
                numpy.load(os.path.join(self.mapped_dir, name + ".npy"), mmap_mode="r")
                for name in _ARRAY_NAMES
            )
        return arrays


@dataclasses.dataclass(frozen=True)
class _GroupingReport(object):
    """Record how `_group_into` fitted one grouping to its budget, by name.

    .. rubric:: Implementation notes

    A dataclass, so a field is read by name, as one cannot be unpacked,
    and a misspelt one is an `AttributeError`; frozen, so it cannot be
    changed once made.
    """

    #: The bytes the grouping was sized to.
    budget: int

    #: How many sources that set ``concurrent`` were read at once,
    #: fitted to the budget and the cores; ``0`` where there is none.
    channels_at_once: int

    #: The sites a run was flushed at.
    run_sites: int

    #: The most sites a block was sized to hold.
    block_sites: int

    #: How many groups those sources were read in.
    channel_groups: int

    #: How many runs were spilled.
    runs: int

    #: How many blocks were merged.
    blocks: int

    #: The bytes the runs took on disk.
    spilled_bytes: int


class _Spill(object):
    """Hold runs of ordered sites in files in a scratch directory, and merge them into the result.

    A run is one contig's sites for some of its channels, every site of
    a channel on the contig in the one run, ordered as `quadrat.sources.site_order`
    orders them. Its offsets, values and channels are appended to three
    files at the widths the result keeps, and the cumulative count of
    its sites per window on the contig to a fourth, from which the
    window index of every site is recovered, so it is never written.
    ``counts`` totals the sites per window over every run, which is
    what `merge` lays the result out from. Sites wait for a run contig
    by contig, so the reads of several contigs may be in hand at once.

    A context manager: the scratch directory is made on entry, inside
    the directory the result is written to, and removed on exit,
    whether the block returns or raises, with whatever was held for it.
    A failure while making it removes what was made before it
    propagates.
    """

    #: The files a run is appended to, by name and dtype: the three
    #: site columns at the widths the result keeps, and the bounds.
    _FILES = tuple(zip(("offset", "value", "chan"), SITE_DTYPES[1:])) + (
        ("bounds", numpy.int64),
    )

    def __init__(self, directory, n_windows, width, n_channels, run_sites):
        self._directory = directory
        self._width, self._n_channels = width, n_channels
        self.run_sites = run_sites
        self.counts = numpy.zeros(n_windows, dtype=numpy.int64)
        self.runs = 0
        self.spilled_bytes = 0
        # Per contig, its window rows and its runs, each run as where its
        # sites and its cumulative counts begin in the files.
        self._contigs = {}
        self._root = None
        self._handles = []
        self._sites = 0
        self._bounds = 0
        # Per contig, the parts waiting for a run, its window rows, and
        # whether two of its waiting sites may tie.
        self._pending = {}
        self._rows = {}
        self._ties = {}
        self._held = 0

    def __enter__(self):
        with _writing():
            self._root = tempfile.mkdtemp(prefix=".spill-", dir=self._directory)
            try:
                for name, _ in self._FILES:
                    self._handles.append(open(os.path.join(self._root, name), "wb"))
            except BaseException:
                self._remove()
                raise
        return self

    def __exit__(self, *exc_info):
        self._remove()
        return False

    def add(self, chrom, rows, parts, ties=False):
        """Take one or more channels' whole sites on ``chrom``, flushing a run past ``run_sites``.

        ``parts`` is a list of ``(index, offset, value, chan)`` tuples,
        emptied here, so the caller's list lets go of the sites before
        any of them is put in order. ``rows`` are the contig's window
        rows, ascending. ``ties`` says whether two of the sites may
        share a window, an offset and a channel, which a source that
        sets ``distinct`` promises its own do not.
        """

        chrom = str(chrom)
        pending = self._pending.setdefault(chrom, [])
        for part in parts:
            if len(part[0]):
                pending.append(part)
                self._held += len(part[0])
                self._ties[chrom] = self._ties.get(chrom, False) or ties
        parts.clear()
        self._rows[chrom] = rows
        if self._held >= self.run_sites:
            self.flush(chrom)

    def flush(self, chrom):
        """Order what is held for ``chrom`` and append it as one run."""

        chrom = str(chrom)
        parts = self._pending.pop(chrom, [])
        ties = self._ties.pop(chrom, False)
        if not parts:
            return
        rows = self._rows[chrom]
        self._held -= sum(len(part[0]) for part in parts)
        index, order, columns = _ordered(parts, self._width, self._n_channels, ties)
        with _writing():
            # One column at a time, so only one ordered copy is alive
            # beside the unordered ones, each at the width it is read
            # back at whatever width its producer answered.
            for handle, column, (_, dtype) in zip(self._handles, columns, self._FILES):
                column = column[order].astype(dtype, copy=False)
                column.tofile(handle)
                self.spilled_bytes += column.nbytes
            del order, columns
            # `index` and `rows` both ascend, so where each window's
            # sites end is one search per window, and they are the
            # running total of its counts.
            bounds = numpy.zeros(len(rows) + 1, dtype=numpy.int64)
            bounds[1:] = numpy.searchsorted(index, rows, side="right")
            bounds.tofile(self._handles[3])
            self.spilled_bytes += bounds.nbytes
        self.counts[rows] += numpy.diff(bounds)
        contig = self._contigs.setdefault(chrom, (rows, []))
        contig[1].append((self._sites, self._bounds))
        self._sites += len(index)
        self._bounds += len(bounds)
        self.runs += 1

    def merge(self, block_sites):
        """Write the four arrays into the result's directory from the runs, and return how many blocks it wrote.

        ``offsets`` is laid out from the counts, and ``pos``, ``val``
        and ``chan`` are mapped at their full length and filled block by
        block: consecutive windows of one contig, up to ``block_sites``
        sites or one window, gathered from every run on the contig, put
        in order and scattered to their slots.

        .. rubric:: Implementation notes

        A block is ordered by a stable sort on `quadrat.sources.site_order`'s key with
        no check for ties, because sites sharing a key are of one
        channel, and so of one run, which ordered them by value; the
        stable sort keeps that order.
        """

        offsets = numpy.zeros(len(self.counts) + 1, dtype=numpy.int64)
        numpy.cumsum(self.counts, out=offsets[1:])
        total = int(offsets[-1])
        with _writing():
            numpy.save(os.path.join(self._directory, "offsets.npy"), offsets)
            outputs = [
                _open_array(os.path.join(self._directory, name + ".npy"), dtype, total)
                for name, dtype in zip(_ARRAY_NAMES[1:], SITE_DTYPES[1:])
            ]
            offset_column, value_column, chan_column, bounds = self._columns()

        blocks = 0
        for rows, runs in self._contigs.values():
            reach = numpy.concatenate(([0], numpy.cumsum(self.counts[rows])))
            start = 0
            while start < len(rows):
                # The most windows from ``start`` whose sites fit, and
                # at least one.
                end = (
                    int(
                        numpy.searchsorted(
                            reach, reach[start] + block_sites, side="right"
                        )
                    )
                    - 1
                )
                end = max(end, start + 1)
                if reach[end] > reach[start]:
                    parts = []
                    for sites_at, bounds_at in runs:
                        run_bounds = bounds[bounds_at + start : bounds_at + end + 1]
                        lo, hi = int(run_bounds[0]), int(run_bounds[-1])
                        if hi == lo:
                            continue
                        parts.append(
                            (
                                numpy.repeat(rows[start:end], numpy.diff(run_bounds)),
                                offset_column[sites_at + lo : sites_at + hi],
                                value_column[sites_at + lo : sites_at + hi],
                                chan_column[sites_at + lo : sites_at + hi],
                            )
                        )
                    self._scatter(parts, offsets, outputs)
                    blocks += 1
                start = end
        return blocks

    def _remove(self):
        """Close and delete the files, and drop what was held, whatever state they were left in."""

        for handle in self._handles:
            handle.close()
        if self._root is not None:
            shutil.rmtree(self._root, ignore_errors=True)
        self._pending.clear()
        self._contigs.clear()

    def _columns(self):
        """Close the files and map them: the three site columns and the bounds."""

        for handle in self._handles:
            handle.close()
        mapped = []
        for name, dtype in self._FILES:
            path = os.path.join(self._root, name)
            # `numpy.memmap` refuses an empty file, and an empty column
            # has nothing to read anyway.
            mapped.append(
                numpy.memmap(path, dtype=dtype, mode="r")
                if os.path.getsize(path)
                else numpy.empty(0, dtype=dtype)
            )
        return mapped

    def _scatter(self, parts, offsets, outputs):
        """Order one block's sites and write each to its slot in ``outputs``.

        A block drawn from one run is in order already, since a run was
        put in `quadrat.sources.site_order`'s order and a block is consecutive windows
        of it, so it is written as it is.
        """

        if len(parts) == 1:
            index, *columns = parts.pop()
            order = slice(None)
        else:
            index, order, columns = _ordered(parts, self._width, self._n_channels, False)
        # `index` is sorted, so each window's sites are one slice of it,
        # and they fill consecutive slots from the window's own offset.
        # Built as a running sum of steps of one, jumping at each slice's
        # first site from the slot before it to the window's offset, so
        # the only array a site long is the slots.
        heads = numpy.flatnonzero(numpy.concatenate(([True], index[1:] != index[:-1])))
        first = offsets[index[heads]]
        slots = numpy.ones(len(index), dtype=numpy.int64)
        slots[heads] = first - numpy.concatenate(
            ([0], first[:-1] + numpy.diff(heads) - 1)
        )
        numpy.cumsum(slots, out=slots)
        del index
        with _writing():
            for output, column in zip(outputs, columns):
                output[slots] = column[order]


def default_cache_dir(kind="windows"):
    """Return where persisted entries of one kind go when the caller names no directory.

    Resolved from the environment on every call. ``QUADRAT_CACHE_DIR``
    wins, then the XDG convention, then a home-relative default -- so
    caching needs no configuration and relocating it needs one
    variable. Each kind is a directory of its own under that root.

    **Nothing in this package reclaims what accumulates here.** A
    window entry is keyed by the whole of what decides its contents,
    window geometry included, so a sweep over geometries mints a fresh
    entry per configuration and keeps every one of them; each is the
    size of the grouped arrays, which is gigabytes at a realistic locus
    set. A managed track entry, as `quadrat.managed.managed_tracks`
    writes one, is keyed as `quadrat.managed.alignments_key` states,
    so one is kept per alignment specification whatever the window
    sets, and each is the Parquet tracks of one pileup over the whole
    reference, which grow with the positions its alignments cover. The
    key holds the package's version, so each release piles every
    specification up again and leaves the earlier entries in place.
    The stores a loader filling its cache as it draws keeps, as
    `quadrat.dynamic.FilledWindows` keeps them, sit beside the window
    entries, one per key `quadrat.dynamic.SourceWindows.key` states,
    and grow with the windows drawn; their key holds the version too.
    There is no eviction, no age limit and no size cap, deliberately:
    a retention policy for someone else's disk is the caller's to set,
    and a sweep that deletes gigabytes should not be something a
    library does on its own initiative. A caller who needs the space
    bounded should point ``QUADRAT_CACHE_DIR`` somewhere they manage
    and delete entry directories outright -- each is self-contained,
    and a missing one is a miss rather than an error. A window entry
    built from managed tracks is keyed on their files, though, so
    deleting a track entry also strands every window entry built from
    it: the entry piled up in its place holds the same rows in new
    files, which no such window entry's key names. Delete those window
    entries with it.

    :param kind: ``"windows"`` for window cache entries, and the
        stores of a loader filling its cache as it draws, or
        ``"tracks"`` for managed track entries.
    :returns: The directory, as a `str`. It is not created.
    :raises ValueError: if ``kind`` is neither.
    """

    if kind not in _CACHE_KINDS:
        raise ValueError(
            "default_cache_dir resolves one of {}, got {!r}.".format(
                ", ".join(repr(name) for name in _CACHE_KINDS), kind
            )
        )
    named = os.environ.get(_CACHE_DIR_ENV)
    if named:
        return os.path.join(os.path.expanduser(named), kind)
    xdg = os.environ.get("XDG_CACHE_HOME")
    root = (
        os.path.expanduser(xdg)
        if xdg
        else os.path.join(os.path.expanduser("~"), ".cache")
    )
    return os.path.join(root, "quadrat", kind)


def make_scratch_dir(prefix, scratch_dir=None):
    """Create an empty scratch directory and return its path.

    :param prefix: The directory name's prefix.
    :param scratch_dir: Where to make it, or ``None`` for
        ``QUADRAT_SCRATCH_DIR`` where that is set and the platform
        temporary directory where not.
    :returns: The directory, as a `str`. Removing it is the caller's.
    :raises FileNotFoundError: if the directory to make it in does not
        exist.
    :raises OSError: if it cannot be made there.
    """

    if scratch_dir is None:
        scratch_dir = os.environ.get(_SCRATCH_DIR_ENV) or None
    return tempfile.mkdtemp(prefix=prefix, dir=scratch_dir)


@contextlib.contextmanager
def owned_scratch_dir(scratch_dir=None):
    """Make a scratch directory this process owns, and yield it.

    The directory `WindowSignalCache.from_arrays` makes for a mapped
    cache, for any reader that keeps files only for this process's
    life. It is removed when the process that made it exits, by that
    process and no other, as `_reap_scratch` states, or at once where
    the block raises, whose exception then propagates.

    :param scratch_dir: Where to make it, as `make_scratch_dir` takes it.
    :returns: A context manager yielding the directory, as a `str`.
    :raises: what `make_scratch_dir` raises.

    .. rubric:: Implementation notes

    The hook is registered before the block runs, not after a cache
    over the directory exists, so that every exit path from here on is
    covered: the block failing, or the process ending normally with
    the cache still alive. A `weakref.finalize` cannot stand here,
    having nothing yet to watch.

    The pid makes ownership this process's; see `_reap_scratch`.

    A `functools.partial` and not ``atexit.register(_reap_scratch,
    root, pid)``, because the handler has to be removable on its own:
    `atexit.unregister` matches on the function and ignores the
    arguments, so unregistering the bare function would drop the
    handler of every *other* scratch directory this process still owns.
    Partials compare by identity, so one per call is precisely
    removable.

    A failed block is swept now rather than left to the hook, which
    would also do it but not until the process ended. A full disk is
    the realistic way to get there, and that is the worst moment to
    hold gigabytes until exit.
    """

    root = make_scratch_dir("quadrat-cache-", scratch_dir)
    reap = functools.partial(_reap_scratch, root, os.getpid())
    atexit.register(reap)
    _scratch_reaps[root] = reap
    try:
        yield root
    except BaseException:
        _unregistered(root)
        shutil.rmtree(root, ignore_errors=True)
        raise


def window_cache_key(
    signals,
    sequences,
    peaks,
    negatives,
    chroms=None,
    in_window=2114,
    out_window=1000,
    max_jitter=500,
    summits=False,
    exclusion_lists=None,
    min_counts=None,
    max_counts=None,
    signal_groups=None,
    controls=None,
    control_groups=None,
    bound_columns=("sig_start", "sig_end"),
):
    """Return a content hash of everything that decides what an entry holds.

    Taken from the inputs and never from anything derived, so that a
    hit costs no computation to recognise.

    What is deliberately *not* in it is as much the point: the batch
    size, the worker count, the shuffle and its seed, the negative
    ratio and the reverse-complement flag all change what a run draws
    and none of them change what the cache holds, so runs differing
    only in those share one entry.

    A stale hit would train on the wrong data and say nothing, which is
    worse than rebuilding every time. So this is over-specified on
    purpose: every locus file is hashed by content, and the order of
    ``signals`` and ``controls`` is part of the identity because it is
    the channel axis.

    Every locus set and exclusion list is a file, and one held in
    memory is refused rather than keyed. A channel is keyed as its
    source keys it, as `quadrat.sources.SignalSource.key` states, and a
    source with no key, a track held in memory among them, is refused.
    Each source's key is folded in as `quadrat.sources.framed_key`
    frames it. A path is keyed as `quadrat.sources.path_key` keys it,
    without being opened: a single file, a Parquet file or a bigWig, by
    its path and its size and modification time, and a track directory
    by its path, its record and the size and modification time of every
    Parquet file in it, never by their bytes. So a file rewritten in
    place to the same size within the same modification time is not
    noticed; give a rewritten file a new name or a new modification
    time.

    The reference is folded in as `hash_reference` states, indexed
    first.

    :param signals: The signal channels, in channel order, as
        `quadrat.sources.track_list` takes them, each a path or a
        `quadrat.sources.SignalSource`, prepared. A single path is
        refused rather than read as one track.
    :param sequences: The reference, as a `str`, `bytes` or
        `os.PathLike`, indexed as stated above.
    :param peaks: The peak locus file, as a `str`, `bytes` or
        `os.PathLike`, or a `list` or `tuple` of them. A single path
        is one file, never its characters. ``None`` is no file.
    :param negatives: The background locus file or files, as
        ``peaks``.
    :param chroms: The contig subset, or ``None`` for all.
    :param in_window: The input window's width, in bases.
    :param out_window: The output window's width, in bases.
    :param max_jitter: The jitter, as `quadrat.loci.load_windows`
        takes it. Only its `quadrat.rules.Jitter.margin` is keyed, since
        the shifts drawn inside the margin change what a run draws and
        not what an entry holds.
    :param summits: Whether the windows are centred on the peaks'
        summits.
    :param exclusion_lists: The exclusions, as
        `quadrat.rules.as_exclusions` takes them, their regions files
        as ``peaks`` are. Each exclusion is keyed by its rule and by
        its files, each hashed by content as a peak file is.
    :param min_counts: The lower count threshold, or ``None``. A
        number, a per-group sequence, or anything `numpy.asarray`
        reads as either, so a threshold taken from
        `window_group_sums` is accepted as it comes.
    :param max_counts: The upper count threshold, as ``min_counts``.
    :param signal_groups: How the signal channels are grouped, or
        ``None``.
    :param controls: The control tracks, as ``signals``, or ``None``.
    :param control_groups: How the control channels are grouped, as
        ``signal_groups``.
    :param bound_columns: The window's start and end column names, as
        `group_track` takes them. Part of the key because it decides
        which window the signal is grouped over, so two entries built
        from the same inputs over different windows are different
        entries.
    :returns: The key, as a hex `str`.
    :raises TypeError: if ``sequences`` is not a path; if a locus set
        or an exclusion list is given as anything but a path; if a
        channel is neither a path nor a source with a key; if
        ``signals`` or ``controls`` is anything
        `quadrat.sources.track_list` refuses; or
        for a ``max_jitter`` `quadrat.rules.as_jitter` refuses by type.
    :raises ValueError: for a ``max_jitter`` `quadrat.rules.as_jitter`
        refuses by value.
    :raises OSError: for a reference `hash_reference` refuses.

    .. rubric:: Implementation notes

    A track is hashed by its record and a stat of every Parquet rather
    than by its bytes: a track runs to gigabytes and hashing it would
    cost more than the work being cached. The record already carries
    the row count of every file and the pileup arguments that produced
    them, so a regenerated track almost always changes it, and the
    sizes and modification times catch one rewritten to the same shape.
    A single file has no record; the contract above says how it is
    keyed.

    The domain tag `_KEY_DOMAIN` names this package, so two packages
    that group the same tracks the same way never read each other's
    entries. That is the deliberate opposite of the track format, which
    is an interoperability contract: a track costs minutes to rebuild
    and is shared on purpose, while an entry costs a small fraction of
    that, so sharing one buys nothing and risks serving bytes another
    package's code laid out.
    """

    reference = fspath_or_none(sequences)
    if reference is None:
        raise TypeError(
            "window_cache_key hashes the reference it was given: "
            "sequences must be a str, bytes or os.PathLike, got "
            "{}.".format(type(sequences).__name__)
        )

    digest = hashlib.sha256()
    digest.update(_KEY_DOMAIN)
    digest.update(str(CACHE_VERSION).encode())

    for label, loci in (("peaks", peaks), ("negatives", negatives)):
        digest.update(label.encode())
        for path in _key_paths(label, [] if loci is None else item_list(loci)):
            digest.update(os.path.abspath(path).encode())
            _hash_file(digest, path)

    hash_reference(digest, reference)

    digest.update(
        json.dumps(
            {
                "chroms": list(chroms) if chroms is not None else None,
                "in_window": int(in_window),
                "out_window": int(out_window),
                "max_jitter": as_jitter(max_jitter).margin,
                "summits": bool(summits),
                "min_counts": _threshold(min_counts),
                "max_counts": _threshold(max_counts),
                "signal_groups": list(signal_groups) if signal_groups else None,
                "control_groups": list(control_groups) if control_groups else None,
                # In the key for the reason its ``:param:`` gives.
                "bound_columns": list(bound_columns),
            },
            sort_keys=True,
        ).encode()
    )

    digest.update(b"exclusion")
    for rule in as_exclusions(exclusion_lists):
        digest.update(json.dumps([rule.bin_width, rule.end_padding]).encode())
        for path in _key_paths("exclusion_lists", item_list(rule.regions)):
            digest.update(os.path.abspath(path).encode())
            _hash_file(digest, path)

    for label, tracks in (("signals", signals), ("controls", controls)):
        digest.update(label.encode())
        listed = [] if tracks is None else track_list("window_cache_key", label, tracks)
        for track in listed:
            for key in _channel_keys(label, track):
                digest.update(framed_key(key).encode())

    return digest.hexdigest()


def hash_reference(digest, reference):
    """Fold a reference's identity into ``digest``: its path and its index.

    A reference with no FASTA index has one written beside it first,
    as `quadrat.stores.SequenceStore.contig_lengths` writes it, and its
    ``.fai`` is hashed rather than its sequence. A reference that exists
    and cannot be indexed, nothing being writable beside it, is
    refused, since a training read takes its sequence through the
    index. A reference that does not exist is folded in by its path and
    an absent index, and left for whatever reads it to refuse. The
    refusal of a reference that is not a path stays with each caller,
    as `quadrat._engine.fspath_or_none` says a refusal does.

    :param digest: A `hashlib` hash object, updated in place.
    :param reference: The reference, as a `str`.
    :raises OSError: if the reference exists and has no usable index,
        and none can be written beside it, or cannot be read.

    .. rubric:: Implementation notes

    Through the index rather than the sequence -- tens of kilobytes
    against gigabytes -- and `quadrat.reference.chrom_lengths` reads
    the index too, so it is the part that decides anything a key
    covers.

    Indexed first because a build writes an index where there is none,
    after the key is taken: a key over the absent index would file the
    first build's entry under a key no later run, which finds the
    index, ever takes again.
    """

    digest.update(b"sequences")
    digest.update(os.path.abspath(reference).encode())
    if os.path.exists(reference):
        SequenceStore(reference).contig_lengths()
    # The index rather than `reference` itself, and through the
    # normalized path: a name spelled with `str` from a `bytes`
    # reference is a repr naming no file, and every absent index
    # hashes alike, so two genomes would collide.
    _hash_file(digest, reference + ".fai")


def read_window_cache(cache_dir, key, residency=None):
    """Return one persisted entry, or ``None`` where there is no verifiable one.

    Anything unreadable, unverifiable, or built under another version
    is reported as a miss, so the caller rebuilds rather than trusts
    it. A miss is not an error: the entry is derived and rebuilding is
    the correct answer to every doubt about it.

    :param cache_dir: The directory holding entries.
    :param key: The key, from `window_cache_key`.
    :param residency: As `WindowSignalCache.build` takes it. A hit
        answers in the residency `WindowSignalCache.build` would have
        chosen for the same arguments, so the two paths are
        indistinguishable downstream.
    :returns: ``(peak_windows, negative_windows, signal_cache,
        control_cache)``, the last ``None`` where the entry carries no
        controls; or ``None`` for a miss.
    """

    polars = import_on_first_use("polars")
    root = os.path.join(cache_dir, key)

    try:
        # The record's shape, the listed files' presence and the schema
        # version are `require_complete`'s to check; `write_window_cache`
        # documents the record an entry carries. Its refusal is
        # converted rather than raised, because this answers a miss
        # where it answers an error -- and every message it emits talks
        # about a track and tells the caller to pile up the alignments
        # again, which is the wrong instruction for an entry and must
        # not reach anyone.
        #
        # `PolarsError` is in the catch and not implied by the other
        # two: a truncated Parquet raises `ComputeError`, which derives
        # straight from `Exception`, so the obvious tuple lets a
        # corrupt window table out of here as an exception rather than
        # answering the miss this function promises.
        require_complete(root)
        manifest = read_manifest(root)
        if manifest.get("cache_version") != CACHE_VERSION:
            return None
        # The key the entry claims, against the one asked for, so a
        # directory that was moved or renamed is a miss rather than a
        # silently wrong hit.
        if manifest.get("key") != key:
            return None
        peaks = polars.read_parquet(os.path.join(root, "peaks.parquet"))
        negatives = polars.read_parquet(os.path.join(root, "negatives.parquet"))
        # Inside the block with everything else that can be wrong about
        # an entry, because the two caches are built from fields
        # `require_complete` does not know exist. It verifies the files
        # the record lists; it cannot tell that a record omits a channel
        # count, carries one that is not a count, or declares controls
        # whose arrays were never written, and each of those has to
        # answer a miss like every other doubt about an entry.
        signal = _adopted(root, "signal", manifest, residency=residency)
        control = (
            None
            if manifest.get("control_channels") is None
            else _adopted(root, "control", manifest, residency=residency)
        )
    except (OSError, ValueError, polars.exceptions.PolarsError):
        return None

    return peaks, negatives, signal, control


def write_window_cache(
    cache_dir, key, peak_windows, negative_windows, signal_arrays, control_arrays=None
):
    """Commit one entry atomically and return its root, or ``None``.

    Every failure is swallowed, which is the contract rather than an
    oversight: a cache that cannot be written is a slower run, and an
    unwritable directory must not take a training job down.

    The entry is a directory named ``key`` under ``cache_dir``, holding
    ``peaks.parquet``, ``negatives.parquet``, and the four grouped
    arrays under ``signal`` and, with controls, under ``control``. Its
    record is a JSON object beside it, at `manifest_path` of the entry,
    with exactly these fields:

    ``version``
        `MANIFEST_VERSION`, the version a track of counts carries.

    ``files``
        Every file the entry holds, as a path relative to its root,
        each mapped to ``null``: the record lists files without counts.

    ``cache_version``
        The `CACHE_VERSION` the entry was written under.

    ``key``
        The key the entry was written under.

    ``signal_channels``
        The signal channel count, the fifth value of ``signal_arrays``.

    ``control_channels``
        The control channel count, or ``null`` without controls.

    ``signal_meta``
        The signal arrays' counts, as `array_meta` returns them. An
        adopted cache is verified against them and carries them as its
        ``meta``.

    ``control_meta``
        The same for the control arrays, or ``null`` without controls.

    It carries no ``rows``, which is what lets `require_complete`
    accept files listed without counts, and no ``parameters``.

    :param cache_dir: The directory to hold the entry. Created if
        absent.
    :param key: The key, from `window_cache_key`.
    :param peak_windows: The peak window frame, as a `polars.DataFrame`.
    :param negative_windows: The background window frame, as a
        `polars.DataFrame`.
    :param signal_arrays: The five values `group_track` returns.
    :param control_arrays: The same for the controls, or ``None``.
    :returns: The entry root, or ``None`` if anything failed.

    .. rubric:: Implementation notes

    Commits as `window_cache` commits a build, through `_commit_entry`,
    whose notes say how an entry is staged and why its tables are
    written with polars.
    """

    kinds = [("signal", signal_arrays)]
    if control_arrays is not None:
        kinds.append(("control", control_arrays))

    def fill(arrays, directory):
        with _writing():
            write_cache_arrays(directory, *arrays[:4])
        return array_meta(arrays)

    fills = [(kind, functools.partial(fill, arrays)) for kind, arrays in kinds]
    try:
        return _commit_entry(cache_dir, key, peak_windows, negative_windows, fills)
    except Exception:
        return None


def window_cache(
    key,
    windows_factory,
    signals,
    controls=None,
    cache_dir=None,
    residency=None,
    bound_columns=("sig_start", "sig_end"),
    scratch_dir=None,
    *,
    verbose=False,
    memory_budget=None,
    world_size=None,
):
    """Return the entry ``key`` names, read where one is persisted and built where not.

    A verifiable entry under ``key`` is answered as `read_window_cache`
    answers it, and ``windows_factory`` is not called. Otherwise the
    two window frames are taken from ``windows_factory``, and the
    tracks are grouped over their `joint_windows` as `group_track`
    groups them, straight into a staged entry that is committed as
    `write_window_cache` commits one and with the record it documents.
    A build answers what a later hit on its entry answers, read from the
    entry as a hit reads it, in the residency ``residency`` resolves to,
    or, where the committed entry cannot be read back, grouped again as
    follows.
    Where ``key`` is ``None``, or the staged entry cannot be written
    (i.e., its directory, its spill, its arrays, its tables or its
    commit), nothing is persisted and the tracks are grouped as
    `WindowSignalCache.build` groups them, into a scratch directory as
    `WindowSignalCache.from_arrays` makes one for ``"mapped"`` and held
    for ``"memory"``. Either needs the scratch directory to be writable,
    and a write that fails after every array is in place -- a table, or
    the commit -- still groups the tracks again there. A keyed build
    spills inside the entry it stages, so ``cache_dir`` holds about 10
    bytes a site beside the entry while it builds.

    ``residency``, ``memory_budget`` and ``world_size`` are checked on
    every call, a hit included, so an argument that would be refused
    on a build is refused whether or not the entry exists.

    **Where the caches are held.** Both caches are held where one rule
    resolves ``residency``, on a hit and on a build alike. A named
    residency is taken as given. ``None`` resolves as
    `resolve_residency` resolves it, and where that is ``"memory"``,
    then to ``"mapped"`` where ``world_size`` is above ``1``, so ranks on
    a node map one copy of the entry rather than each holding one; to
    ``"mapped"`` where the two caches together take more than
    `_RESIDENT_SHARE` of ``memory_budget``, the share a build takes, so
    a cache held in memory stays within what its build held; and to
    ``"memory"`` otherwise, the faster to draw from. Under any start
    method but ``fork``, ``None`` therefore maps even a small cache. The
    ranks are counted by ``world_size``, not by the ranks on this node,
    so a job of one rank per node maps too; ranks share one copy only
    of a persisted entry, and where nothing persists each maps its own
    scratch copy. A mapped cache that persists nothing keeps its
    scratch directory until the process exits, as
    `WindowSignalCache.from_arrays` states, so a process that builds
    many should name a ``cache_dir``, or a ``scratch_dir`` on disk
    rather than a tmpfs.

    A cache held in memory costs one read of its files, on a hit and on
    a build alike. A cache grouped into a scratch directory, where
    nothing persists, has that directory removed once it is loaded into
    memory, whether the load returns or raises.

    The signals are grouped over each window's ``bound_columns`` and
    the controls over its ``in_start`` and ``in_end``.

    A hit reads no source. A build needs whatever its sources' reads
    need, the ``pileup`` extra included where one states it does.

    Whatever ``windows_factory`` raises on a build propagates, and so
    does whatever `group_track` raises for the tracks -- a track that
    cannot be read included -- the entry staged for them removed first.

    :param key: The key, from `window_cache_key` over the same
        ``bound_columns``, or ``None`` to neither read nor write an
        entry.
    :param windows_factory: A callable taking no argument and returning
        ``(peak_windows, negative_windows, report)``: two frames with
        the columns `quadrat.loci.load_windows` returns, and whatever
        the caller wants back from a build. Called once, and only where
        no entry is read.
    :param signals: One entry per signal source, in channel order, as
        `group_track` takes them. Read only where no entry is.
    :param controls: The same for the controls, or ``None``.
    :param cache_dir: The directory holding entries, or ``None`` for
        `default_cache_dir`. Unused where ``key`` is ``None``.
    :param residency: ``"memory"``, ``"mapped"``, or ``None`` to choose
        by the rule above.
    :param bound_columns: The window's start and end column names the
        signals are grouped over, as `group_track` takes them.
    :param scratch_dir: As `WindowSignalCache.build` takes it, for a
        build answered from a scratch directory.
    :param verbose: Whether to print where the caches are held and why,
        on a hit and on a build; and whether a build prints, for the
        signals and for the controls, the budget its grouping was sized
        to and how it split the work: the sources read at once, where
        any sets ``concurrent``, and the groups they were read in, the runs spilled, the sites a
        run is flushed at and the bytes the runs took, and the blocks
        merged and the sites a block is sized to. A run or a block may
        hold more than that, as `group_track` states.
    :param memory_budget: The bytes this process may use, as
        `resolve_memory_budget` resolves it with ``world_size``. Each
        grouping of a build is sized to `_BUILD_SHARE` of it, half, as
        `group_track` sizes one to its ``budget``, and
        ``residency=None`` weighs the caches against it.
    :param world_size: How many ranks train at once, as
        `quadrat.loader.build_training_loader` takes it, or ``None``
        for one. Above ``1``, ``residency=None`` maps the caches.
    :returns: ``(peak_windows, negative_windows, signal_cache,
        control_cache, report)``: the fourth ``None`` without controls,
        and the fifth the ``report`` ``windows_factory`` returned, or
        ``None`` where an entry was read. Window ``i`` of either cache
        is row ``i`` of the `joint_windows` of the two frames.
    :raises TypeError: if ``windows_factory`` is not callable, or if
        ``memory_budget`` or ``world_size`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises ValueError: if ``residency`` is neither a member of
        `RESIDENCIES` nor ``None``, if ``memory_budget`` or
        ``world_size`` is less than one, or where ``memory_budget`` is
        ``None`` and `quadrat.pileup.plan.memory_budget` raises.

    .. rubric:: Implementation notes

    A failure to write is told from a failure to read a track by where
    it is raised, not by its type, since a track that cannot be read
    raises `OSError` too: only a write to the entry is retried in a
    scratch directory, so a track fault costs one grouping, not two.

    A ``"memory"`` cache is loaded from the files it was grouped into,
    once, because the grouping never held its arrays: it wrote them
    through a mapping, a block at a time, so the read is the one copy
    the cache holds rather than a second one. That is also what lets
    ``None`` wait for the size: a build is grouped to files whatever
    it resolves to, and the caches are read and built mapped, which
    loads nothing, and sized from their recorded counts, which maps
    nothing, before the rule is applied.

    The start method is weighed first because it decides what memory
    costs at all: under any other, a cache held in memory is pickled
    into every worker, as `resolve_residency` explains.
    """

    # All ahead of the read, which would otherwise answer a factory that
    # is not one, an unknown residency, and a budget or a world_size that
    # is not one on a hit, and refuse them only on a miss.
    if not callable(windows_factory):
        raise TypeError(
            "windows_factory is called for the window frames on a build, "
            "so it must be callable; got {}.".format(type(windows_factory).__name__)
        )
    # Checked here; every cache is read and built mapped, and loaded by
    # `_held_where` where the residency resolves to memory.
    resolve_residency(residency)
    world_size = _checked_world_size(world_size)
    memory_budget = resolve_memory_budget(memory_budget, world_size)
    budget = _grouping_budget(memory_budget)

    def held(signal, control, owned):
        return _held_where(
            signal, control, residency, memory_budget, world_size, owned, verbose
        )

    if key is not None:
        if cache_dir is None:
            cache_dir = default_cache_dir()
        entry = read_window_cache(cache_dir, key, residency="mapped")
        if entry is not None:
            return entry[:2] + held(*entry[2:], owned=False) + (None,)

    peak_windows, negative_windows, report = windows_factory()
    joint = joint_windows(peak_windows, negative_windows)
    # Checked, and every track opened, before anything is staged, so a
    # refused argument or a track that cannot be opened stages nothing.
    require_windows("window_cache", joint)
    kinds = [("signal", signals, bound_columns)]
    if controls is not None:
        kinds.append(("control", controls, _CONTROL_BOUND_COLUMNS))
    kinds = [
        (kind, _checked_sources("window_cache", kind + "s", tracks), columns)
        for kind, tracks, columns in kinds
    ]

    reports = {}
    if key is not None:

        def into(kind, sources, columns):
            def fill(directory):
                meta, reports[kind] = _group_into(
                    directory, joint, sources, columns, budget
                )
                return meta

            return fill

        fills = [
            (kind, into(kind, sources, columns)) for kind, sources, columns in kinds
        ]
        if _commit_entry(cache_dir, key, peak_windows, negative_windows, fills):
            entry = read_window_cache(cache_dir, key, residency="mapped")
            if entry is not None:
                if verbose:
                    _print_reports(reports)
                return entry[:2] + held(*entry[2:], owned=False) + (report,)

    caches = []
    for kind, sources, columns in kinds:
        cache, reports[kind] = _built_cache(
            joint, sources, columns, "mapped", scratch_dir, budget
        )
        caches.append(cache)
    if verbose:
        _print_reports(reports)
    return (
        (peak_windows, negative_windows)
        + held(caches[0], caches[1] if len(caches) > 1 else None, owned=True)
        + (report,)
    )


def joint_windows(peak_windows, negative_windows):
    """Return peak and negative windows as the one window set a cache is built over.

    The peaks come first, in row order, and the negatives follow in
    theirs, so negative ``i`` is row ``len(peak_windows) + i``.

    :param peak_windows: The peak window frame, as a
        `polars.DataFrame`.
    :param negative_windows: The negative window frame, of the same
        columns and dtypes.
    :returns: A `polars.DataFrame` of ``len(peak_windows) +
        len(negative_windows)`` rows.
    """

    polars = import_on_first_use("polars")
    return polars.concat([peak_windows, negative_windows])


def array_meta(arrays):
    """Return what a reader can learn about grouped arrays without reading them.

    One spelling for the three counts, which a cache carries in memory
    and an entry carries in its record, so the two cannot drift.

    :param arrays: The five values `group_track` returns.
    :returns: A dict of ``n_channels``, ``n_windows`` and ``n_sites``.
    """

    offsets, pos = arrays[0], arrays[1]
    # One fewer window than there are boundaries.
    return _array_counts(arrays[4], offsets.shape[0] - 1, pos.shape[0])


def write_cache_arrays(root, offsets, pos, val, chan):
    """Write the four grouped arrays into ``root``, by their fixed names."""

    for name, array in zip(_ARRAY_NAMES, (offsets, pos, val, chan)):
        numpy.save(os.path.join(root, name + ".npy"), array)


def require_windows(caller, windows):
    """Raise `TypeError` unless ``windows`` is a `polars.DataFrame`.

    :param caller: The name of the function the windows were given to,
        for the message.
    :param windows: The value given as a window frame.
    :raises TypeError: if it is anything else, a frame of another
        library included.
    """

    polars = import_on_first_use("polars")
    if not isinstance(windows, polars.DataFrame):
        raise TypeError(
            "{} takes a polars DataFrame of windows. Got {}.".format(
                caller, type(windows).__name__
            )
        )


def require_index(label, index, size, of=None):
    """Return ``index`` as an `int`, refusing a non-integer or one outside ``range(size)``.

    An index is an integer as `quadrat._engine.require_integer` takes
    one.

    :param label: The name of the index, for the message.
    :param index: The value given as an index.
    :param size: The number of rows it indexes.
    :param of: What the rows are, for the message, e.g., ``"the
        windows this cache was built for"``, or ``None`` to leave them
        unnamed.
    :returns: ``index`` as an `int`.
    :raises TypeError: as `quadrat._engine.require_integer` raises it.
    :raises IndexError: if ``index`` is negative or not less than
        ``size``.
    """

    index = require_integer(label, index)
    if not 0 <= index < size:
        raise IndexError(
            "{} must be in range(0, {}){}; got {}.".format(
                label, size, "" if of is None else ", " + of, index
            )
        )
    return index


def require_perm(perm, n_channels):
    """Return a channel permutation as a numpy array, refusing one that is not.

    :param perm: The permutation, as anything `numpy.asarray` takes, or
        ``None``.
    :param n_channels: How many channels it permutes.
    :returns: ``perm`` as a numpy array, or ``None`` for ``None``.
    :raises ValueError: if ``perm`` is not a permutation of
        ``range(n_channels)``.
    """

    if perm is None:
        return None
    perm = numpy.asarray(perm)
    if perm.shape != (n_channels,) or not numpy.array_equal(
        numpy.sort(perm), numpy.arange(n_channels)
    ):
        raise ValueError(
            "perm must be a permutation of range({}), got {!r}.".format(
                n_channels, perm.tolist()
            )
        )
    return perm


def scatter_sites(pos, val, chan, n_channels, jitter, length, reverse_complement, perm):
    """Return one window's sites as the dense signal a draw of it reads.

    The read `SiteReader.window` makes of a window's slice of
    the arrays, for any reader holding a window's sites in that layout:
    each site at ``pos - jitter`` that falls inside ``[0, length)``,
    mirrored to ``length - 1`` less that offset and moved to channel
    ``perm[chan]`` for a mirrored draw, and two sites on one cell
    added.

    :param pos: The sites' offsets from the window's start.
    :param val: Their values.
    :param chan: Their channels.
    :param n_channels: How many channels the answer holds.
    :param jitter: The draw's offset into the window.
    :param length: The span to answer, in bases.
    :param reverse_complement: Whether to mirror the draw.
    :param perm: The scatter-form channel permutation a mirrored draw
        applies, already checked by `require_perm`, or ``None``.
    :returns: A ``float32`` numpy array of shape ``(n_channels,
        length)``.

    .. rubric:: Implementation notes

    Every channel scatters in one vectorised write, which the layout
    of `WindowSignalCache` exists to allow; `group_track`'s notes give
    the cost of the alternative.

    The reverse-complement is applied here, by writing each row to its
    mirrored offset and permuted channel, rather than afterwards by
    flipping the dense result. Afterwards means two passes over
    ``(channels, length)`` floats for the sake of the hundred or so rows
    per channel of counts that are not zero.
    """

    out = numpy.zeros((n_channels, length), dtype=numpy.float32)
    if len(pos) == 0:
        return out
    offset = numpy.asarray(pos) - jitter
    keep = (offset >= 0) & (offset < length)
    offset = offset[keep]
    channels = numpy.asarray(chan)[keep]
    if reverse_complement:
        offset = (length - 1) - offset
        if perm is not None:
            channels = perm[channels]
    # `add.at` rather than an assignment, so two rows on one position
    # sum instead of one of them winning. Unbuffered, and proportional
    # to the rows in the slice rather than to the span, which is what
    # keeps the single vectorised write worth having.
    #
    # Over a flat view with one computed index rather than over `out`
    # with a `(channels, offset)` pair. The two write the same cells,
    # sum duplicates alike and refuse the same out-of-range channel;
    # the pair makes numpy build a multi-dimensional iterator per call,
    # which measured about four times the cost at 68 channels.
    numpy.add.at(
        out.reshape(-1),
        channels.astype(numpy.intp) * length + offset,
        numpy.asarray(val)[keep],
    )
    return out


def channel_groups(channel_group_sizes, n_channels, label="channels"):
    """Return the group each channel pools into, refusing sizes that do not cover the channels.

    :param channel_group_sizes: How many consecutive channels each
        group pools, in group order.
    :param n_channels: How many channels there are.
    :param label: What the channels are, for the message.
    :returns: A `list`, one group number per channel, in channel order.
    :raises ValueError: if ``channel_group_sizes`` does not sum to
        ``n_channels``.
    """

    group_of = []
    for group, size in enumerate(channel_group_sizes):
        group_of.extend([group] * size)
    if len(group_of) != n_channels:
        raise ValueError(
            "channel_group_sizes sums to {} and there are {} {}; "
            "every channel belongs to exactly one group.".format(
                len(group_of), n_channels, label
            )
        )
    return group_of


def window_columns(windows, bound_columns):
    """Return a window set's bounds, and its rows grouped by contig.

    The decomposition every reader of a window set begins with, written
    once so that no two readers can disagree about which rows belong to
    a contig or which columns bound a window. They differ in what they
    do per contig and not in how they get there.

    :param windows: The window frame, as `group_track` takes it.
    :param bound_columns: Its start and end column names.
    :returns: ``(starts, ends, groups)``. ``starts`` and ``ends`` are
        ``int64`` over every window. ``groups`` pairs each contig with
        the ascending row indices on it, as
        `quadrat.sources.by_contig` answers them.

    .. rubric:: Implementation notes

    The contig column is taken through ``to_numpy`` rather than a
    comprehension over the Series, which is the same values built in
    Rust instead of one Python call per window -- about five times
    faster at every size measured.

    The grouping is `quadrat.sources.by_contig`'s, which a source
    splits a read by too.
    """

    lo_column, hi_column = bound_columns
    chroms = windows["chrom"].to_numpy().astype(str)
    starts = numpy.asarray(windows[lo_column], dtype=numpy.int64)
    ends = numpy.asarray(windows[hi_column], dtype=numpy.int64)

    return starts, ends, by_contig(chroms)


def group_track(
    windows,
    tracks,
    bound_columns=("sig_start", "sig_end"),
    *,
    scratch_dir=None,
    budget=None,
):
    """Group every channel's sites by the window they fall inside.

    Keeps only what the windows cover, which is the point: the windows
    are known before any signal is read, so a locus set that touches a
    quarter of the genome reads a quarter of the signal. A position
    covered by two overlapping windows is stored once per window, and
    that duplication is the price of a read that needs no search.

    Each channel is read through its `quadrat.sources.SignalSource`,
    one `quadrat.sources.SignalSource.sites` of each source for the
    windows on each contig, and holds a row per site the source
    answers. What a site is, and so what a channel costs, is the
    source's to state: `quadrat.sources.TrackSource` for a table of
    counts, which is as sparse as the positions recorded, and for one
    of coverage deltas, which is dense inside a covered window;
    `quadrat.sources.BigWigSource` for a bigWig, which is as dense as
    its values. A dense channel costs up to one row per base of every
    window, at the 10 bytes a row the result holds, which is more than
    a dense ``float32`` array of the same values would. Size a window
    set with dense channels by that bound rather than by what its
    sources hold; a `SiteReader.window` draw scatters every row of its
    window, so it slows in the same proportion.

    **What a grouping holds is fitted to ``budget`` rather than to the
    result**, apart from the result itself, which this returns in
    memory. The sites are spilled to a scratch directory as they are
    read and merged into the result from there, so the disk holds about
    10 bytes a site beside the result while it works, and that is
    removed before this returns. Three things are fitted to the budget,
    as `_build_sizes` sizes them. The sources that set ``concurrent``,
    as a bigWig's does, are read as many at once as half of it holds,
    up to eight and no more than the cores this process may use, and at
    least one, each allowed what a bigWig's read holds: a chunk of
    dense ``float32`` as `quadrat.stores.bigwig_windows` bounds it,
    typically 64 MiB, a mask of a quarter of it, and figwig's buffers
    for its reads, about 64 MiB at the 32 KiB blocks ENCODE's bigWigs
    are written in, more where a read spans more blocks. A run of sites
    is flushed at half of what those reads leave, or of a quarter of
    the budget where they leave less, and a block is sized to the whole
    budget, both at the cost a site has while it is put in order.

    What is not fitted to it is these. A source's sites on a contig
    are read whole, at 26 bytes a site while a part of them is placed
    and 18 once placed (about 400 MiB for a dense bigWig's channel over
    16,000 windows of 1,000 bases on one contig), so they are the
    smallest unit a run takes, and as many of them as sources are read
    at once, and one more, are held at a time. What a source holds
    while it reads is its own: a table reads its contig's rows whole,
    however few sites its windows hold, 16 bytes a row held by polars
    as `quadrat.stores.chrom_track` reads them, and for coverage 16 a
    row of numpy while `quadrat.stores.coverage_levels` sums them, so
    100 one-base windows over a contig of 400,000 deltas peak at 6.4 MB
    of numpy against at most 3,600 bytes for their sites. A block takes
    at least one window, so one window's sites over every channel are
    the smallest unit the merge takes. A source keeps what it opened
    until its group is done, as `_concurrent_groups` states: for a
    bigWig its data index, 32 bytes a data block, about 6.4 MB for one
    of 200,000 blocks, for each of a group's 32. And where the scratch
    directory is a tmpfs, the spill, and a result written beside it,
    are memory. Below about 192 MiB, a budget with a bigWig channel is
    exceeded by one read's buffers, the smallest run and the sites
    waiting to join it.

    Needs whatever its sources' reads need and nothing else: a table or
    a bigWig is grouped on the base install, and a source that needs
    the ``pileup`` extra states that it does. This is the one statement
    of when a read of tracks needs the extra, which the callers point
    to.

    :param windows: A `polars.DataFrame` carrying ``chrom`` and the
        two columns ``bound_columns`` names, one row per window. Row
        order is the window index every reader of the result addresses
        by. Refused by type: a frame of another library groups
        correctly here and then cannot be persisted, so every read of
        its entry would be a miss.
    :param tracks: One entry per source, in channel order, as
        `quadrat.sources.track_list` takes them, each of any shape
        `quadrat.sources.as_source` accepts: a source, already
        prepared, or shorthand for one.
    :param bound_columns: The window's start and end column names.
        The signal is grouped over the output window and a control over
        the wider input window, which is the whole of why this is a
        parameter.
    :param scratch_dir: Where the grouping's scratch directory is made,
        as `make_scratch_dir` takes it, which on many compute nodes
        defaults to a tmpfs, i.e., to memory.
    :param budget: The bytes the grouping is sized to, as a positive
        integer, or ``None`` for half of what
        `quadrat.pileup.plan.memory_budget` reads, or of 4 GiB where it
        reads nothing. What it covers, and what it cannot split, is
        stated above.
    :returns: ``(offsets, pos, val, chan, n_channels)``.

        ``offsets`` is one-dimensional over windows, ``int64``, of
        length ``len(windows) + 1``. Window ``i``'s rows are
        ``pos[offsets[i]:offsets[i + 1]]`` and the same slice of
        ``val`` and ``chan``. There is no channel axis in it.

        Every channel's rows for one window live in that single slice,
        interleaved, with the channel index carried per row in
        ``chan`` (``int16``). ``pos`` is ``int32`` and holds the offset
        from the window's own ``bound_columns[0]``, not an absolute
        coordinate; ``val`` is ``float32``.

        The arrays are a function of the rows alone: the same windows
        and tracks reproduce them byte for byte whatever order the
        rows arrive in. Within a slice, rows are ordered by offset, then
        channel, then value.

        ``n_channels`` is the sources' channels together, returned
        because the arrays cannot recover it: a trailing channel with
        no rows in any window leaves no trace in ``chan``.
    :raises TypeError: if ``windows`` is not a `polars.DataFrame`, if
        ``tracks`` is a single track or an unordered collection of
        them, if a track is of no shape a track can take, or if
        ``budget`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises ValueError: if there are more channels than ``int16`` can
        index, for a track `quadrat.sources.as_source` refuses or a
        bigWig figwig cannot read, if ``budget`` is less than one, or,
        where ``budget`` is ``None``, where
        `quadrat.pileup.plan.memory_budget` raises.
    :raises FileNotFoundError: if a track path does not exist, or
        ``scratch_dir`` names a directory that does not, as
        `make_scratch_dir` states.
    :raises OSError: for a track `quadrat.sources.as_source` cannot read,
        or if the scratch directory cannot be made or written.
    :raises: also whatever a source's read raises.

    .. rubric:: Implementation notes

    Grouped by window rather than by ``(channel, window)``. Grouping
    the other way would make a read one Python iteration per channel,
    each over a handful of elements and so almost all interpreter
    overhead; this way every channel scatters in a single vectorised
    write, which is 4.3x faster at ten channels and the difference
    between the read being linear in channel count or not.

    A source answers the sites, and nothing here turns rows or dense
    values into them: `quadrat.sources.count_sites` places a table's
    counts by two searches a window over the contig's ascending rows,
    `quadrat.sources.coverage_sites` expands only the runs of a
    window whose coverage is not zero, and
    `quadrat.sources.BigWigSource.read` takes the bases of each dense
    chunk that are sites. One implementation of each, which a read at a
    draw and a build of a cache both go through, so the two cannot
    disagree.

    The sources that do not set ``concurrent`` are read one after
    another, contig by contig (`_spill_serial`). Those that do are
    taken `_SOURCES_PER_GROUP` to a group, every contig of one group
    read before the next group, several reads at once on one pool
    (`_spill_concurrent`), and released after it, so what a source
    holds open follows the group and not the channel count. Every
    source is opened, and so verified, before anything is read.

    The grouping runs in two passes. The first reads, and its unit is a
    run: some of one contig's channels' sites, every site of a channel
    on the contig in one run, put in order and appended to the spill
    (`_Spill`). Sites wait for a run contig by contig; once the sites
    waiting on every contig reach what `_build_sizes` sizes a run to,
    the contig being added to is flushed, and every contig is flushed
    at its end, so a run may be shorter than that or, holding whole
    channels, longer. The second lays out
    ``offsets`` from the sites counted per window, maps ``pos``, ``val``
    and ``chan`` at their full length, and fills them a block at a time
    (`_Spill.merge`): consecutive windows of one contig, as many as fit
    the budget, gathered from every run on the contig, put in order
    again and scattered to their slots. The rows of one window come from
    several runs and interleave by offset, which is why the runs cannot
    simply be laid end to end.

    Sites are put in order by one stable sort over a single integer
    key, the window index, the offset and the channel packed together,
    rather than by a sort over four keys: over 4M sites in random order
    the four-key sort takes 2.6 s and the one-key sort 1.0 s, and sites
    that arrive near their order, as a coverage channel's do, sort
    faster still. The value is a key only where two sites share the
    other three, e.g., where a channel of counts records a position
    twice on the contig, which a source that sets ``distinct`` promises
    not to answer, and those sites take the four-key sort, as do
    sites whose packed key would not fit in 64 bits (`quadrat.sources.site_order`).
    A block's sort keeps the order a run gave such sites
    (`_Spill.merge`), so the arrays are those one sort over the
    contig's every site would make, however many runs and blocks the
    budget splits them into.

    A site is held at 18 bytes while it waits to be ordered: an
    ``int64`` window index, an ``int32`` offset, a ``float32`` value and
    an ``int16`` channel, the widths every site is narrowed to as it
    is placed. Ordering adds the sort's key and
    permutation, the ordered index, and one column at a time of the
    ordered copy, and the most that measures at is
    `_ORDERING_BYTES_PER_SITE`. The spill keeps 10 bytes a site, the
    window index being recovered as `_Spill` states, and the result
    keeps the same 10, which a block writes through the mapping rather
    than holding.
    """

    sources = _checked_sources("group_track", "tracks", tracks)
    require_windows("group_track", windows)
    budget = _checked_budget(budget)
    cache, _ = _built_cache(
        windows, sources, bound_columns, "memory", scratch_dir, budget
    )
    return (*cache._arrays(), cache.n_channels)


def window_group_sums(
    windows,
    tracks,
    channel_group_sizes,
    bound_columns=("sig_start", "sig_end"),
    *,
    memory_budget=None,
):
    """Return the total signal per window per channel group, without densifying.

    The totals are summed in ``float64``, per window rather than per
    batch, so a locus's total does not depend on how the windows were
    batched.

    A channel's total over a window is what its source's
    `quadrat.sources.SignalSource.totals` answers, as `source_totals`
    reads them, pooled as `pooled_totals` pools them. For a table and
    for a bigWig that is what the window's sites add up to, taken from
    the values as they are stored. Needs whatever the sources' reads
    need, as `group_track` states.

    On a channel of coverage deltas that total is the area under the
    window's coverage, i.e., its per-base coverage summed, rather than
    a count of records: each record adds the bases it covers that
    fall inside the window. That is about the read length times the
    records only where every record lies inside the window, and less
    where one overhangs an end. A band chosen for counts therefore shifts at both
    ends when it is applied to such a total, e.g., by
    `quadrat.loci.within_counts`: five 20-base records inside a window
    total 5 as 5' counts and 100 as coverage, so the floor is cleared
    by fewer records than on counts and the ceiling exceeded by fewer
    too. Nothing refuses a band for the kind of channel it is applied
    to.

    On a bigWig channel the total is its per-base values summed over the
    window, read as `quadrat.stores.bigwig_windows` reads them, so a NaN
    counts as zero. Whether that is a count, an area or something else
    is the bigWig's to say: a bigWig of 5' counts totals as the counts
    track of the same reads does, and one of coverage as a channel of
    coverage deltas does.

    Each window's totals are added in a fixed order whatever order the
    reads finish in, so they do not depend on the machine, as
    `pooled_totals` states the order.

    :param windows: A `polars.DataFrame` carrying ``chrom`` and the
        two columns ``bound_columns`` names, one row per window.
    :param tracks: One entry per source, in channel order, as
        `group_track` takes them.
    :param channel_group_sizes: How many consecutive channels each
        group pools, in group order. Must sum to the channel count.
    :param bound_columns: The window's start and end column names, as
        `group_track` takes them.
    :param memory_budget: The bytes this process may use, as
        `source_totals` takes it, which decides only how many sources
        are read at once, never the totals, so a smaller budget reads
        fewer at once and takes longer.
    :returns: A `torch.Tensor` of shape ``(len(windows),
        len(channel_group_sizes))`` and dtype ``float32``.
    :raises ValueError: if ``channel_group_sizes`` does not sum to
        the channel count, if ``memory_budget`` is less than one, where
        it is ``None`` and `quadrat.pileup.plan.memory_budget` raises,
        or for a track `quadrat.sources.as_source` refuses or a bigWig
        figwig cannot read.
    :raises TypeError: if ``tracks`` is a single track or an unordered
        collection of them, if a track is of no shape a track can
        take, or if ``memory_budget`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises FileNotFoundError: if a track path does not exist.
    :raises OSError: for a track `quadrat.sources.as_source` cannot read.
    :raises: whatever a source's ``totals`` raises, as `source_totals`
        states.

    .. rubric:: Implementation notes

    This replaces summing a dense ``(windows, channels, span)`` tensor
    to take a percentile of it, which is the eager form of the same
    question and costs the memory this module exists to avoid.

    ``tracks`` accepts what `group_track` accepts because a caller who
    can build a cache over a track set should be able to total it, and
    ``bound_columns`` is the same parameter there and here because
    totalling a control over the wider input window is the same
    question as grouping one over it. ``channel_group_sizes`` is named
    for the axis it pools, because `group_track` groups by window
    instead.

    A source totals a window without listing its sites wherever it
    can, which is why this is not a sum over a grouping: a table of
    counts totals a window from the values of its own rows, found by a
    search at both of its bounds, and one of coverage from each run's
    level times its width, as `quadrat.sources.rows_window_totals`
    states, so nothing per base is built and a coverage channel costs
    about what a channel of counts with the same rows does. A bigWig
    has no rows to sum, and is totalled by reading every base of every
    window, as `quadrat.sources.BigWigSource` states: a read of the
    windows, as grouping them is. The windows are decoded again for
    each total asked of them and to group them; measured, a total is a
    small part of a grouping -- 0.07 s against 3.86 s for 8 channels
    over 8,000 windows -- so the reads are not shared.
    """

    torch = import_on_first_use("torch")
    sources = as_sources("window_group_sums", "tracks", tracks)
    n_windows = len(windows)

    # Checked above the empty-window return: an inconsistent grouping
    # is the caller's mistake whether or not there is a window to apply
    # it to, and refusing it only sometimes is worse than either answer.
    channel_groups(
        channel_group_sizes, sum(source.n_channels for source in sources), "tracks"
    )

    # Ahead of the empty answer, so a budget is refused whether or not
    # there is a window to total.
    resolve_memory_budget(memory_budget)
    if n_windows == 0:
        return torch.from_numpy(
            numpy.zeros((0, len(channel_group_sizes)), dtype=numpy.float32)
        )

    return pooled_totals(
        source_totals(windows, sources, bound_columns, memory_budget=memory_budget),
        sources,
        channel_group_sizes,
    )


def source_totals(
    windows, sources, bound_columns=("sig_start", "sig_end"), *, memory_budget=None
):
    """Return every channel's total over every window, as the sources' ``totals`` answer them.

    The sources that set ``concurrent`` are read as many at once as a
    grouping reads over the same sources for the same resolved budget,
    `_SOURCES_PER_GROUP` of them opened at a time and released after,
    and the rest one after another, contig by contig, and released at
    the end. A stack is read as the sources it holds. The order the
    reads finish in decides nothing: every total is placed by its
    window and its channel.

    :param windows: The window frame, as `group_track` takes it.
    :param sources: The `quadrat.sources.SignalSource` of each channel
        or channels, in channel order, prepared.
    :param bound_columns: The window's start and end column names.
    :param memory_budget: The bytes this process may use, as
        `resolve_memory_budget` resolves it for one rank; it decides
        only how many sources are read at once, never the totals.
    :returns: A ``float64`` array of shape ``(len(windows), channels)``.
    :raises TypeError: if ``memory_budget`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises ValueError: if ``memory_budget`` is less than one, or where
        it is ``None`` and `quadrat.pileup.plan.memory_budget` raises.
    :raises: whatever a source's ``totals`` raises.
    """

    sources = leaves(sources)
    totals = numpy.zeros(
        (len(windows), sum(source.n_channels for source in sources)),
        dtype=numpy.float64,
    )
    starts, ends, groups = window_columns(windows, bound_columns)
    serial, concurrent = _serial_and_concurrent(sources)
    channels_at_once = _build_sizes(
        _grouping_budget(resolve_memory_budget(memory_budget)), len(concurrent)
    )[1]

    def place(rows, first, source, read):
        totals[rows, first : first + source.n_channels] = numpy.asarray(read).reshape(
            len(rows), source.n_channels
        )

    with contextlib.closing(_concurrent_groups(concurrent)) as each_group:
        for group in each_group:
            items = [
                ((contig, member), source)
                for contig in range(len(groups))
                for member, (_, source) in enumerate(group)
            ]
            with _concurrent_reads(items, channels_at_once) as read:
                del items
                for (contig, member), total in read(
                    lambda key, source, threads: source.totals(
                        numpy.repeat(groups[key[0]][0], len(groups[key[0]][1])),
                        starts[groups[key[0]][1]],
                        ends[groups[key[0]][1]],
                        threads=threads,
                    )
                ):
                    place(groups[contig][1], *group[member], total)
            # The read holds the group's sources; let go before the
            # next group's are read.
            del read

    try:
        for chrom, rows in groups:
            chroms = numpy.repeat(chrom, len(rows))
            for first, source in serial:
                place(
                    rows, first, source, source.totals(chroms, starts[rows], ends[rows])
                )
    finally:
        for _, source in serial:
            source.release()

    return totals


def pooled_totals(totals, sources, channel_group_sizes):
    """Return per-channel totals pooled into channel groups, as the loader's filters weigh them.

    Each group's channels are added in ``float64`` in one fixed order,
    whatever read them and in whatever order: the channels of the
    sources that set ``concurrent`` first, in channel order, then the
    rest in channel order. The result is answered as ``float32``.

    :param totals: A ``float64`` array of shape ``(windows, channels)``,
        as `source_totals` answers it.
    :param sources: The sources the channels are read from, in channel
        order, a stack counting as the sources it holds.
    :param channel_group_sizes: How many consecutive channels each
        group pools, in group order, summing to the channel count.
    :returns: A `torch.Tensor` of shape ``(windows,
        len(channel_group_sizes))`` and dtype ``float32``.
    :raises ValueError: as `channel_groups` raises.

    .. rubric:: Implementation notes

    The order is the one totals have always been added in, a bigWig's
    before a table's, kept so a total is the same to the bit as it was
    when each kind was read by code of its own; a sum of three or more
    channels in one group can differ in its last bit with the order.
    """

    torch = import_on_first_use("torch")
    sources = leaves(sources)
    group_of = channel_groups(channel_group_sizes, totals.shape[1], "tracks")
    pooled = numpy.zeros((len(totals), len(channel_group_sizes)), dtype=numpy.float64)
    for members in _serial_and_concurrent(sources)[::-1]:
        for first, source in members:
            for channel in range(first, first + source.n_channels):
                pooled[:, group_of[channel]] += totals[:, channel]
    return torch.from_numpy(pooled.astype(numpy.float32))


def resolve_memory_budget(memory_budget=None, world_size=None, *, verbose=False):
    """Return the bytes this process may use, as `window_cache` takes them.

    An explicit ``memory_budget`` is this process's own and is answered
    as given. ``None`` takes what `quadrat.pileup.plan.memory_budget`
    answers, which states how it reads ``QUADRAT_MEMORY_BUDGET`` and
    the machine, or 4 GiB where it answers nothing. That figure is the node's, every process
    of a job sharing it, so where ``world_size`` is above ``1`` it is
    divided among the ranks on this node: ``LOCAL_WORLD_SIZE`` as
    ``torchrun`` sets it, then ``SLURM_NTASKS_PER_NODE``, then the largest
    count of ``SLURM_TASKS_PER_NODE``, and otherwise ``world_size``
    itself, as though every rank were on this node; never more than
    ``world_size``. That fallback cannot over-commit the node; the
    variables are trusted as stating this node's ranks, so ranks a
    launcher starts inside one SLURM task should be told their count
    through ``LOCAL_WORLD_SIZE``. Where the budget is divided, the
    verbose line names the variable the count came from, or says it was
    assumed.

    :param memory_budget: A positive integer of bytes, or ``None``.
    :param world_size: How many ranks train at once, or ``None`` for
        one.
    :param verbose: Whether to print the budget and where it came from.
    :returns: The budget, as an `int`.
    :raises TypeError: if ``memory_budget`` or ``world_size`` is not an
        integer as `quadrat._engine.require_integer` takes one.
    :raises ValueError: if either is less than one, or where
        ``memory_budget`` is ``None`` and
        `quadrat.pileup.plan.memory_budget` raises.
    """

    memory_budget = _checked_budget(
        memory_budget, "memory_budget", "this process may use"
    )
    world_size = _checked_world_size(world_size)
    if memory_budget is not None:
        source = "as memory_budget gives it"
    else:
        memory_budget, found = memory_budget_and_source()
        if memory_budget is None:
            memory_budget, source = _UNKNOWN_BUDGET_BYTES, "assumed, none being read"
        else:
            source = "from " + found
        ranks, counted_by = _ranks_per_node(world_size)
        if ranks > 1:
            memory_budget = max(1, memory_budget // ranks)
            source += ", divided among {} ranks on this node ({})".format(
                ranks, counted_by
            )
    if verbose:
        print("\nMemory budget: {}, {}".format(_bytes_text(memory_budget), source))
    return memory_budget


def resolve_residency(residency=None):
    """Return where a cache keeps its arrays, resolving ``None`` from the start method.

    A member of `RESIDENCIES` is answered as given. ``None`` resolves to
    ``"memory"`` under ``fork`` and to ``"mapped"`` under any other
    start method, as the notes explain. It weighs neither the cache's
    size nor the ranks, which `window_cache` weighs after it, as it
    states.

    :param residency: A member of `RESIDENCIES`, or ``None`` to resolve
        from the start method.
    :returns: A member of `RESIDENCIES`.
    :raises ValueError: if ``residency`` is neither and not ``None``.

    .. rubric:: Implementation notes

    Both residencies are correct and which is faster depends entirely
    on how loader workers start, so ``None`` asks the start method
    rather than making the caller state it.

    Under ``fork`` the parent's arrays are already shared
    copy-on-write, so keeping them in memory costs nothing extra and
    avoids the page-fault indirection a mapping adds: 210 us per sample
    against 267 us mapped, on a ten-channel set. Under ``spawn`` there
    is no sharing to inherit and the arrays would be pickled into every
    worker, once each -- flat for a mapped cache and linear in cache
    size otherwise, 9.4 s against 34.7 s to the first batch at four
    channels, diverging from there.

    Per call rather than frozen at import, because
    ``multiprocessing.set_start_method`` is idiomatically called from
    inside ``if __name__ == "__main__":``, after the import that pulled
    this package in, so a frozen answer samples the platform default
    and a program that deliberately chose ``fork`` to get the sharing
    is handed the mapped form anyway.

    The read is ``allow_none=True``, which is a correctness
    requirement rather than a preference: ``allow_none=False``
    *assigns* the default context when none has been chosen, so asking
    the question would answer it, and a caller who had not yet reached
    their ``set_start_method`` could no longer call it.

    The platform's default, for a method not yet chosen, is read from
    `multiprocessing.get_all_start_methods`, which documents its first
    entry as that default and binds nothing. So the answer follows how
    the program will in fact start its workers even before the program
    has said so, and asking still does not decide it. The alternative
    -- treating unchosen as unknown and taking the residency that is
    correct under either method -- is only slower, but it is slower on
    the default path of every program that never calls
    ``set_start_method``, which is most of them.
    """

    if residency is None:
        return "memory" if _start_method() == "fork" else "mapped"
    if residency not in RESIDENCIES:
        raise ValueError(
            "residency must be one of {} or None, got {!r}.".format(
                ", ".join(repr(value) for value in RESIDENCIES), residency
            )
        )
    return residency


def _built_cache(windows, sources, bound_columns, residency, scratch_dir, budget):
    """Group ``sources`` into a cache held where the resolved ``residency`` says, with its report.

    ``residency`` is a member of `RESIDENCIES`, already resolved. Either
    groups straight into a scratch directory `owned_scratch_dir` makes,
    so the arrays are never held while they are grouped; ``"memory"``
    then loads them as `_loaded` loads a scratch cache, removing the
    directory. Answers ``(cache, report)``, the report a
    `_GroupingReport`.
    """

    with _unwrapped_writes(), owned_scratch_dir(scratch_dir) as root:
        meta, report = _group_into(root, windows, sources, bound_columns, budget)
    cache = WindowSignalCache(mapped_dir=root, n_channels=meta["n_channels"], meta=meta)
    if residency == "memory":
        cache = _loaded(cache, owned=True)
    return cache, report


def _checked_sources(caller, label, tracks):
    """Read a grouping's tracks as sources, refusing them as `group_track` refuses them.

    ``caller`` and ``label`` name the function and the argument for the
    message. Every track is opened, and so verified, as
    `quadrat.sources.as_source` opens it, before anything is read, and
    a stack is answered as its `quadrat.sources.leaves`.
    """

    def within_limit(n_channels):
        limit = numpy.iinfo(numpy.int16).max
        if n_channels > limit:
            raise ValueError(
                "more channels than the grouped layout's channel index can "
                "hold: {} against a limit of {}.".format(n_channels, limit)
            )

    tracks = track_list(caller, label, tracks)
    # Checked before a track is opened, each entry being a channel at
    # least, and again once the sources say how many they are: the
    # limit belongs to the layout, and no input is worth reading once
    # it is exceeded.
    within_limit(len(tracks))
    sources = leaves(as_source(track) for track in tracks)
    within_limit(sum(source.n_channels for source in sources))
    return sources


def _concurrent_groups(concurrent):
    """Yield the sources read several at once, `_SOURCES_PER_GROUP` at a time, releasing each group after it.

    ``concurrent`` is as `_serial_and_concurrent` answers it. A source
    keeps what it opens from its first read on, so a group's sources
    are released as soon as the next group is asked for, or the
    generator is closed, however its consumer left: what is held open
    follows the group and not the channel count.
    """

    for at in range(0, len(concurrent), _SOURCES_PER_GROUP):
        group = concurrent[at : at + _SOURCES_PER_GROUP]
        try:
            yield group
        finally:
            for _, source in group:
                source.release()


def _serial_and_concurrent(sources):
    """Split sources into those read one at a time and those read several at once.

    Answers ``(serial, concurrent)``, each a `list` of ``(first
    channel, source)`` in channel order, as
    `quadrat.sources.SourceStack.members` pairs them.
    """

    members = SourceStack(sources).members()
    return (
        [member for member in members if not member[1].concurrent],
        [member for member in members if member[1].concurrent],
    )


def _checked_budget(budget, name="budget", what="a grouping is sized to"):
    """Answer ``budget`` as a plain `int`, or ``None``, refusing what `group_track` refuses.

    ``name`` and ``what`` are the parameter's name and what its bytes
    are, for the refusal.
    """

    if budget is None:
        return None
    budget = require_integer(name, budget)
    if budget < 1:
        raise ValueError(
            "{} is the bytes {} and must be at least 1, got {}.".format(
                name, what, budget
            )
        )
    return budget


def _checked_world_size(world_size):
    """Answer ``world_size`` as a plain `int`, ``None`` as ``1``, refusing one below that."""

    if world_size is None:
        return 1
    world_size = require_integer("world_size", world_size)
    if world_size < 1:
        raise ValueError(
            "world_size is how many ranks train at once and must be at least "
            "1, got {}.".format(world_size)
        )
    return world_size


def _ranks_per_node(world_size):
    """Return ``(ranks, counted_by)`` for the ranks sharing this node, as `resolve_memory_budget` reads them.

    ``counted_by`` says, in words for the verbose line, where the count
    came from.
    """

    if world_size <= 1:
        return 1, None
    for name in ("LOCAL_WORLD_SIZE", "SLURM_NTASKS_PER_NODE"):
        count = os.environ.get(name, "").strip()
        if count.isascii() and count.isdigit() and int(count) >= 1:
            return min(world_size, int(count)), "from " + name
    # One count per node, in node order and with repeats, e.g., `1,2(x3)`,
    # and this node's is not marked: the largest can over-divide a node
    # but never over-commit one.
    counts = re.findall(
        r"([0-9]+)(?:\(x[0-9]+\))?(?:,|$)", os.environ.get("SLURM_TASKS_PER_NODE", "")
    )
    if counts and max(int(count) for count in counts) >= 1:
        return min(world_size, max(int(count) for count in counts)), (
            "from SLURM_TASKS_PER_NODE"
        )
    return world_size, "assumed from world_size"


def _grouping_budget(memory_budget):
    """Return the bytes a grouping is sized to out of ``memory_budget``, `_BUILD_SHARE` of it."""

    return max(1, int(memory_budget * _BUILD_SHARE))


def _start_method():
    """Return how workers will start, without choosing it; see `resolve_residency`."""

    method = multiprocessing.get_start_method(allow_none=True)
    if method is None:
        method = multiprocessing.get_all_start_methods()[0]
    return method


def _residency_and_reason(residency, nbytes, memory_budget, world_size):
    """Return ``(residency, reason)`` for caches of ``nbytes``, by the rule `window_cache` states.

    `resolve_residency` first, which answers a named residency and maps
    under any start method but ``fork``; then ``world_size`` and the
    share of ``memory_budget``. The reason completes a sentence after a
    colon, for the verbose line.
    """

    resolved = resolve_residency(residency)
    if residency is not None:
        return resolved, "as residency asks"
    if resolved == "mapped":
        return resolved, "workers start by {}".format(_start_method())
    if world_size > 1:
        return "mapped", "{} ranks train at once".format(world_size)
    over = nbytes > memory_budget * _RESIDENT_SHARE
    return ("mapped" if over else "memory"), "{} is {} {:.0%} of the {} budget".format(
        _bytes_text(nbytes),
        "over" if over else "within",
        _RESIDENT_SHARE,
        _bytes_text(memory_budget),
    )


def _held_where(signal, control, residency, memory_budget, world_size, owned, verbose):
    """Return ``(signal, control)`` held where `_residency_and_reason` resolves for them, by the rule `window_cache` states.

    Both arrive mapped and leave loaded where the rule says
    ``"memory"``, sized by `WindowSignalCache.nbytes` from their
    ``meta``, so deciding maps nothing.
    ``owned`` says whether their directories are scratch this process
    made, removed once loaded, rather than an entry's, which never is.
    """

    nbytes = sum(cache.nbytes() for cache in (signal, control) if cache is not None)
    chosen, reason = _residency_and_reason(residency, nbytes, memory_budget, world_size)
    if chosen == "memory":
        signal, control = (
            None if cache is None else _loaded(cache, owned)
            for cache in (signal, control)
        )
    if verbose:
        print(
            "\n{} the window caches: {}".format(
                "Holding in memory" if chosen == "memory" else "Mapping", reason
            )
        )
    return signal, control


def _loaded(cache, owned):
    """Return a mapped ``cache`` loaded into memory, removing its directory where ``owned``.

    An owned directory is removed whether the load returns or raises.
    ``cache`` must hold no mapping of its own, or an unlinked file would
    stay resident while it lived: a cache fresh from
    `WindowSignalCache.adopt` or `_built_cache` holds none, and sizing
    it by `WindowSignalCache.nbytes` from its ``meta`` keeps it so.
    """

    try:
        arrays = _loaded_arrays(cache.mapped_dir, unlink=owned)
    finally:
        # Whether the load returns or raises: a failed load on a tmpfs
        # is the worst moment to hold the rest of a cache until exit.
        if owned:
            shutil.rmtree(cache.mapped_dir, ignore_errors=True)
            _unregistered(cache.mapped_dir)
    return WindowSignalCache(*arrays, n_channels=cache.n_channels, meta=cache.meta)


def _loaded_arrays(directory, unlink):
    """Load the four arrays in ``directory`` into memory, unlinking each as it is loaded where ``unlink``.

    So a scratch directory on a tmpfs holds an array twice only while
    that one is read.
    """

    arrays = []
    for name in _ARRAY_NAMES:
        path = os.path.join(directory, name + ".npy")
        arrays.append(numpy.load(path))
        if unlink:
            os.remove(path)
    return arrays


def _array_lengths(meta):
    """Yield ``(name, width, length)`` for each array, the length fixed by the counts ``meta`` records.

    :raises ValueError: if the counts are absent or are not counts.
    """

    if not isinstance(meta, dict):
        raise ValueError(
            "an entry records no array counts to verify against, got {!r}.".format(meta)
        )
    try:
        windows, sites = int(meta["n_windows"]), int(meta["n_sites"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            "an entry's array counts are not counts: {!r}.".format(meta)
        ) from None
    for name, width, per_window in _ARRAY_WIDTHS:
        yield name, width, windows + 1 if per_window else sites


def _unregistered(root):
    """Drop the exit hook `owned_scratch_dir` registered for ``root``, if it holds one."""

    reap = _scratch_reaps.pop(root, None)
    if reap is not None:
        atexit.unregister(reap)


def _bytes_text(count):
    """Return ``count`` bytes in GiB, or in MiB or bytes where smaller than one of those."""

    if count >= 2**30:
        return "{:.2f} GiB".format(count / 2**30)
    if count >= 2**20:
        return "{:.1f} MiB".format(count / 2**20)
    return "{:,} byte{}".format(count, "" if count == 1 else "s")


def _group_into(directory, windows, sources, bound_columns, budget):
    """Group ``sources`` over ``windows`` straight into four array files, and answer ``(meta, report)``.

    The grouping `group_track` states, written as ``offsets.npy``,
    ``pos.npy``, ``val.npy`` and ``chan.npy`` into ``directory``, an
    existing directory -- the files `write_cache_arrays` writes for the
    same arrays, byte for byte -- rather than held. ``sources`` are as
    `_checked_sources` answers them and ``budget`` as `_checked_budget`
    does. What it holds while it works is fitted to ``budget``, as
    `group_track` states, and what it spills on the way is a scratch
    directory inside ``directory``, removed before this returns, whether
    it returns or raises; the array files are left in place where it
    raises. Answers the arrays' counts, as `array_meta` returns them,
    and a `_GroupingReport` of how the work was split.
    """

    starts, ends, groups = window_columns(windows, bound_columns)
    n_channels = sum(source.n_channels for source in sources)
    serial, concurrent = _serial_and_concurrent(sources)
    budget, channels_at_once, run_sites, block_sites = _build_sizes(
        budget, len(concurrent)
    )
    # The widest window bounds every offset, which is what lets one
    # integer key order sites; see `quadrat.sources.site_order`.
    width = max(1, int((ends - starts).max())) if len(windows) else 1

    with _Spill(directory, len(windows), width, n_channels, run_sites) as spill:
        _spill_serial(spill, serial, groups, starts, ends)
        channel_groups = _spill_concurrent(
            spill, concurrent, groups, starts, ends, channels_at_once
        )
        blocks = spill.merge(block_sites)

    report = _GroupingReport(
        budget=budget,
        channels_at_once=channels_at_once,
        run_sites=run_sites,
        block_sites=block_sites,
        channel_groups=channel_groups,
        runs=spill.runs,
        blocks=blocks,
        spilled_bytes=spill.spilled_bytes,
    )
    return _array_counts(n_channels, len(windows), int(spill.counts.sum())), report


def _array_counts(n_channels, n_windows, n_sites):
    """Return the three counts `array_meta` documents, in its one spelling."""

    return {
        "n_channels": int(n_channels),
        "n_windows": int(n_windows),
        "n_sites": int(n_sites),
    }


def _commit_entry(cache_dir, key, peak_windows, negative_windows, fills):
    """Stage one entry, fill each kind's arrays, write the window tables and commit it.

    ``fills`` are ``(kind, fill)`` pairs, ``"signal"`` first and
    ``"control"`` where there are controls, ``fill`` taking the kind's
    directory, writing the four arrays into it and answering their
    counts as `array_meta` returns them. Answers the entry's root once
    it is committed with the record `write_window_cache` documents. A
    `_CacheWriteError` anywhere (i.e., staging, a fill, a table or the
    commit) removes what was staged and answers ``None``; anything else
    removes it and propagates.

    .. rubric:: Implementation notes

    Commits through `stage_directory` and `commit_directory`, whose
    docstrings carry the ordering argument and what each crash point
    leaves behind. The cache directory itself is not created here:
    `makedirs` on the staging path creates every parent it needs, so a
    cache directory several levels below anything that exists comes
    into being with the first entry written into it.

    The window frames are written with polars rather than pandas.
    pandas reaches Parquet through pyarrow, and pyarrow arrives in this
    tree only under the ``pileup`` extra, so through pandas an entry
    could be neither written nor read on a base install, and because
    a failed write is swallowed that would be a silent permanent miss
    rather than an error.
    """

    root = os.path.join(cache_dir, key)
    staging = None
    try:
        with _writing():
            staging = stage_directory(root)
        metas = {}
        for kind, fill in fills:
            directory = os.path.join(staging, kind)
            with _writing():
                os.makedirs(directory)
            metas[kind] = fill(directory)
        files = ["peaks.parquet", "negatives.parquet"]
        for kind in metas:
            files += [os.path.join(kind, name + ".npy") for name in _ARRAY_NAMES]
        control_meta = metas.get("control")
        record = {
            "version": MANIFEST_VERSION,
            "files": {name: None for name in files},
            "cache_version": CACHE_VERSION,
            "key": key,
            "signal_channels": int(metas["signal"]["n_channels"]),
            "control_channels": (
                None if control_meta is None else int(control_meta["n_channels"])
            ),
            "signal_meta": metas["signal"],
            "control_meta": control_meta,
        }
        # Any failure from here on is the entry's, a table polars cannot
        # write included.
        with _writing(Exception):
            peak_windows.write_parquet(os.path.join(staging, "peaks.parquet"))
            negative_windows.write_parquet(os.path.join(staging, "negatives.parquet"))
            commit_directory(root, staging, record)
        return root
    except BaseException as error:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        if isinstance(error, _CacheWriteError):
            return None
        raise


def _print_reports(reports):
    """Print how each grouping of a build was split, as `window_cache` reports it.

    The budget is printed as `_bytes_text` prints it, so a small budget
    does not print as zero.
    """

    def counted(count, noun):
        return "{:,} {}{}".format(count, noun, "" if count == 1 else "s")

    for kind, report in reports.items():
        budget = _bytes_text(report.budget)
        bigwigs = ""
        if report.channels_at_once:
            bigwigs = "channels read {} at a time in {}, ".format(
                report.channels_at_once, counted(report.channel_groups, "group")
            )
        print(
            "\nGrouped the {} channels to a budget of {}: {}{} flushed at {} "
            "({:.1f} MiB spilled), merged in {} sized to {}".format(
                kind,
                budget,
                bigwigs,
                counted(report.runs, "run"),
                counted(report.run_sites, "site"),
                report.spilled_bytes / 2**20,
                counted(report.blocks, "block"),
                counted(report.block_sites, "site"),
            )
        )


@contextlib.contextmanager
def _unwrapped_writes():
    """Raise a `_CacheWriteError` as the failure `_writing` took it from.

    So the one fault an entry's build tells apart reaches a caller as
    what the write raised (e.g., a `PermissionError` as one), and
    `_CacheWriteError` never leaves this module.
    """

    try:
        yield
    except _CacheWriteError as error:
        cause = error.__cause__
        if cause is None:
            raise
        raise cause from cause.__cause__


@contextlib.contextmanager
def _writing(faults=OSError):
    """Raise a failure of a write to a cache directory as a `_CacheWriteError`.

    ``faults`` are what counts as one, `OSError` unless a caller says
    otherwise. An `OSError` keeps its ``errno``, message and filename,
    so a caller that reads them still can. A `_CacheWriteError` raised
    inside passes through.
    """

    try:
        yield
    except _CacheWriteError:
        raise
    except faults as error:
        if isinstance(error, OSError) and error.errno is not None:
            raise _CacheWriteError(
                error.errno, error.strerror, error.filename
            ) from error
        raise _CacheWriteError(str(error)) from error


@contextlib.contextmanager
def _concurrent_reads(items, channels_at_once):
    """Yield a function mapping a read over sources' reads, ``channels_at_once`` of them at a time.

    ``items`` are ``(key, source)`` pairs, the source a
    `quadrat.sources.SignalSource` that sets ``concurrent`` and the key
    whatever the caller needs back to place the result. The function
    takes ``read(key, source, threads)`` and answers
    an iterator of ``(key, result)`` in the order the reads finish. A
    read is started only as an earlier one finishes, so no more than
    ``channels_at_once`` reads are running and one more result is held.
    The reads run on one pool that lives as long as the context, up to
    ``channels_at_once`` at once and no more than the cores this process
    may use, each given its share of those cores as its ``threads``, up
    to `_THREADS_PER_READ`. With one read at a time no pool is
    started, and a read is still given up to `_THREADS_PER_READ`
    threads.

    .. rubric:: Implementation notes

    Threads, not processes, because what a bigWig's read spends its
    time on, i.e., figwig's decoding and `numpy`'s scans and copies, runs
    without the GIL, which is what a source that sets ``concurrent``
    says of its own, and a thread shares the windows and the sources a
    process would have to be sent. Reading channels one after another
    held a 36-channel build to about 1.5 cores of a 256-core machine:
    one channel of one contig is too few of figwig's batches to spread.

    Not `figwig.read_bigwig`, which reads several files on one pool
    already, because it reads them into one array: a chunk would grow
    with the channel count, a contig one file lacks would warn per
    file, a bigWig holding no data has no reader to give it, and every
    channel would need the shift of a window before base 0 that
    `quadrat.stores.bigwig_windows` makes. Each channel read on its own
    keeps one rule for all of that.

    Results are taken as they finish, rather than in the order of
    ``items``, because a result may be a channel's sites on a contig, of
    which only so many may be held, and a caller that needs an order
    can restore it from the keys. The next read is started before a result is
    handed over, so the pool keeps reading while the caller takes it,
    and a finished read is dropped before its result is, so nothing but
    the caller holds a result once it is handed over.
    """

    items = list(items)
    cores = n_cpus()
    workers = max(1, min(len(items), channels_at_once, cores))
    threads = max(1, min(_THREADS_PER_READ, cores // workers))

    if workers == 1:
        yield lambda read: ((key, read(key, reader, threads)) for key, reader in items)
        return

    with ThreadPoolExecutor(max_workers=workers) as pool:

        def finished(read):
            waiting = iter(items)
            running = {}

            def start():
                following = next(waiting, None)
                if following is not None:
                    key, reader = following
                    running[pool.submit(read, key, reader, threads)] = key

            for _ in range(workers):
                start()
            while running:
                done = list(wait(running, return_when=FIRST_COMPLETED)[0])
                while done:
                    future = done.pop()
                    key = running.pop(future)
                    start()
                    result = future.result()
                    del future
                    yield key, result
                    del result

        yield finished


def _ordered(parts, width, n_channels, ties):
    """Concatenate sites and put them in order: ``(index, order, columns)``.

    ``parts`` are ``(index, offset, value, chan)`` tuples, emptied here
    once they are concatenated so the caller's list lets go of them too.
    Answers the window indices already ordered, the permutation, and the
    other three columns unordered, for the caller to take through the
    permutation one at a time. ``ties`` is as `quadrat.sources.site_order` takes it.
    """

    if len(parts) == 1:
        index, offset, value, channel_of = parts[0]
    else:
        index, offset, value, channel_of = (
            numpy.concatenate([part[column] for part in parts]) for column in range(4)
        )
    parts.clear()
    order = site_order(index, offset, value, channel_of, width, n_channels, ties)
    return index[order], order, (offset, value, channel_of)


def _build_sizes(budget, n_concurrent):
    """Return ``(budget, channels_at_once, run_sites, block_sites)``, the sizes `group_track` states.

    ``budget`` is a checked budget or ``None``, which resolves as
    `group_track` states, and ``n_concurrent`` how many sources set
    ``concurrent``. A read holds `_CONCURRENT_READ_BYTES`, and a site
    `_ORDERING_BYTES_PER_SITE` while it is put in order. What the reads
    leave is halved for a run because the other half holds the
    channels' sites read and waiting to join it; a block takes the whole
    budget, since nothing is read beside it.
    """

    if budget is None:
        budget = _grouping_budget(resolve_memory_budget())
    channels_at_once = 0
    if n_concurrent:
        channels_at_once = max(
            1,
            min(
                n_concurrent,
                _READS_AT_ONCE,
                n_cpus(),
                budget // (2 * _CONCURRENT_READ_BYTES),
            ),
        )
    rest = max(budget - channels_at_once * _CONCURRENT_READ_BYTES, budget // 4)
    run_sites = max(1, rest // (2 * _ORDERING_BYTES_PER_SITE))
    block_sites = max(1, budget // _ORDERING_BYTES_PER_SITE)
    return budget, channels_at_once, run_sites, block_sites


def _placed(parts, rows, first):
    """A source's site parts as a grouping holds them: by window row, at the source's channels.

    ``parts`` are as `quadrat.sources.SignalSource.sites` answers them
    for the windows ``rows``, and ``first`` the channel the source's
    first channel is. Each part's window is turned from its place in
    the request into its row, in a new array, beside which the part it
    was read as is let go.
    """

    index_dtype, offset_dtype, value_dtype, chan_dtype = SITE_DTYPES
    placed = []
    while parts:
        index, offset, value, chan = parts.pop(0)
        chan = numpy.asarray(chan)
        placed.append(
            (
                rows.astype(index_dtype, copy=False)[numpy.asarray(index)],
                numpy.asarray(offset).astype(offset_dtype, copy=False),
                numpy.asarray(value).astype(value_dtype, copy=False),
                (chan + first if first else chan).astype(chan_dtype, copy=False),
            )
        )
    return placed


def _spill_serial(spill, serial, groups, starts, ends):
    """Spill the sources read one at a time, contig by contig, as `group_track` groups them.

    Each source's sites on a contig are read whole and join the
    contig's run, and each contig ends in a flush, so no run spans two.
    The sources are released at the end.
    """

    try:
        for chrom, rows in groups:
            chroms = numpy.repeat(chrom, len(rows))
            for first, source in serial:
                parts = source.sites(chroms, starts[rows], ends[rows])
                spill.add(
                    chrom, rows, _placed(parts, rows, first), ties=not source.distinct
                )
            spill.flush(chrom)
    finally:
        for _, source in serial:
            source.release()


def _spill_concurrent(spill, concurrent, groups, starts, ends, channels_at_once):
    """Spill the sources read several at once, group by group, and return how many groups there were.

    A group's reads are every contig of every source in it, started in
    contig order and taken as they finish, so the pool does not drain
    between contigs; each source's sites on a contig join that contig's
    run as soon as they are read, and a contig is flushed once its last
    source is in. `_concurrent_groups` releases each group's sources
    after it.
    """

    rows_of = dict(groups)
    channel_groups = 0
    with contextlib.closing(_concurrent_groups(concurrent)) as each_group:
        for group in each_group:
            waiting = {chrom: len(group) for chrom in rows_of}
            items = [
                ((chrom, member), source)
                for chrom in rows_of
                for member, (_, source) in enumerate(group)
            ]
            with _concurrent_reads(items, channels_at_once) as read:
                del items
                for (chrom, member), sites in read(
                    lambda key, source, threads: _placed(
                        source.sites(
                            numpy.repeat(key[0], len(rows_of[key[0]])),
                            starts[rows_of[key[0]]],
                            ends[rows_of[key[0]]],
                            threads=threads,
                        ),
                        rows_of[key[0]],
                        group[key[1]][0],
                    )
                ):
                    spill.add(
                        chrom, rows_of[chrom], sites, ties=not group[member][1].distinct
                    )
                    del sites
                    waiting[chrom] -= 1
                    if not waiting[chrom]:
                        spill.flush(chrom)
            # The read holds the group's sources; let go before the
            # next group's are read.
            del read
            channel_groups += 1
    return channel_groups


def _open_array(path, dtype, length):
    """Create a one-dimensional ``.npy`` of ``length``, every block of it allocated, and answer it mapped for writing.

    The header is the one `numpy.save` writes for the same array. An
    empty array is written whole, since there is nothing to map.

    .. rubric:: Implementation notes

    Allocated before it is written because a write through a mapping
    that cannot get a block (e.g., on a full disk, or a tmpfs at its
    size) is a ``SIGBUS``, which ends the process, where a write that cannot is an
    `OSError` a caller can answer. `os.posix_fallocate` allocates without
    writing where the platform has it; elsewhere the data is written as
    zeros, `_ZERO_FILL_BYTES` at a time from one buffer.
    """

    if not length:
        array = numpy.empty(0, dtype=dtype)
        numpy.save(path, array)
        return array
    array = numpy.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(length,))
    with open(path, "r+b") as handle:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(handle.fileno(), 0, array.offset + array.nbytes)
        else:
            handle.seek(array.offset)
            zeros = memoryview(bytes(min(_ZERO_FILL_BYTES, array.nbytes)))
            for at in range(0, array.nbytes, len(zeros)):
                handle.write(zeros[: array.nbytes - at])
    return array


def _key_paths(label, items):
    """A key's file argument, already a list of items, as a list of path strings.

    :param label: The name of the argument, for the message.
    :param items: The argument's items, as `quadrat._engine.item_list`
        answers them.
    :raises TypeError: if an item is anything but a path.
    """

    paths = []
    for item in items:
        path = fspath_or_none(item)
        if path is None:
            raise TypeError(_NO_KEY.format(label, type(item).__name__))
        paths.append(path)
    return paths


def _channel_keys(label, track):
    """What a key folds in for one entry of ``signals`` or ``controls``, a key per source.

    A path is keyed as `quadrat.sources.path_key` keys it, whatever is
    at it and without opening it; a `quadrat.sources.SignalSource` by
    its ``key``, and a stack by the key of each source it holds, as
    `quadrat.sources.leaves` answers them, so a stack keys as its
    sources do given one by one.

    :raises TypeError: for a source that has no key, or anything that
        is neither a path nor a source.
    """

    path = fspath_or_none(track)
    if path is not None:
        return [path_key(path)]
    if isinstance(track, SignalSource):
        return [source.key() for source in leaves([track])]
    raise TypeError(_NO_KEY.format(label, type(track).__name__))


def _threshold(value):
    """A count threshold as the plain floats the key hashes.

    The key is sensitive to the threshold and not to its spelling: a
    ``float32`` out of `window_group_sums`, a tensor element, an
    ``int`` and a per-group array all reduce to the same canonical
    record that the equal Python float would.
    """

    if value is None:
        return None
    return numpy.asarray(value, dtype=float).tolist()


def _refuse_inconsistent_arrays(offsets, pos, val, chan, n_channels):
    """Refuse grouped arrays a draw could not read correctly.

    The cross-member invariants `group_track` satisfies by
    construction and a caller assembling the tuple by hand may not.
    Checked where the arrays are already in memory, once per cache;
    `_refuse_wrong_sizes` covers an entry read from disk, where this
    scan would be a full read of every mapped array.

    The channel bound is the one that matters most. A negative
    ``chan`` indexes from the end of the channel axis, so a draw over
    it answers signal on the wrong row and raises nothing.

    :raises ValueError: if ``pos``, ``val`` and ``chan`` differ in
        length, if ``offsets`` does not run non-decreasing from zero to
        that length, or if a ``chan`` falls outside
        ``range(n_channels)``.
    """

    sites = len(pos)
    if len(val) != sites or len(chan) != sites:
        raise ValueError(
            "pos, val and chan must be one length, got {}, {} and {}.".format(
                sites, len(val), len(chan)
            )
        )

    offsets = numpy.asarray(offsets)
    if (
        offsets.ndim != 1
        or len(offsets) == 0
        or int(offsets[0]) != 0
        or int(offsets[-1]) != sites
        or bool((offsets[1:] < offsets[:-1]).any())
    ):
        raise ValueError(
            "offsets must run non-decreasing from 0 to the {} rows the "
            "other arrays hold.".format(sites)
        )

    if sites:
        chan = numpy.asarray(chan)
        low, high = int(chan.min()), int(chan.max())
        if low < 0 or high >= n_channels:
            raise ValueError(
                "chan must lie in range({}), got values from {} to {}.".format(
                    n_channels, low, high
                )
            )


def _refuse_wrong_sizes(directory, meta):
    """Refuse an entry's arrays whose sizes disagree with its recorded counts.

    Reads nothing: every array here has a fixed dtype and a length
    fixed by one of the two counts an entry records, so the file size
    is predictable exactly and `os.stat` settles it. `_adopted`'s notes
    say where this stands in verifying an entry.

    It is the only thing that catches an array longer than its counts
    allow: a `numpy.load` of an over-long file succeeds, mapped or
    not, so neither the eager map nor the in-memory read would notice.

    :param directory: The entry's ``signal`` or ``control`` directory.
    :param meta: The record's counts for it, as `array_meta` wrote
        them, or ``None`` for a record that carries no counts.
    :raises ValueError: if the counts are absent or are not counts, or
        if any array's size disagrees with them.
    :raises OSError: if an array is missing.
    """

    for name, width, length in _array_lengths(meta):
        expected = _NPY_HEADER_BYTES + width * length
        size = os.stat(os.path.join(directory, name + ".npy")).st_size
        if size != expected:
            raise ValueError(
                "an entry's {}.npy is {} bytes where its record implies {}.".format(
                    name, size, expected
                )
            )


def _adopted(root, kind, manifest, residency=None):
    """One of an entry's two caches, refusing a record it cannot trust.

    Raises rather than answering, and only `ValueError` or `OSError`,
    the two errors a read of an entry converts to a miss.

    :param root: The entry's directory.
    :param kind: ``"signal"`` or ``"control"``, which names both the
        subdirectory and the record's fields for it.
    :param manifest: The entry's record, as `read_manifest` returns it.
    :param residency: As `WindowSignalCache.build` takes it, and
        resolved the same way, so a hit is held where
        `WindowSignalCache.build` would hold it for the same arguments.
    :raises ValueError: if the record's channel count for ``kind`` is
        absent or is not a count, if the record carries no array
        counts, or if an array's size disagrees with them.
    :raises OSError: if the directory is missing an array.

    .. rubric:: Implementation notes

    Presence is what `require_complete` already establishes from the
    record's file list, and it says nothing about the array *bytes*.
    A size derived from the recorded counts is the cheap half of
    what is needed -- it catches every truncation without reading
    anything -- and opening the arrays rather than leaving them to the
    first draw is the other half, because numpy's refusal of a corrupt
    header is then a `ValueError` inside `read_window_cache`'s block
    and so one of its misses, instead of an exception raised from a
    loader worker halfway through an epoch.

    Both halves live in `WindowSignalCache.adopt`, which is where a
    caller reaching the entry without going through this function
    arrives, so the public path and this one verify the same way by
    construction rather than by being kept in step. The in-memory
    branch below calls the size half directly, being the one path that
    maps nothing.

    What neither half reaches is a corruption that preserved the file
    size. Nothing cheap does, and an entry is gigabytes, so the digest
    that would is not worth running before the work it guards.
    """

    count = manifest.get("{}_channels".format(kind))
    # `bool` is an `int` and `True` would survive the comparison below
    # as a channel count of one, so it is excluded by name.
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(
            "an entry's {}_channels must be a count, got {!r}.".format(kind, count)
        )

    directory = os.path.join(root, kind)
    meta = manifest.get("{}_meta".format(kind))

    if resolve_residency(residency) == "memory":
        # What `adopt` does on the other branch, less the mapping.
        # Only the size half is wanted here: a header numpy refuses
        # raises out of the `numpy.load` below by itself.
        _refuse_wrong_sizes(directory, meta)
        return WindowSignalCache(
            *_loaded_arrays(directory, unlink=False), n_channels=count, meta=meta
        )

    return WindowSignalCache.adopt(directory, count, meta=meta)


def _hash_file(digest, path):
    """Fold a file's bytes into ``digest``, or the fact of its absence."""

    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        digest.update(b"<absent>")


def _reap_scratch(root, owner_pid):
    """Remove a scratch directory, in the process that made it and nowhere else.

    The pid is what makes the ownership one process's. ``fork`` copies
    `atexit` registrations into the child along with everything else,
    so without the check a child that reached a normal exit would
    delete arrays its parent and its siblings are still mapping -- and
    ``ignore_errors`` would make that silent. A `multiprocessing`
    worker does not reach it, exiting through ``os._exit``, but that
    is a fact about one library's workers rather than a guarantee
    about forked children, so it is not what this rests on.

    :param root: The scratch directory.
    :param owner_pid: The pid of the process that made it, captured
        when it was made.
    """

    if os.getpid() != owner_pid:
        return
    shutil.rmtree(root, ignore_errors=True)
