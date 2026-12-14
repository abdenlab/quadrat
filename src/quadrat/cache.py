"""The sparse window cache, the grouping that fills it, and its entries on disk.

Provides `WindowSignalCache`, `group_track` that produces the arrays a
cache holds within a memory budget, `window_group_sums` for
per-window totals over the same rows, the
functions that key, write and read a persisted entry, `window_cache`
that reads an entry or builds it, `joint_windows` that lays peaks and
negatives out as one window set, `resolve_memory_budget` that resolves
the bytes a process may use, `resolve_residency` that resolves where a
cache whose size nothing weighs keeps its arrays, `default_cache_dir` and `make_scratch_dir`
that decide where entries and scratch directories go, `hash_reference`
and `file_stamp` that a key folds a reference and a file in with,
`owned_scratch_dir` that makes a scratch directory reaped at exit,
`SiteReader`, the reader interface every reader of a window's sites
answers through, and `require_windows`, `require_index`,
`require_perm`, `channel_groups`, `track_list`, `window_columns`, `coverage_sites`,
`count_sites`, `rows_window_totals` and `scatter_sites`, the argument checks, the
window decomposition, the counts, coverage and totals a window holds, and
the draw this package's readers of window sets share.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import atexit
import collections.abc
import contextlib
import dataclasses
import functools
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy

from quadrat._engine import (
    TRACK_TABLE,
    WINDOWS_TABLE,
    fspath_or_none,
    import_on_first_use,
    item_list,
    n_cpus,
    registered_frames,
    require_integer,
    transpile_intervals,
)
from quadrat.pileup.plan import memory_budget_and_source
from quadrat.rules import as_exclusions, as_jitter
from quadrat.stores import (
    BIGWIG_CHUNK_BYTES,
    ProcessLocalHandles,
    SequenceStore,
    bigwig_windows,
    chrom_track,
    coverage_levels,
    coverage_runs,
    open_track,
)
from quadrat.tables import (
    BIGWIG,
    COUNTS,
    COVERAGE_DELTAS,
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

#: The widths `group_track` holds a site at between grouping and
#: filling the result: window index, offset, value and channel, the
#: last three being the widths ``pos``, ``val`` and ``chan`` are
#: written at.
_SITE_DTYPES = (numpy.int64, numpy.int32, numpy.float32, numpy.int16)

#: The most bigWig channels a grouping or a total reads at once. Either
#: reads fewer where its budget or the cores this process may use hold
#: fewer, as `_build_sizes` fits them; what each holds while it
#: reads is in `group_track`'s docstring.
_BIGWIG_CHANNELS_AT_ONCE = 8

#: The most threads figwig decodes one channel's reads on. figwig holds
#: up to 256 decompressed data blocks per thread, so sizing this to the
#: cores left over would let its buffers grow with the machine; capped,
#: they are bounded by these two constants rather than by the core count.
_FIGWIG_THREADS_PER_CHANNEL = 8

#: How many bigWig channels a grouping or a total opens readers for at
#: a time; `_bigwig_groups` says why readers are made a group at a time.
_BIGWIG_CHANNELS_PER_GROUP = 32

#: What one bigWig channel holds while it reads, besides its sites: a
#: chunk, its mask at a quarter of its size, and figwig's buffers, as
#: `group_track` itemises them.
_BIGWIG_READ_BYTES = BIGWIG_CHUNK_BYTES * 5 // 4 + (64 << 20)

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

#: The most rows `rows_window_totals` gathers at once for a channel of
#: counts, over the windows it totals together: 32 MiB of ``float64``
#: weights and about twice that of ``int64`` indices.
_TOTALS_ROWS = 1 << 22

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
    readers pile up or keep their windows' sites.

    Handles a subclass opens are kept per process, as
    `quadrat.stores.ProcessLocalHandles` keeps them.
    """

    def windows(self, indices, jitters, length, reverse_complements, perm=None):
        """Return the dense signal of several draws, read in one ``read_sites``.

        The form `quadrat.dataset.LocusDataset` reads a fetch through:
        every draw's window is read in one call to ``read_sites``, so a
        reader that reads several windows for the cost of one, as
        `quadrat.dynamic.AlignmentWindows` does, is read once a fetch.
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

        The grouping is `group_track`'s, and as it states may need the
        ``pileup`` extra and is unsupported concurrently in one process.
        A mapped cache's arrays are grouped straight into its scratch
        directory, the files `write_cache_arrays` writes for the same
        arrays, and never held, and the directory lives as long as
        `from_arrays` states a scratch directory does; an in-memory
        cache holds what `group_track` answers.

        :param windows: As `group_track` takes it.
        :param tracks: One track per channel, in channel order, as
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
        tracks = _checked_tracks("WindowSignalCache.build", "tracks", tracks)
        require_windows("WindowSignalCache.build", windows)
        budget = _checked_budget(budget)
        return _built_cache(
            windows, _open_frames(tracks), bound_columns, residency, scratch_dir, budget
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

    #: How many bigWig channels were read at once, fitted to the budget
    #: and the cores; ``0`` where no channel is a bigWig.
    channels_at_once: int

    #: The sites a run was flushed at.
    run_sites: int

    #: The most sites a block was sized to hold.
    block_sites: int

    #: How many groups the bigWig channels were read in.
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
    a channel on the contig in the one run, ordered as `_site_order`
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
    _FILES = tuple(zip(("offset", "value", "chan"), _SITE_DTYPES[1:])) + (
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
        share a window, an offset and a channel, which only a channel of
        counts can make.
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

        A block is ordered by a stable sort on `_site_order`'s key with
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
                for name, dtype in zip(_ARRAY_NAMES[1:], _SITE_DTYPES[1:])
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
        put in `_site_order`'s order and a block is consecutive windows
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
    The stores a cached dynamic loader keeps, as
    `quadrat.dynamic.FilledWindows` keeps them, sit beside the window
    entries, one per key `quadrat.dynamic.AlignmentWindows.key` states,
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
        cached dynamic loader's stores, or ``"tracks"`` for managed
        track entries.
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

    Every input is a file, and one held in memory, whether a locus
    set, an exclusion list or a track, is refused rather than keyed.
    A single file, a Parquet table or a bigWig, is keyed by its path
    and its size and modification time, not its bytes, so one rewritten
    in place to the same size within the same modification time is not
    noticed; give a rewritten file a new name or a new modification
    time.

    The reference is folded in as `hash_reference` states, indexed
    first.

    :param signals: The signal tracks, in channel order, as
        `track_list` takes them, each a path. A single path is refused
        rather than read as one track.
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
    :raises TypeError: if ``sequences`` is not a path; if a locus set,
        an exclusion list or a track is given as anything but a path; if
        ``signals`` or ``controls`` is anything `track_list` refuses; or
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
        for path in _key_paths(label, listed):
            _hash_track(digest, path)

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


def file_stamp(path):
    """Return a file's size and modification time, as the text a key folds in.

    What a key holds for a file it does not hash by content, as
    `window_cache_key` holds a track's Parquet files.

    :param path: The file, as a `str`.
    :returns: ``"<size>:<mtime_ns>"``.
    :raises OSError: if the file cannot be stat'd, `FileNotFoundError`
        included.
    """

    info = os.stat(path)
    return "{}:{}".format(info.st_size, info.st_mtime_ns)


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

    A hit needs nothing of the ``pileup`` extra. A build needs it where
    `group_track` states it does, and is unsupported concurrently in
    one process, as `group_track` states.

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
    :param signals: One track per signal channel, in channel order, as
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
        to and how it split the work: the bigWig channels read at once
        and the groups they were read in, the runs spilled, the sites a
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
        (
            kind,
            _open_frames(_checked_tracks("window_cache", kind + "s", tracks)),
            columns,
        )
        for kind, tracks, columns in kinds
    ]

    reports = {}
    if key is not None:

        def into(kind, frames, columns):
            def fill(directory):
                meta, reports[kind] = _group_into(
                    directory, joint, frames, columns, budget
                )
                return meta

            return fill

        fills = [(kind, into(kind, frames, columns)) for kind, frames, columns in kinds]
        if _commit_entry(cache_dir, key, peak_windows, negative_windows, fills):
            entry = read_window_cache(cache_dir, key, residency="mapped")
            if entry is not None:
                if verbose:
                    _print_reports(reports)
                return entry[:2] + held(*entry[2:], owned=False) + (report,)

    caches = []
    for kind, frames, columns in kinds:
        cache, reports[kind] = _built_cache(
            joint, frames, columns, "mapped", scratch_dir, budget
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


def coverage_sites(read, scale, rows, starts, ends, channel):
    """Return a contig's coverage at every base of its windows where it is not zero.

    ``read`` is the contig's deltas as `quadrat.stores.chrom_track`
    answers them, or any part of them that holds every record reaching
    the windows, as `quadrat.dynamic` reads it, which sums to the same
    coverage there; ``scale`` the track's, ``rows`` the windows on the
    contig, indexing ``starts`` and ``ends``, and ``channel`` the
    channel they are. Answers ``(index, offset, value, chan)`` at
    `_SITE_DTYPES`, one entry per site: the window's row, the base's
    offset from the window's start, the coverage there, and
    ``channel``. Needs nothing the ``pileup`` extra installs.

    .. rubric:: Implementation notes

    The offsets are built by a running sum in ``int32`` rather than as
    ``int64`` ramps less each run's start: every site steps one past
    the last, and a run's first site steps from the previous run's last
    offset to its own, so the sum at every site is that site's offset,
    which a window's width bounds. One four-byte array a site replaces
    three eight-byte ones.
    """

    positions, deltas = read
    lo_bound = starts[rows]
    window, left, right, level = coverage_runs(
        positions, coverage_levels(deltas, scale), lo_bound, ends[rows]
    )
    # Only the covered runs become bases, which is what bounds the
    # transient by the result rather than by every base of every window.
    covered = level != 0
    window, left, right, level = (
        window[covered],
        left[covered],
        right[covered],
        level[covered],
    )
    width = right - left
    first = left - lo_bound[window]
    offset = numpy.ones(int(width.sum()), dtype=numpy.int32)
    if len(width):
        heads = numpy.cumsum(width) - width
        offset[heads] = first - numpy.concatenate(([0], first[:-1] + width[:-1] - 1))
        numpy.cumsum(offset, dtype=numpy.int32, out=offset)
    index_dtype, _, value_dtype, chan_dtype = _SITE_DTYPES
    return (
        numpy.repeat(rows[window].astype(index_dtype, copy=False), width),
        offset,
        numpy.repeat(level.astype(value_dtype), width),
        numpy.full(len(offset), channel, dtype=chan_dtype),
    )


def count_sites(read, rows, starts, ends, channel):
    """Return the counts a contig's rows put in each of its windows, as sites.

    ``read`` is the contig's rows as `quadrat.stores.chrom_track`
    answers them, or any part of them that holds every row inside the
    windows, as `quadrat.dynamic` reads it; ``rows`` the windows on the
    contig, indexing ``starts`` and ``ends``, and ``channel`` the
    channel they are. Answers ``(index, offset, value, chan)`` at
    `_SITE_DTYPES`, as `coverage_sites` does: every row inside a
    window, at its offset from the window's start, its value cast to
    ``float32`` as `group_track` holds a count. Needs nothing the
    ``pileup`` extra installs.

    .. rubric:: Implementation notes

    `group_track` places a track's counts in their windows with an
    interval join over a whole contig's rows, spilled to fit a memory
    budget: machinery sized for a build, which costs a query plan a
    call. A read places a fetch's windows' rows, already in memory and
    ascending, so two searches a window do it, the ones
    `rows_window_totals` makes, and the sites are the ones the join
    answers, as the parity tests against the cache pin.
    """

    positions, values = read
    lo, widths = _rows_inside(positions, starts[rows], ends[rows])
    take = _taken(lo, widths)
    index_dtype, offset_dtype, value_dtype, chan_dtype = _SITE_DTYPES
    return (
        numpy.repeat(rows.astype(index_dtype, copy=False), widths),
        (positions[take] - numpy.repeat(starts[rows], widths)).astype(offset_dtype),
        values[take].astype(value_dtype),
        numpy.full(len(take), channel, dtype=chan_dtype),
    )


def rows_window_totals(read, signal, scale, starts, ends, chunk_rows=_TOTALS_ROWS):
    """Return one channel's total over each of a contig's windows ``[starts, ends)``.

    ``read`` is the contig's rows as `quadrat.stores.chrom_track`
    answers them, or any part of them that holds every row inside the
    windows and, for coverage, every record reaching them, as
    `quadrat.dynamic` reads it: either answers the same totals, to the
    bit. For counts, the sums run over the same rows in the same order.
    For coverage, the level a window starts at is the same: the deltas
    are whole numbers summed exactly before they are scaled, as
    `quadrat.stores.coverage_levels` states, so those of records ending
    before the window cancel to nothing and the rest are the same. A
    channel of counts is totalled as the values of its rows inside each
    window, added in position order; one of coverage as each run's
    level times its width, the runs `quadrat.stores.coverage_runs` cuts.
    Both in ``float64``. Needs nothing the ``pileup`` extra installs.

    :param read: ``(positions, values)``, positions ascending.
    :param signal: The track's signal, `quadrat.tables.COUNTS` or
        `quadrat.tables.COVERAGE_DELTAS`.
    :param scale: The track's ``scale``, applied to coverage.
    :param starts: Each window's first base, as an ``int64`` array.
    :param ends: Each window's end, likewise.
    :param chunk_rows: The most rows of counts gathered at once, over
        the windows totalled together, where no one window holds more;
        the totals are the same whatever it is.
    :returns: A ``float64`` array as long as ``starts``.
    :raises ValueError: for any other signal.

    .. rubric:: Implementation notes

    A count total is a sum over the window's own rows rather than a
    difference of prefix sums over the contig, so a reader of part of a
    contig totals a window exactly as a reader of all of it does; a
    difference of prefix sums depends on every row before the window,
    and with fractional values its last bit does too. `numpy.bincount`
    adds each bin's weights one after another in input order. The
    windows are totalled a run of them at a time, holding at most
    ``chunk_rows`` rows between them where no one window holds more,
    so overlapping windows that hold a row many times over cost memory
    in proportion to the chunk and not to the contig; each window's sum
    is the same whatever chunk it falls in.
    """

    positions, values = read
    if signal == COVERAGE_DELTAS:
        window, left, right, level = coverage_runs(
            positions, coverage_levels(values, scale), starts, ends
        )
        return numpy.bincount(
            window, weights=level * (right - left), minlength=len(starts)
        )
    if signal != COUNTS:
        raise ValueError("A channel read as {!r} has no rows to total.".format(signal))
    values = numpy.asarray(values, dtype=numpy.float64)
    lo, widths = _rows_inside(positions, starts, ends)
    totals = numpy.zeros(len(starts), dtype=numpy.float64)
    ahead = numpy.cumsum(widths)
    first = 0
    while first < len(starts):
        # At least one window a chunk, however many rows it holds.
        last = max(
            first + 1,
            int(
                numpy.searchsorted(
                    ahead, ahead[first] - widths[first] + chunk_rows, side="right"
                )
            ),
        )
        part = widths[first:last]
        totals[first:last] = numpy.bincount(
            numpy.repeat(numpy.arange(last - first), part),
            weights=values[_taken(lo[first:last], part)],
            minlength=last - first,
        )
        first = last
    return totals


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


def track_list(caller, label, tracks):
    """Return a one-track-per-channel argument as a list, refusing a single track.

    The elements are not looked at: each is refused or read by
    `quadrat.stores.open_track` when it is opened.

    :param caller: The name of the function the tracks were given to,
        for the message.
    :param label: The name of the argument they were given as.
    :param tracks: A sequence of tracks, one per channel, in channel
        order: a `list`, a `tuple`, or any other iterable that yields
        its elements in an order of its own, a generator included. It
        is walked once.
    :returns: The tracks, as a `list`.
    :raises TypeError: if ``tracks`` is itself a path, i.e., a `str`,
        `bytes` or `os.PathLike`; itself a frame, polars or pandas; or
        a `set`, a `frozenset` or a mapping, none of which states the
        order its tracks are in.

    .. rubric:: Implementation notes

    This is where a track argument's answer to a single item is
    decided, and it is the opposite of a locus argument's, for the
    reason `quadrat._engine.item_list` gives. Tracks are taken as any
    ordered iterable, and how many there are is the channel axis of everything
    read from them, so one track is written ``[track]``, as
    `quadrat.stores.TrackStore` also requires. It has to be refused by
    type rather than left to fail, because every single track walks as
    something: a path a character at a time, each character then
    looked up as a track of its own, and a frame a column at a time.

    A pandas frame is told by `sys.modules`, since one cannot have been
    passed in without pandas already imported, and importing it here
    would charge every grouping for a library it does not use.

    A set is refused because it would be accepted otherwise and walk
    in an order that changes between processes with the hash seed, so
    the channel axis, the track an index names and the cache key would
    all change with it and nothing would raise. A mapping walks as its
    keys, which drops the tracks if they are its values.
    """

    polars = import_on_first_use("polars")
    if fspath_or_none(tracks) is not None or isinstance(
        tracks, (polars.DataFrame, polars.LazyFrame)
    ):
        raise TypeError(
            "{} reads one track per channel: `{}` must be a sequence of "
            "tracks, not a single one. Pass a one-element list for one "
            "channel.".format(caller, label)
        )
    pandas = sys.modules.get("pandas")
    if pandas is not None and isinstance(tracks, pandas.DataFrame):
        raise TypeError(
            "{} reads one track per channel: `{}` must be a sequence of "
            "tracks, and a pandas DataFrame is neither that nor a track. "
            "Pass a list of track paths or polars frames.".format(caller, label)
        )
    if isinstance(tracks, (set, frozenset, collections.abc.Mapping)):
        raise TypeError(
            "{} reads one track per channel, and the order of `{}` is the "
            "channel axis: a {} states no order for its tracks. Pass a "
            "list or a tuple in channel order.".format(
                caller, label, type(tracks).__name__
            )
        )
    return list(tracks)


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
        the ascending row indices on it, in ascending order of contig
        name, and is empty for an empty frame.

    .. rubric:: Implementation notes

    The contig column is taken through ``to_numpy`` rather than a
    comprehension over the Series, which is the same values built in
    Rust instead of one Python call per window -- about five times
    faster at every size measured.

    The grouping is one stable ``argsort`` with the runs sliced out of
    it, rather than a scan of the whole column per distinct contig.
    That trades O(windows x contigs) for O(windows log windows): a
    little slower at a two-dozen-contig locus set and nine times
    faster at three hundred, which is the direction a scaffold-bearing
    reference goes. The sort is stable, so the indices inside a run
    stay ascending without re-sorting them.
    """

    lo_column, hi_column = bound_columns
    chroms = windows["chrom"].to_numpy().astype(str)
    starts = numpy.asarray(windows[lo_column], dtype=numpy.int64)
    ends = numpy.asarray(windows[hi_column], dtype=numpy.int64)

    if len(chroms) == 0:
        return starts, ends, []

    order = numpy.argsort(chroms, kind="stable")
    ordered = chroms[order]
    edges = numpy.flatnonzero(
        numpy.concatenate(([True], ordered[1:] != ordered[:-1], [True]))
    )
    groups = [
        (ordered[edges[index]], order[edges[index] : edges[index + 1]])
        for index in range(len(edges) - 1)
    ]
    return starts, ends, groups


def group_track(
    windows,
    tracks,
    bound_columns=("sig_start", "sig_end"),
    *,
    scratch_dir=None,
    budget=None,
):
    """Group every track's rows by the window they fall inside.

    Keeps only what the windows cover, which is the point: the windows
    are known before any signal is read, so a locus set that touches a
    quarter of the genome reads a quarter of the rows. A position
    covered by two overlapping windows is stored once per window, and
    that duplication is the price of a read that needs no search.

    Each channel is grouped as its track's kind says: a table as its
    ``signal`` says, as `quadrat.read_manifest` states, or a bigWig. A
    channel of counts holds a row per recorded position inside a window.
    A channel of coverage deltas holds a row per base inside a window
    where the coverage is not zero, the row's value being that coverage
    as `quadrat.stores.coverage_levels` sums it, so it reads back as
    per-base coverage like any other row. Coverage is therefore dense
    inside a covered window: a channel of it costs up to one row per
    base of every window, at the 10 bytes a row the result holds, so the
    result is bounded by the windows times their width times the
    channels of coverage, where counts are bounded by the positions
    recorded. That is more than a dense ``float32`` array of the same
    coverage would hold. Size a window set with coverage channels by
    that bound rather than by the rows its tracks hold; a
    `SiteReader.window` draw scatters every row of its window, so
    it slows in the same proportion.

    A bigWig channel holds a row per base inside a window whose
    ``float32`` value is not all zero bits -- so a ``-0.0`` is a row,
    and scatters back to the bytes a dense read holds -- and what that
    costs is the bigWig's. One of 5' counts, as ``figwig bam2bw`` writes
    for an ATAC experiment, is as sparse as the counts track of the same
    reads. One of coverage or fold-change is dense inside its windows
    and is bounded as a channel of coverage deltas is. Each read scans
    the bigWig's whole index, so windows of many widths, or on many
    contigs, cost many reads; `quadrat.stores.bigwig_windows` states how
    many and what each costs.

    **What a grouping holds is fitted to ``budget`` rather than to the
    result**, apart from the result itself, which this returns in
    memory. The sites are spilled to a scratch directory as they are
    read and merged into the result from there, so the disk holds about
    10 bytes a site beside the result while it works, and that is
    removed before this returns. Three things are fitted to the budget,
    as `_build_sizes` sizes them. The bigWig channels read at once are
    as many as half of it holds, up to eight and no more than the cores
    this process may use, and at least one, each holding a chunk of
    dense ``float32`` as `quadrat.stores.bigwig_windows` bounds it,
    typically 64 MiB, a mask of a quarter of it, and figwig's buffers
    for its reads, about 64 MiB at the 32 KiB blocks ENCODE's bigWigs
    are written in, more where a read spans more blocks. A run of sites
    is flushed at half of what those reads leave, or of a quarter of
    the budget where they leave less, and a block is sized to the whole
    budget, both at the cost a site has while it is put in order.

    What is not fitted to it is these. A channel's sites on a contig
    are read whole, at 26 bytes a site while a chunk of them is found
    and 18 once found (about 400 MiB for a dense bigWig's channel over
    16,000 windows of 1,000 bases on one contig), so they are the
    smallest unit a run takes, and as many of them as bigWig channels
    are read at once, and one more, are held at a time. A channel of
    coverage deltas reads its contig's delta rows whole, however few
    sites its windows hold: 16 bytes a row held by polars as
    `quadrat.stores.chrom_track` reads them, and 16 a row of numpy
    while `quadrat.stores.coverage_levels` sums them, so 100 one-base
    windows over a contig of 400,000 deltas peak at 6.4 MB of numpy
    against at most 3,600 bytes for their sites. The first join of the
    channels of counts on a contig is sized as though each row made one
    site, so where windows overlap it can hand a run as many times its
    size as a row has windows over it, and the join engine holds
    buffers of its own beside it. A block takes at least one window, so
    one window's sites over every channel are the smallest unit the
    merge takes. A group's readers keep their data indexes, 32 bytes a
    data block each, from each reader's first read until the group is
    done: about 6.4 MB a reader for a bigWig of 200,000 blocks, for each
    of a group's 32. And where the scratch directory is a tmpfs, the
    spill, and a result written beside it, are memory. Below about 192
    MiB, a budget with a bigWig channel is exceeded by one read's
    buffers, the smallest run and the sites waiting to join it.

    Needs the ``pileup`` extra, which installs the engine a channel of
    counts is joined on, wherever a channel is of counts; channels of
    coverage deltas and bigWigs are grouped without it. This is the one
    statement of when a read of tracks needs the extra, which the
    callers point to. Concurrent calls in one process are unsupported;
    `quadrat._engine` says why.

    :param windows: A `polars.DataFrame` carrying ``chrom`` and the
        two columns ``bound_columns`` names, one row per window. Row
        order is the window index every reader of the result addresses
        by. Refused by type: a frame of another library groups
        correctly here and then cannot be persisted, so every read of
        its entry would be a miss.
    :param tracks: One track per channel, in channel order, as
        `track_list` takes them, each of any shape
        `quadrat.stores.open_track` accepts.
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

        ``n_channels`` is returned because the arrays cannot recover
        it: a trailing channel with no rows in any window leaves no
        trace in ``chan``.
    :raises TypeError: if ``windows`` is not a `polars.DataFrame`, if
        ``tracks`` is a single track or an unordered collection of
        them, if a track is of no shape a track can take, or if
        ``budget`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises ValueError: if there are more channels than ``int16`` can
        index, for a track `quadrat.stores.open_track` refuses or a
        bigWig figwig cannot read, if ``budget`` is less than one, or,
        where ``budget`` is ``None``, where
        `quadrat.pileup.plan.memory_budget` raises.
    :raises FileNotFoundError: if a track path does not exist, or
        ``scratch_dir`` names a directory that does not, as
        `make_scratch_dir` states.
    :raises OSError: for a track `quadrat.stores.open_track` cannot read,
        or if the scratch directory cannot be made or written.
    :raises ImportError: if a channel is of counts and the ``pileup``
        extra is not installed.

    .. rubric:: Implementation notes

    Grouped by window rather than by ``(channel, window)``. Grouping
    the other way would make a read one Python iteration per channel,
    each over a handful of elements and so almost all interpreter
    overhead; this way every channel scatters in a single vectorised
    write, which is 4.3x faster at ten channels and the difference
    between the read being linear in channel count or not.

    One GIQL ``INTERSECTS`` join per contig, covering every channel of
    counts where the sites their rows on the contig make fit a run, as
    below, and as few as fit where they do not: each channel's rows on
    the contig are stacked into one
    frame, and the channel is carried through the join as a projected
    column (`_signal_sql` says why that costs the join nothing). The join
    returns ``(window index, offset within the window, value,
    channel)``, which is the grouped form already, so the engine does
    the work this would otherwise do with two ``searchsorted`` calls
    per window. For 68 channels over 24 contigs that is 24 joins rather
    than 1,632, and the count is what matters: a query's cost is
    dominated by planning rather than by binding, so the rows per query
    do not.

    The join is the one implementation of the grouping of counts. Two
    implementations of one function agreeing is a thing to test rather
    than a thing to have. `window_group_sums` reads the same rows
    another way, for the reason its own notes give.

    A channel of coverage deltas does not go through the join, because
    its rows are not the sites: the sites are bases, and a base between
    two deltas has no row to intersect. Its contig is read whole and
    summed once, each window is cut into runs of constant coverage by
    `quadrat.stores.coverage_runs`, and only the runs whose coverage is
    not zero are expanded to bases, straight into the narrow site
    columns, so the transient is the result's own sites rather than
    every base of every window.

    A bigWig channel goes through neither, because its values sit
    behind an index that answers windows rather than rows. figwig reads
    each window's per-base values, in dense ``float32`` chunks of a
    bounded size (`quadrat.stores.bigwig_windows`), and every base that
    is a row, as stated above, becomes a site (`_bigwig_sites`). The
    bigWig channels are taken `_BIGWIG_CHANNELS_PER_GROUP` to a group,
    every contig of one group read before the next group, several reads
    at once on one pool (`_spill_bigwigs`). Every track is opened, and
    so verified, before anything is read, but a bigWig is then held as
    its path, its reader made for its group and let go after it
    (`_bigwig_groups`), so the readers held follow the group and not the
    channel count.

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
    other three, i.e., where a channel of counts records a position
    twice on the contig, and those sites take the four-key sort, as do
    sites whose packed key would not fit in 64 bits (`_site_order`).
    A block's sort keeps the order a run gave such sites
    (`_Spill.merge`), so the arrays are those one sort over the
    contig's every site would make, however many runs and blocks the
    budget splits them into.

    A site is held at 18 bytes while it waits to be ordered: an
    ``int64`` window index, an ``int32`` offset, a ``float32`` value and
    an ``int16`` channel, the widths every site is narrowed to as it
    leaves the join or the expansion. Ordering adds the sort's key and
    permutation, the ordered index, and one column at a time of the
    ordered copy, and the most that measures at is
    `_ORDERING_BYTES_PER_SITE`. The spill keeps 10 bytes a site, the
    window index being recovered as `_Spill` states, and the result
    keeps the same 10, which a block writes through the mapping rather
    than holding.
    """

    tracks = _checked_tracks("group_track", "tracks", tracks)
    require_windows("group_track", windows)
    budget = _checked_budget(budget)
    cache, _ = _built_cache(
        windows, _open_frames(tracks), bound_columns, "memory", scratch_dir, budget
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

    A channel's total over a window is what its rows in that window's
    slice of a `group_track` read add up to, whichever its track's
    ``signal``. Needs nothing the ``pileup`` extra installs.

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
    reads finish in, so they do not depend on the machine: its bigWig
    channels in channel order, then its other channels in channel
    order. bigWig channels are read as many at once as a build by
    `window_cache` reads over the same tracks for the same resolved
    budget, each read
    holding the buffers `group_track` lists for one; their readers
    are made `_BIGWIG_CHANNELS_PER_GROUP` channels at a time, and a
    group's totals over every window are held until its every read is
    in.

    :param windows: A `polars.DataFrame` carrying ``chrom`` and the
        two columns ``bound_columns`` names, one row per window.
    :param tracks: One track per channel, in channel order, as
        `group_track` takes them.
    :param channel_group_sizes: How many consecutive channels each
        group pools, in group order. Must sum to the channel count.
    :param bound_columns: The window's start and end column names, as
        `group_track` takes them.
    :param memory_budget: The bytes this process may use, as
        `resolve_memory_budget` resolves it for one rank; it decides
        only how many bigWig channels are read at once, never the
        totals, so a smaller budget reads fewer at once and takes
        longer.
    :returns: A `torch.Tensor` of shape ``(len(windows),
        len(channel_group_sizes))`` and dtype ``float32``.
    :raises ValueError: if ``channel_group_sizes`` does not sum to
        the channel count, if ``memory_budget`` is less than one, where
        it is ``None`` and `quadrat.pileup.plan.memory_budget` raises,
        or for a track `quadrat.stores.open_track` refuses or a bigWig
        figwig cannot read.
    :raises TypeError: if ``tracks`` is a single track or an unordered
        collection of them, if a track is of no shape a track can
        take, or if ``memory_budget`` is not an integer as
        `quadrat._engine.require_integer` takes one.
    :raises FileNotFoundError: if a track path does not exist.
    :raises OSError: for a track `quadrat.stores.open_track` cannot read.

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

    A second reader of the same rows as `group_track`, kept because
    the two are reachable from different installs rather than because
    the arithmetic differs. This one touches ``polars`` and ``torch``,
    both base dependencies; `group_track` joins a channel of counts
    through ``giql`` and ``polars_bio``, which are exactly what the
    ``pileup`` extra installs. So a caller who only has the base
    install can total any window set, and can group one only where no
    channel is of counts, which is the distinct reason this exists and
    the exemption from the rule its sibling's notes state.

    The per-contig sort is not incidental. The searches below need
    positions ascending, and a track read whole rather than per contig
    arrives in whatever order its files are globbed in; `chrom_track`
    sorts what arrives out of order.

    Each contig's rows are read once per channel and every window is
    answered from them, by `rows_window_totals`: counts as the values of
    the window's own rows, found by a search at both of its bounds, and
    coverage from the levels `coverage_levels` sums, each window cut
    into runs of constant coverage by `quadrat.stores.coverage_runs` and
    totalled as each run's level times its width. Nothing per base is
    built, so a coverage channel costs about what a channel of counts
    with the same rows does. What a reader of only the windows' regions
    must hold to total them to the same bit, `rows_window_totals`
    states.

    A bigWig channel is the exception: it has no rows to sum, so it is
    totalled by reading every base of every window through
    `quadrat.stores.bigwig_windows` and summing each window's row. That
    costs a read of the windows, as grouping them does, rather than the
    searches a track takes, and values inside one window cancel as
    ``float64`` sums do. The windows are decoded again for each total
    asked of them and to group them, where a track's totals are searched;
    measured, a total is a small part of a grouping -- 0.07 s against
    3.86 s for 8 channels over 8,000 windows -- so the reads are not
    shared. What each read costs is as `quadrat.stores.bigwig_windows`
    states.
    """

    polars = import_on_first_use("polars")
    torch = import_on_first_use("torch")
    tracks = track_list("window_group_sums", "tracks", tracks)
    n_windows = len(windows)
    totals = numpy.zeros((n_windows, len(channel_group_sizes)), dtype=numpy.float64)

    # Checked above the empty-window return: an inconsistent grouping
    # is the caller's mistake whether or not there is a window to apply
    # it to, and refusing it only sometimes is worse than either answer.
    group_of = channel_groups(channel_group_sizes, len(tracks), "tracks")

    # Ahead of the empty answer, so a budget is refused whether or not
    # there is a window to total.
    budget = _grouping_budget(resolve_memory_budget(memory_budget))
    if n_windows == 0:
        return torch.from_numpy(totals.astype(numpy.float32))

    starts, ends, groups = window_columns(windows, bound_columns)

    # Resolved once per track, before any contig, so a directory is
    # verified complete, and verified once rather than once per contig.
    frames = _open_frames(tracks)
    channels_at_once = _build_sizes(
        budget, sum(1 for _, signal, _ in frames if signal == BIGWIG)
    )[1]

    # The bigWig channels first, group by group, and then the tables, in
    # the order the docstring states; within a group, every read is in
    # before any is added.
    with contextlib.closing(_bigwig_groups(frames)) as each_group:
        for group in each_group:
            channels = [channel for channel, _ in group]
            items = [
                ((at, channel), reader)
                for at in range(len(groups))
                for channel, reader in group
            ]
            del group
            with _bigwig_channel_reads(items, channels_at_once) as read:
                del items
                held = dict(
                    read(
                        lambda key, reader, threads: _bigwig_totals(
                            reader, *groups[key[0]], starts, ends, threads
                        )
                    )
                )
            # The read holds the group's readers; let go before the next
            # group's are made.
            del read
            for at in range(len(groups)):
                for channel in channels:
                    for chunk, total in held.pop((at, channel)):
                        totals[chunk, group_of[channel]] += total

    for chrom, rows in groups:
        lo, hi = starts[rows], ends[rows]
        for channel, (frame, signal, scale) in enumerate(frames):
            if signal == BIGWIG:
                continue
            read = chrom_track(frame.filter(polars.col("chrom") == str(chrom)))
            if read is None:
                continue
            totals[rows, group_of[channel]] += rows_window_totals(
                read, signal, scale, lo, hi
            )

    return torch.from_numpy(totals.astype(numpy.float32))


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


def _rows_inside(positions, starts, ends):
    """Where each window's rows begin in ascending ``positions``, and how many it holds.

    Answers ``(lo, widths)``, one each per window ``[starts, ends)``.
    """

    lo = numpy.searchsorted(positions, starts, side="left")
    hi = numpy.searchsorted(positions, ends, side="left")
    return lo, numpy.maximum(hi - lo, 0)


def _taken(lo, widths):
    """The indices of every row `_rows_inside` places, window by window, each window's ascending."""

    return numpy.arange(int(widths.sum()), dtype=numpy.int64) + numpy.repeat(
        lo - (numpy.cumsum(widths) - widths), widths
    )


def _built_cache(windows, frames, bound_columns, residency, scratch_dir, budget):
    """Group opened ``frames`` into a cache held where the resolved ``residency`` says, with its report.

    ``residency`` is a member of `RESIDENCIES`, already resolved. Either
    groups straight into a scratch directory `owned_scratch_dir` makes,
    so the arrays are never held while they are grouped; ``"memory"``
    then loads them as `_loaded` loads a scratch cache, removing the
    directory. Answers ``(cache, report)``, the report a
    `_GroupingReport`.
    """

    with _unwrapped_writes(), owned_scratch_dir(scratch_dir) as root:
        meta, report = _group_into(root, windows, frames, bound_columns, budget)
    cache = WindowSignalCache(mapped_dir=root, n_channels=meta["n_channels"], meta=meta)
    if residency == "memory":
        cache = _loaded(cache, owned=True)
    return cache, report


def _checked_tracks(caller, label, tracks):
    """Refuse a grouping's tracks as `group_track` refuses them, and answer them as a list.

    ``caller`` and ``label`` name the function and the argument for the
    message. Opens nothing; `_open_frames` does.
    """

    tracks = track_list(caller, label, tracks)
    # Checked before any scan, because the limit belongs to the layout
    # and no input is worth reading once it is exceeded.
    if len(tracks) > numpy.iinfo(numpy.int16).max:
        raise ValueError(
            "more channels than the grouped layout's channel index can "
            "hold: {} against a limit of {}.".format(
                len(tracks), numpy.iinfo(numpy.int16).max
            )
        )
    return tracks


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


def _open_frames(tracks):
    """Open every track as `quadrat.stores.open_track` opens it, holding a bigWig as its path.

    Every track is opened, and so verified, before anything is read. A
    bigWig's reader is dropped as soon as it has been verified, and its
    path kept in its place, or ``None`` for one holding no data, so no
    reader is held before its group is read; `_bigwig_groups` opens it
    again then.
    """

    frames = []
    for track in tracks:
        reader, signal, scale = open_track(track)
        if signal == BIGWIG and reader is not None:
            reader = reader.path
        frames.append((reader, signal, scale))
    return frames


def _group_into(directory, windows, frames, bound_columns, budget):
    """Group opened ``frames`` over ``windows`` straight into four array files, and answer ``(meta, report)``.

    The grouping `group_track` states, written as ``offsets.npy``,
    ``pos.npy``, ``val.npy`` and ``chan.npy`` into ``directory``, an
    existing directory -- the files `write_cache_arrays` writes for the
    same arrays, byte for byte -- rather than held. ``frames`` are as
    `_open_frames` answers them and ``budget`` as `_checked_budget`
    does. What it holds while it works is fitted to ``budget``, as
    `group_track` states, and what it spills on the way is a scratch
    directory inside ``directory``, removed before this returns, whether
    it returns or raises; the array files are left in place where it
    raises. Answers the arrays' counts, as `array_meta` returns them,
    and a `_GroupingReport` of how the work was split.
    """

    starts, ends, groups = window_columns(windows, bound_columns)
    budget, channels_at_once, run_sites, block_sites = _build_sizes(
        budget, sum(1 for _, signal, _ in frames if signal == BIGWIG)
    )
    # The widest window bounds every offset, which is what lets one
    # integer key order sites; see `_site_order`.
    width = max(1, int((ends - starts).max())) if len(windows) else 1

    with _Spill(directory, len(windows), width, len(frames), run_sites) as spill:
        _spill_tracks(spill, frames, groups, starts, ends)
        channel_groups = _spill_bigwigs(
            spill, frames, groups, starts, ends, channels_at_once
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
    return _array_counts(len(frames), len(windows), int(spill.counts.sum())), report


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
            bigwigs = "bigWig channels read {} at a time in {}, ".format(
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


def _bigwig_groups(frames):
    """Yield the bigWig channels of ``frames``, a group at a time, each with a reader opened for it.

    ``frames`` are every channel's ``(reader, signal, scale)``, as
    `_open_frames` answers them, a bigWig's reader being its path. The
    bigWig channels are taken `_BIGWIG_CHANNELS_PER_GROUP` at a time, in
    channel order, and each group is yielded as ``(channel, reader)``
    pairs, the reader a `figwig.BigWigReader` made for the group, or
    ``None`` for a bigWig holding no data. A reader keeps its file's
    chromosome tree from its making and its data index from its first
    read on, so a group's readers are let go
    as soon as the next group is asked for, and no more than one
    group's are ever held. A reader is made straight from figwig rather
    than through `quadrat.stores.open_track`, whose check walks the
    file's whole index: `_open_frames` made that check before anything
    was read, and walking it again for every group is the cost holding
    a reader per group exists to avoid.
    """

    figwig = None
    bigwigs = [
        (channel, frame[0]) for channel, frame in enumerate(frames) if frame[1] == BIGWIG
    ]
    for at in range(0, len(bigwigs), _BIGWIG_CHANNELS_PER_GROUP):
        if figwig is None:
            figwig = import_on_first_use("figwig")
        group = [
            (channel, None if path is None else figwig.BigWigReader(path))
            for channel, path in bigwigs[at : at + _BIGWIG_CHANNELS_PER_GROUP]
        ]
        yield group
        del group


@contextlib.contextmanager
def _bigwig_channel_reads(items, channels_at_once):
    """Yield a function mapping a read over bigWig reads, ``channels_at_once`` of them at a time.

    ``items`` are ``(key, reader)`` pairs, the reader as `_bigwig_groups`
    answers it and the key whatever the caller needs back to place the
    result. The function takes ``read(key, reader, threads)`` and answers
    an iterator of ``(key, result)`` in the order the reads finish. A
    read is started only as an earlier one finishes, so no more than
    ``channels_at_once`` reads are running and one more result is held.
    The reads run on one pool that lives as long as the context, up to
    ``channels_at_once`` at once and no more than the cores this process
    may use, each decoding on its share of those cores, up to
    `_FIGWIG_THREADS_PER_CHANNEL`. With one read at a time no pool is
    started, and a read still decodes on up to
    `_FIGWIG_THREADS_PER_CHANNEL` threads.

    .. rubric:: Implementation notes

    Threads, not processes, because what a channel's read spends its
    time on, i.e., figwig's decoding and `numpy`'s scans and copies, runs
    without the GIL, and a thread shares the windows and the readers a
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
    threads = max(1, min(_FIGWIG_THREADS_PER_CHANNEL, cores // workers))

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


def _site_order(index, offset, value, channel_of, width, n_channels, ties):
    """Return the permutation that puts sites in the order `group_track` keeps.

    By window index, then offset, then channel, then value; see
    `group_track`'s notes for why one key does most of it. ``width``
    bounds every offset and ``n_channels`` every channel, and ``ties``
    says whether two sites may share a window, an offset and a channel
    -- which only a channel of counts recording a position twice makes,
    and which leaves the value to order them -- so the sorted key is
    checked for a tie only then. Needs nothing the ``pileup`` extra
    installs.
    """

    if (int(index.max()) + 1) * width * n_channels >= 2**63:
        return numpy.lexsort((value, channel_of, offset, index))
    key = index.astype(numpy.int64)
    key *= width
    key += offset
    key *= n_channels
    key += channel_of
    order = numpy.argsort(key, kind="stable")
    if ties:
        key = key[order]
        if bool((key[1:] == key[:-1]).any()):
            del key, order
            return numpy.lexsort((value, channel_of, offset, index))
    return order


def _ordered(parts, width, n_channels, ties):
    """Concatenate sites and put them in order: ``(index, order, columns)``.

    ``parts`` are ``(index, offset, value, chan)`` tuples, emptied here
    once they are concatenated so the caller's list lets go of them too.
    Answers the window indices already ordered, the permutation, and the
    other three columns unordered, for the caller to take through the
    permutation one at a time. ``ties`` is as `_site_order` takes it.
    """

    if len(parts) == 1:
        index, offset, value, channel_of = parts[0]
    else:
        index, offset, value, channel_of = (
            numpy.concatenate([part[column] for part in parts]) for column in range(4)
        )
    parts.clear()
    order = _site_order(index, offset, value, channel_of, width, n_channels, ties)
    return index[order], order, (offset, value, channel_of)


def _build_sizes(budget, n_bigwigs):
    """Return ``(budget, channels_at_once, run_sites, block_sites)``, the sizes `group_track` states.

    ``budget`` is a checked budget or ``None``, which resolves as
    `group_track` states. A read holds `_BIGWIG_READ_BYTES`, and a site
    `_ORDERING_BYTES_PER_SITE` while it is put in order. What the reads
    leave is halved for a run because the other half holds the
    channels' sites read and waiting to join it; a block takes the whole
    budget, since nothing is read beside it.
    """

    if budget is None:
        budget = _grouping_budget(resolve_memory_budget())
    channels_at_once = 0
    if n_bigwigs:
        channels_at_once = max(
            1,
            min(
                n_bigwigs,
                _BIGWIG_CHANNELS_AT_ONCE,
                n_cpus(),
                budget // (2 * _BIGWIG_READ_BYTES),
            ),
        )
    rest = max(budget - channels_at_once * _BIGWIG_READ_BYTES, budget // 4)
    run_sites = max(1, rest // (2 * _ORDERING_BYTES_PER_SITE))
    block_sites = max(1, budget // _ORDERING_BYTES_PER_SITE)
    return budget, channels_at_once, run_sites, block_sites


def _spill_tracks(spill, frames, groups, starts, ends):
    """Spill every channel that is a table, contig by contig, as `group_track` groups it.

    Every channel of counts on a contig goes through one join where the
    sites their rows make fit a run, and through as few as fit where
    they do not; a channel of coverage deltas is expanded on its own.
    Each contig ends in a flush, so no run spans two.

    .. rubric:: Implementation notes

    A join answers a site per row per window covering it, so rows are
    weighed by the most sites a row has made in a join on the contig so
    far, one until there has been one; overlapping windows otherwise
    hand a run several times the sites it was sized to.
    """

    polars = import_on_first_use("polars")
    # Transpiled only for a channel of counts; see `group_track`.
    sql = _signal_sql() if any(signal == COUNTS for _, signal, _ in frames) else None

    def joined(chrom, rows, rowsets):
        rowset = rowsets[0] if len(rowsets) == 1 else polars.concat(rowsets)
        placed = polars.DataFrame(
            {
                "idx": rows.astype(numpy.int64),
                "chrom": numpy.repeat(str(chrom), len(rows)),
                "wstart": starts[rows],
                "wend": ends[rows],
            },
            schema={
                "idx": polars.Int64,
                "chrom": polars.Utf8,
                "wstart": polars.Int64,
                "wend": polars.Int64,
            },
        )
        with registered_frames({WINDOWS_TABLE: placed, TRACK_TABLE: rowset}) as pb:
            hits = pb.sql(sql).collect()
        # Narrowed as they leave the join, so every copy is made at the
        # widths the result keeps.
        return [
            tuple(
                hits[column].to_numpy().astype(dtype, copy=False)
                for column, dtype in zip(
                    ("idx", "offset", "value", "chan"), _SITE_DTYPES
                )
            )
        ]

    for chrom, rows in groups:
        rowsets, held, spread = [], 0, 1.0
        for channel, (frame, signal, scale) in enumerate(frames):
            if signal == BIGWIG:
                continue
            on_contig = frame.filter(polars.col("chrom") == str(chrom))
            if signal == COVERAGE_DELTAS:
                read = chrom_track(on_contig)
                if read is not None:
                    spill.add(
                        chrom,
                        rows,
                        [coverage_sites(read, scale, rows, starts, ends, channel)],
                    )
                continue
            rowset = on_contig.select(
                polars.col("chrom").cast(polars.Utf8),
                polars.col("pos").cast(polars.Int64).alias("cstart"),
                (polars.col("pos").cast(polars.Int64) + 1).alias("cend"),
                polars.col("value").cast(polars.Float64),
                polars.lit(channel, dtype=polars.Int16).alias("chan"),
            ).collect()
            # Skipped rather than concatenated; an empty part adds a copy
            # and a pass and nothing else.
            if rowset.height:
                rowsets.append(rowset)
                held += rowset.height
            if held * spread >= spill.run_sites:
                hits = joined(chrom, rows, rowsets)
                spread = max(spread, len(hits[0][0]) / held)
                # `add` empties ``hits``, so the join's sites are let go
                # before they are put in order.
                spill.add(chrom, rows, hits, ties=True)
                rowsets, held = [], 0
        if rowsets:
            spill.add(chrom, rows, joined(chrom, rows, rowsets), ties=True)
        spill.flush(chrom)


def _spill_bigwigs(spill, frames, groups, starts, ends, channels_at_once):
    """Spill the bigWig channels group by group, and return how many groups there were.

    A group's reads are every contig of every channel in it, started in
    contig order and taken as they finish, so the pool does not drain
    between contigs; each channel's sites on a contig join that contig's
    run as soon as they are read, and a contig is flushed once its last
    channel is in. `_bigwig_groups` lets each group's readers go after
    it.
    """

    rows_of = {str(chrom): rows for chrom, rows in groups}
    channel_groups = 0
    with contextlib.closing(_bigwig_groups(frames)) as each_group:
        for group in each_group:
            waiting = {chrom: len(group) for chrom in rows_of}
            items = [
                ((chrom, channel), reader)
                for chrom in rows_of
                for channel, reader in group
            ]
            del group
            with _bigwig_channel_reads(items, channels_at_once) as read:
                del items
                for (chrom, _), sites in read(
                    lambda key, reader, threads: _bigwig_sites(
                        reader, key[0], rows_of[key[0]], starts, ends, key[1], threads
                    )
                ):
                    spill.add(chrom, rows_of[chrom], sites)
                    del sites
                    waiting[chrom] -= 1
                    if not waiting[chrom]:
                        spill.flush(chrom)
            # The read holds the group's readers; let go before the next
            # group's are made.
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


def _bigwig_sites(reader, chrom, rows, starts, ends, channel, threads):
    """Return a contig's bigWig values at every base of its windows that is a site.

    The bigWig counterpart of `coverage_sites`: a list of ``(index,
    offset, value, chan)`` at `_SITE_DTYPES`, one tuple per chunk
    `quadrat.stores.bigwig_windows` reads, each holding one entry per
    site, and empty where no window on the contig holds one. A site is
    a base `group_track` states is a row. Needs nothing the ``pileup``
    extra installs.

    .. rubric:: Implementation notes

    A chunk's sites are found as flat positions, one ``int64`` a site,
    and turned into the window in place -- ``mode="clip"`` lets
    `numpy.ndarray.take` write into the array it reads, which the
    default mode buffers, and every position is in range by
    construction -- so beside the chunk
    the transient is that array, the offset taken from it, and the
    narrowed columns, about 26 bytes a site. The chunk is released as
    soon as its sites are taken, so the next is not read beside it.
    """

    index_dtype, offset_dtype, value_dtype, chan_dtype = _SITE_DTYPES
    parts = []
    for chunk, values in bigwig_windows(reader, chrom, rows, starts, ends, threads):
        width = values.shape[1]
        flat = numpy.flatnonzero(values.view(numpy.uint32))
        value = values.reshape(-1)[flat].astype(value_dtype, copy=False)
        del values
        if not len(flat):
            continue
        offset = (flat % width).astype(offset_dtype)
        flat //= width
        index = chunk.astype(index_dtype, copy=False).take(flat, out=flat, mode="clip")
        parts.append(
            (index, offset, value, numpy.full(len(flat), channel, dtype=chan_dtype))
        )
    return parts


def _bigwig_totals(reader, chrom, rows, starts, ends, threads):
    """Return a contig's bigWig totals over its windows, as ``(rows, totals)`` a chunk.

    Each window's per-base values summed in ``float64``, one entry per
    chunk `quadrat.stores.bigwig_windows` reads. The chunk is released
    as soon as it is summed, so the next is not read beside it. Needs
    nothing the ``pileup`` extra installs.
    """

    totals = []
    for chunk, values in bigwig_windows(reader, chrom, rows, starts, ends, threads):
        totals.append((chunk, values.sum(axis=1, dtype=numpy.float64)))
        del values
    return totals


def _key_paths(label, items):
    """A key's file argument, already a list of items, as a list of path strings.

    :param label: The name of the argument, for the message.
    :param items: The argument's items, as `quadrat._engine.item_list`
        or `track_list` answers them.
    :raises TypeError: if an item is anything but a path.
    """

    paths = []
    for item in items:
        path = fspath_or_none(item)
        if path is None:
            raise TypeError(
                "a persisted window cache is keyed by files, so every item "
                "of `{}` must be a str, bytes or os.PathLike; got {}. An "
                "input held in memory has no key: pass cache_dir=False to "
                "build without an entry.".format(label, type(item).__name__)
            )
        paths.append(path)
    return paths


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


def _hash_track(digest, path):
    """Fold a track's identity into ``digest``, without reading its rows.

    Why the record and a stat rather than the bytes is `window_cache_key`'s
    to say; this is the mechanism.
    """

    digest.update(os.path.abspath(path).encode())
    if os.path.isfile(path):
        # A single file has no record; see `window_cache_key`.
        digest.update("<file>:{}".format(file_stamp(path)).encode())
        return
    manifest = read_manifest(path)
    digest.update(
        json.dumps(manifest, sort_keys=True).encode()
        if manifest is not None
        else b"<no manifest>"
    )
    try:
        entries = sorted(os.listdir(path))
    except OSError:
        digest.update(b"<unreadable>")
        return
    for name in entries:
        if not name.endswith(".parquet"):
            continue
        digest.update(
            "{}:{}".format(name, file_stamp(os.path.join(path, name))).encode()
        )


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


@functools.cache
def _signal_sql():
    """Return the grouping join, transpiled once per process.

    Once per process because the query never varies: the contig varies
    by what is registered under the two table names, not by the text,
    and the channel is a column the join carries through rather than a
    thing the text knows about.

    ``chan`` is projected rather than joined on. giql rewrites the
    ``ON`` clause and leaves the select list alone, so an extra column
    costs the join nothing and saves registering one frame per channel
    per contig.
    """

    return transpile_intervals(
        "SELECT w.idx, c.cstart - w.wstart AS offset, c.value, "
        "c.chan FROM {} AS w JOIN {} AS c ON w.interval "
        "INTERSECTS c.interval".format(WINDOWS_TABLE, TRACK_TABLE),
        (WINDOWS_TABLE, "wstart", "wend"),
        (TRACK_TABLE, "cstart", "cend"),
    )
