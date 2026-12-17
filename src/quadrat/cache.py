"""The window cache, and the grouping of a window set's sites.

Provides `WindowSignalCache`, the one window cache: a store on disk,
read through memory maps, that keeps each window's sites as they are
read; `group_track` that groups a window set's sites into arrays within
a memory budget, as `quadrat.loci.extract_signal` reads them;
`pooled_totals`, the per-window totals the loader's filters weigh;
`joint_windows` that lays peaks and negatives out as one window set;
`resolve_memory_budget` that resolves the bytes a process may use;
`default_cache_dir` and `make_scratch_dir` that decide where stores
and scratch directories go; `hash_reference` that a key folds a
reference in with; `owned_scratch_dir` that makes a scratch directory
reaped at exit, and `reap_scratch_dir_with` that reaps one once what
uses it is collected; `SiteReader`, the reader interface every reader
of a window's sites answers through; and
`require_windows`, `require_index`, `require_rows`, `require_perm`,
`channel_groups`, `window_columns` and `scatter_sites`, the argument
checks, the window decomposition and the draw this package's readers
of window sets share.

Every channel is read through a `quadrat.sources.SignalSource`; nothing
here knows what a source reads from.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import atexit
import contextlib
import dataclasses
import errno
import fcntl
import functools
import glob
import json
import mmap
import os
import re
import shutil
import tempfile
import time
import uuid
import weakref
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy

from quadrat._engine import (
    import_on_first_use,
    n_cpus,
    require_integer,
)
from quadrat.pileup.plan import memory_budget_and_source
from quadrat.sources import (
    SITE_DTYPES,
    SourceStack,
    as_source,
    by_contig,
    leaves,
    site_order,
    track_list,
)
from quadrat.stores import BIGWIG_CHUNK_BYTES, ProcessLocalHandles, SequenceStore

#: The layout of a `WindowSignalCache` store. Leads the name
#: `WindowSignalCache.open` files a store under and is recorded in it,
#: so a change to the layout files a new store rather than misreading
#: an old one.
_STORE_VERSION = 4

#: A record's header: the window's row plus one, so a zeroed hole a
#: crash leaves never reads as row ``0``'s record, and how many sites
#: follow.
_HEADER = numpy.dtype([("row", "<i8"), ("n", "<i8")])

#: The site columns, in the order a record holds them.
_SITE_COLUMNS = (("pos", "<i4"), ("val", "<f4"), ("chan", "<i2"))

#: The bytes one site takes in a record.
_SITE_BYTES = sum(numpy.dtype(dtype).itemsize for _, dtype in _SITE_COLUMNS)

#: Why a store's files could not be opened for writing, read as "read
#: the store as it is" rather than as a failure.
_UNWRITABLE = frozenset((errno.EACCES, errno.EPERM, errno.EROFS))

#: Why a store's file could not be locked, read as "keep nothing"
#: rather than as a failure: a filesystem with no ``flock``.
_UNLOCKABLE = frozenset((errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL))

#: How old a staging sibling must be before `WindowSignalCache.open`
#: takes it for one a killed process left, in seconds.
_STALE_STAGING_SECONDS = 3600

#: Where stores and piled-up tracks go when no directory is named. Read on every call
#: rather than once, so a process that sets it after importing this
#: package is not left pointed at the real user cache.
_CACHE_DIR_ENV = "QUADRAT_CACHE_DIR"


#: The kinds of what is persisted that `default_cache_dir` resolves a
#: directory for, each a directory of its own under one root: window
#: cache stores, and the tracks alignments are piled up into.
_CACHE_KINDS = ("windows", "tracks")


#: Where a scratch directory is made when none is named. Read on every
#: call, as `_CACHE_DIR_ENV` is and for the same reason. It exists
#: because the platform temporary directory is a tmpfs on many compute
#: nodes -- i.e., RAM -- and a store or a grouping is gigabytes, which
#: there would be held in memory while it looked like a file.
_SCRATCH_DIR_ENV = "QUADRAT_SCRATCH_DIR"


#: The four arrays a grouped result is written as, in the order
#: `group_track` returns them, each with its byte width and whether
#: its length is one more than the window count rather than the site
#: count.
#:
#: One table because it is one file layout, which `_Spill` writes and
#: `_loaded_arrays` reads back.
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

#: The share of the memory budget a grouping, or a fill of the window
#: cache, holds. The rest is the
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


#: The exit hook `owned_scratch_dir` registered for each scratch
#: directory this process owns, by path, so a directory removed early
#: drops its hook rather than leaving it registered until exit. A live
#: registry, not a constant: an entry lasts as long as its directory,
#: until the process exits or, for one `reap_scratch_dir_with` ties to
#: an owner, until that owner is collected.
_scratch_reaps = {}

#: The most a site costs, in bytes, while a run or a block of them is
#: put in order, as measured with `tracemalloc` over 4M sites: a run
#: peaks at 38 bytes a site, 42 where a channel of counts has the sort
#: check for ties, and a block gathered from eight runs at 38.
_ORDERING_BYTES_PER_SITE = 42

#: The bytes `_open_array` writes zeros in where it cannot allocate a
#: file's blocks without writing them.
_ZERO_FILL_BYTES = 1 << 20


class _CacheWriteError(OSError):
    """Raised when a write to a cache directory fails.

    `_writing` raises it in place of whatever a write raised, so a
    write that fails can be told from a track that cannot be read. It
    never reaches a caller: a grouping raises what the write raised,
    through `_unwrapped_writes`.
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
    `quadrat.dynamic.SourceWindows` reads its windows' sites from their
    sources at every read, and `WindowSignalCache` reads them from its
    store, reading those it lacks through a `SourceWindows`.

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
    """Signal for a fixed set of windows, kept in a store on disk as each is read.

    The one window cache. A read of a window the store holds is a slice
    of a memory-mapped file and a scatter: the sampler has already
    chosen the window and the jitter offset, and the store was made for
    exactly these windows, so there is nothing to look up. A read of a
    window the store lacks reads it whole from its `SourceWindows`, and
    keeps its totals and the positions that hold anything as a record,
    so every later read of it, at any jitter and either orientation, is
    a slice. A read of several windows reads every one the store lacks
    in one read. What it answers is what `SourceWindows` answers, byte
    for byte, whichever reads filled the store and in whatever order.

    **Filled as it is read, or all at once.** The loader's totals,
    which its filters weigh before the first batch, are read through
    the store, so every window they weigh is kept by then; `fill` keeps
    every window a reader holds that the store lacks, before training
    rather than at the first draw of each.

    **One store, every process on a host.** The store is a directory
    any number of processes read and fill at once, loader workers among
    them. A window's record is appended to one file under an exclusive
    ``flock`` on it, and only then is the window marked filled in an
    index every process maps, so a window is kept once and a reader
    never sees half a record. Two readers that miss one window at once
    both read it, and the second to take the lock finds it kept and
    keeps nothing. ``flock`` serialises processes on one host and on a
    filesystem that honours it; processes on several hosts should not
    share a store. Nor should threads of one process fill one reader at
    once: a process's threads share its handle on the records file, and
    ``flock`` does not keep them apart.

    **Memory-mapped, never held.** Each process maps the records file
    read-only, and maps it again when the index names a record past
    the end it mapped, which another process has appended since. What a
    read touches is paged in by the operating system and can be paged
    out again, so the store costs a process its page cache rather than
    its heap, whatever its size.

    **Kept until removed.** A store is never authoritative: a window it
    has not filled is read, and a record the index points past the end
    of the file, as a crash of the host can leave, is read again.
    Nothing reclaims a store, as `default_cache_dir` states. A store
    whose files cannot be opened for writing, for want of permission or
    on a read-only filesystem, is read as it is, and a window it has not
    filled is read at every draw; so is one on a filesystem with no
    ``flock``.

    **On disk.** A store is a directory of three files. ``store.json``
    records the layout's version, the key and the counts of windows and
    channels. ``index.npy`` holds one ``int64`` per window: ``0`` where
    the window is not filled, else one more than the offset of its
    record. ``sites.bin`` holds the records end to end, each the
    window's row plus one and its count of sites ``n``, as little-endian
    ``int64``; each channel's total, as little-endian ``float64``; and
    the ``n`` sites' offsets (``<i4``), values (``<f4``) and channels
    (``<i2``), column by column. A record so takes ``16 + 8 *
    n_channels + 10 * n`` bytes, and a row of ``0`` never heads one, so
    a run of zeros a crash leaves is never read as a record.

    Each process holds the store's files as objects the collector
    closes, so dropping a reader releases them, and checks once that the
    store it opens records this reader's key, so a reader serves only a
    store of its own windows.

    Opened through `open`; `subset` makes the others, over the same
    store.

    :param reader: The `quadrat.dynamic.SourceWindows` the store's rows
        are read from, over every window the store holds.
    :param root: The store's directory, as `open` answers it.
    :param key: The key the store records, as `open` answers it.
    :param rows: The store row each window of this reader reads, as
        integers, or ``None`` for every row in order.

    .. rubric:: Implementation notes

    Sparse because the dense form does not fit. One entry per recorded
    position costs about 5.6 GB over a whole process tree for 57,742
    windows of 2,000 bp over 68 channels, where the dense ``windows x
    span x channels`` array for the same inputs is 31.4 GB; and pooling
    changes how positions are labelled rather than how many there are,
    so the cost is insensitive to channel count.

    Records are sliced from a map rather than read with ``pread``, so a
    window read again costs no copy and no system call, and a store far
    larger than memory is read at the cost of the pages its draws touch.
    """

    def __init__(self, reader, root, key, rows=None):
        self.reader = reader
        self.root = root
        self.key = key
        if rows is None:
            rows = numpy.arange(reader.n_windows, dtype=numpy.int64)
        self._rows = numpy.asarray(rows, dtype=numpy.int64)
        self._local = None

    @property
    def n_channels(self):
        """Return how many channels a read answers with."""

        return self.reader.n_channels

    @property
    def n_windows(self):
        """Return how many windows this reader reads."""

        return len(self._rows)

    @classmethod
    def open(cls, reader, directory, *, scratch=False):
        """Return the store of ``reader``'s windows under ``directory``, made empty where absent.

        The store is ``directory/v<layout>-<key>``, the layout being
        the version of the store's layout this package writes and the
        key `quadrat.dynamic.SourceWindows.key`, so a store is found
        again by a reader of the same windows and sources and by no
        other, and a change of layout files a new one. A scratch store
        is instead named afresh, so nothing finds it again
        and a source with no key can be kept in one. A staging sibling of
        the same key older than an hour, which only a killed process
        leaves, is removed when the store is made.

        :param reader: The `quadrat.dynamic.SourceWindows` the store is
            filled from.
        :param directory: Where stores are kept, as a `str`. Created if
            absent.
        :param scratch: Whether the store is made for this call alone,
            under a name of its own, rather than under the reader's key.
        :returns: A `WindowSignalCache` over every window ``reader``
            reads.
        :raises ValueError: if the store found under the key records
            another key or count of windows or channels, which only a
            collision of keys or a store written by hand can make.
        :raises OSError: if the store is absent and cannot be made.
        :raises TypeError: unless ``scratch``, for a source with no
            key, as `quadrat.dynamic.SourceWindows.key` refuses one.

        .. rubric:: Implementation notes

        A store is made in a staging sibling and renamed into place, so
        no process ever opens one half made; of two processes making
        one at once, the second's rename fails and it opens the first's.
        """

        if scratch:
            key = uuid.uuid4().hex
        else:
            key = "v{}-{}".format(_STORE_VERSION, reader.key())
        root = os.path.join(directory, key)
        if not os.path.isdir(root):
            os.makedirs(directory, exist_ok=True)
            _sweep_staging(directory, key)
            staging = tempfile.mkdtemp(prefix=key + ".staging-", dir=directory)
            try:
                numpy.lib.format.open_memmap(
                    os.path.join(staging, "index.npy"),
                    mode="w+",
                    dtype=numpy.int64,
                    shape=(reader.n_windows,),
                ).flush()
                open(os.path.join(staging, "sites.bin"), "wb").close()
                with open(os.path.join(staging, "store.json"), "w") as handle:
                    json.dump(_store_meta(reader, key), handle)
                try:
                    os.rename(staging, root)
                except OSError:
                    if not os.path.isdir(root):
                        raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        _require_store(root, reader, key)
        return cls(reader, root, key)

    def subset(self, rows):
        """Return a reader over the windows ``rows`` names, in that order, on this store.

        :param rows: Row numbers of this reader's windows, each as
            `require_index` takes one.
        :returns: A `WindowSignalCache` sharing this one's store.
        :raises TypeError: as `require_index` raises.
        :raises IndexError: as `require_index` raises.
        """

        return WindowSignalCache(
            self.reader,
            self.root,
            self.key,
            self._rows[require_rows(rows, self.n_windows)],
        )

    def n_filled(self):
        """Return how many of this reader's windows the store holds.

        What tells a full store from one `fill` could not write to,
        both of which `fill` answers ``0`` for. Counted from the index
        alone; a record a crash left unreadable counts as held until a
        read finds it so and reads the window again.
        """

        index = self._store()[0]
        return int(numpy.count_nonzero(index[self._rows]))

    def read(self, indices):
        """Return each window's sites and totals, reading every one the store lacks in one read.

        As `quadrat.dynamic.SourceWindows.read` answers and refuses,
        except that every array is read-only, whether the store held
        the window or it was read now: a held window's arrays are views
        of the store's map.

        :raises ValueError: also, at a process's first read, if the
            store does not record this reader's key, as `open` refuses.
        """

        rows = self._rows[require_rows(indices, self.n_windows)].tolist()
        held = self._held(rows)[0]
        return [held[row] for row in rows]

    def read_sites(self, indices):
        """Return each window's sites, as `read` answers and refuses them."""

        return [sites for sites, _ in self.read(indices)]

    def totals(self, indices):
        """Return each window's per-channel totals, as `read` answers and refuses them.

        :returns: A ``float64`` array of shape ``(len(indices),
            n_channels)``.
        """

        read = self.read(indices)
        totals = numpy.zeros((len(read), self.n_channels), dtype=numpy.float64)
        for at, (_, row) in enumerate(read):
            totals[at] = row
        return totals

    def fill(self, *, memory_budget=None):
        """Keep every window of this reader the store lacks, reading each once.

        The windows are read contig by contig, in order of their start,
        in runs `quadrat.dynamic.SourceWindows.runs` sizes to
        ``memory_budget``, each run in one read of
        every source, as a draw that misses them would read them; what
        is kept is what those draws would have kept, byte for byte. What
        this process opened to read them is let go after, as
        `quadrat.sources.SignalSource.release` lets it go, and opened
        again at its next read. A store that cannot be written, as the
        class states, keeps nothing, and this reads nothing.

        :param memory_budget: The bytes this process may use, as
            `resolve_memory_budget` resolves it; it decides only how
            many windows are read at once, never what is kept.
        :returns: How many windows were read, as an `int`.
        :raises TypeError: if ``memory_budget`` is not an integer as
            `quadrat._engine.require_integer` takes one.
        :raises ValueError: if ``memory_budget`` is less than one, or
            where it is ``None`` and `quadrat.pileup.plan.memory_budget`
            raises.
        :raises: whatever a source's read raises.
        """

        budget = resolve_memory_budget(memory_budget)
        index, _, writable = self._store()
        if not writable:
            return 0
        rows = numpy.unique(self._rows)
        missing = rows[index[rows] == 0]
        read = 0
        try:
            for run in self.reader.runs(missing, budget):
                read += self._held(run.tolist())[1]
        finally:
            self.reader.source.release()
        return read

    def _held(self, rows):
        """The ``(sites, totals)`` of each of ``rows`` by row, reading and keeping those the store lacks; with how many it read."""

        found = self._found(rows)
        missing = sorted(set(rows) - set(found))
        if missing:
            found.update(self._read_and_keep(missing))
        return found, len(missing)

    def _found(self, rows):
        """The ``(sites, totals)`` of each of ``rows`` the store holds, by row."""

        index = self._store()[0]
        found = {}
        for row in rows:
            if row not in found:
                record = self._recorded(row, int(index[row]))
                if record is not None:
                    found[row] = record
        return found

    def _read_and_keep(self, rows):
        """Read ``rows`` from the sources, keep them where the store can be written, and answer them by row."""

        index, sites_file, writable = self._store()
        read = list(zip(rows, self.reader.read(rows)))
        # Read-only, as a held window's arrays are, as `read` states.
        for _, (sites, totals) in read:
            for array in (*sites, totals):
                array.flags.writeable = False
        if writable:
            self._keep(index, sites_file.fileno(), read)
        return dict(read)

    def _recorded(self, row, entry):
        """The ``(sites, totals)`` the record at index entry ``entry`` holds for ``row``, or ``None``."""

        if entry <= 0:
            return None
        offset = entry - 1
        n_channels = self.n_channels
        mapped = self._mapped(offset + _HEADER.itemsize)
        if mapped is None:
            return None
        ((recorded, n),) = numpy.frombuffer(
            mapped, dtype=_HEADER, count=1, offset=offset
        ).tolist()
        if recorded != row + 1:
            return None
        end = offset + _record_bytes(n, n_channels)
        mapped = self._mapped(end)
        if mapped is None:
            return None
        at = offset + _HEADER.itemsize
        totals = numpy.frombuffer(mapped, dtype="<f8", count=n_channels, offset=at)
        at += 8 * n_channels
        columns = []
        for _, dtype in _SITE_COLUMNS:
            columns.append(numpy.frombuffer(mapped, dtype=dtype, count=n, offset=at))
            at += numpy.dtype(dtype).itemsize * n
        return tuple(columns), totals

    def _mapped(self, end):
        """This process's map of the records file, mapped again if it ends before ``end``; ``None`` if the file does too."""

        local = self._handles()
        mapped = local.get("mapped")
        if mapped is None or len(mapped) < end:
            # The old map is dropped rather than closed: arrays a read
            # answered may still view it, and it is unmapped when the
            # last of them is collected.
            sites_file = self._store()[1]
            size = os.fstat(sites_file.fileno()).st_size
            if size < end:
                return None
            mapped = local["mapped"] = mmap.mmap(
                sites_file.fileno(), size, access=mmap.ACCESS_READ
            )
        return mapped

    def _keep(self, index, fd, read):
        """Append each window's record the store still lacks, in one write under the lock."""

        records = [
            (
                row,
                numpy.array([(row + 1, len(sites[0]))], dtype=_HEADER).tobytes()
                + numpy.asarray(totals, dtype="<f8").tobytes()
                + b"".join(
                    numpy.asarray(column, dtype=dtype).tobytes()
                    for column, (_, dtype) in zip(sites, _SITE_COLUMNS)
                ),
            )
            for row, (sites, totals) in read
        ]
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as error:
            if error.errno in _UNLOCKABLE:
                # Kept nothing, as the class states.
                return
            raise
        try:
            # Kept by another process since this one looked.
            records = [
                (row, record)
                for row, record in records
                if self._recorded(row, int(index[row])) is None
            ]
            if not records:
                return
            offset = os.lseek(fd, 0, os.SEEK_END)
            data = memoryview(b"".join(record for _, record in records))
            written = 0
            while written < len(data):
                written += os.write(fd, data[written:])
            for row, record in records:
                index[row] = offset + 1
                offset += len(record)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def _store(self):
        """The mapped index, the records file and whether both can be written, per process."""

        local = self._handles()
        store = local.get("store")
        if store is None:
            # Checked once a process, so a reader built by hand over
            # another reader's store is refused rather than served.
            _require_store(self.root, self.reader, self.key)
            index_path = os.path.join(self.root, "index.npy")
            sites_path = os.path.join(self.root, "sites.bin")
            try:
                index = numpy.load(index_path, mmap_mode="r+")
                # Unbuffered, so the descriptor is the file's and closes
                # with the object.
                sites_file = open(sites_path, "r+b", buffering=0)
                writable = True
            except OSError as error:
                if error.errno not in _UNWRITABLE:
                    raise
                index = numpy.load(index_path, mmap_mode="r")
                sites_file = open(sites_path, "rb", buffering=0)
                writable = False
            store = local["store"] = (index, sites_file, writable)
        return store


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
    window cache's store is named as `WindowSignalCache.open` names it,
    by its windows and sources, so a sweep over window
    geometries makes a fresh store per geometry and keeps every one of
    them; each grows with the windows read into it, to gigabytes at a
    realistic locus set, and its key holds the package's version. A
    managed track entry, as `quadrat.managed.managed_tracks`
    writes one, is keyed as `quadrat.managed.alignments_key` states,
    so one is kept per alignment specification whatever the window
    sets, and each is the Parquet tracks of one pileup over the whole
    reference, which grow with the positions its alignments cover. The
    key holds the package's version, so each release piles every
    specification up again and leaves the earlier entries in place.
    There is no eviction, no age limit and no size cap, deliberately:
    a retention policy for someone else's disk is the caller's to set,
    and a sweep that deletes gigabytes should not be something a
    library does on its own initiative. A caller who needs the space
    bounded should point ``QUADRAT_CACHE_DIR`` somewhere they manage
    and delete store and entry directories outright -- each is
    self-contained, and a missing one is a miss rather than an error.

    :param kind: ``"windows"`` for window cache stores, or ``"tracks"``
        for managed track entries.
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

    Where a grouping spills its arrays, and where a loader with
    ``cache_dir=False`` keeps its window cache's stores: for anything
    that keeps files only for this process's life. It is removed when
    the process that made it exits, by that process and no other, as
    `_reap_scratch` states; sooner, once what uses it is collected,
    where `reap_scratch_dir_with` ties it to that; or at once where the
    block raises, whose exception then propagates.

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


def reap_scratch_dir_with(owner, root):
    """Remove a scratch directory `owned_scratch_dir` made once ``owner`` is collected, rather than at exit.

    For a directory whose files only ``owner`` uses, so a process that
    makes many such owners holds the files of those still alive rather
    than of every one it made. Removed by the process that made it and
    no other, as `_reap_scratch` states; at exit, by the hook
    `owned_scratch_dir` registered, if ``owner`` is still alive then.

    :param owner: The object whose collection removes the directory.
    :param root: The directory, as `owned_scratch_dir` yielded it.
    """

    weakref.finalize(owner, _reap_early, root, os.getpid()).atexit = False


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


def require_rows(rows, n_windows):
    """Return rows as an ``int64`` array, each refused as `require_index` refuses it."""

    return numpy.asarray(
        [require_index("row", row, n_windows, "the windows read here") for row in rows],
        dtype=numpy.int64,
    )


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
    # Grouped straight into a scratch directory, so the arrays are never
    # held while they are grouped, then loaded and the directory removed.
    with _unwrapped_writes(), owned_scratch_dir(scratch_dir) as root:
        meta, _ = _group_into(root, windows, sources, bound_columns, budget)
    try:
        arrays = _loaded_arrays(root, unlink=True)
    finally:
        # Whether the load returns or raises: a failed load on a tmpfs
        # is the worst moment to hold the rest of the arrays until exit.
        shutil.rmtree(root, ignore_errors=True)
        _unregistered(root)
    return (*arrays, meta["n_channels"])


def pooled_totals(totals, sources, channel_group_sizes):
    """Return per-channel totals pooled into channel groups, as the loader's filters weigh them.

    Each group's channels are added in ``float64`` in one fixed order,
    whatever read them and in whatever order: the channels of the
    sources that set ``concurrent`` first, in channel order, then the
    rest in channel order. The result is answered as ``float32``.

    **What a channel's total is.** A channel's total over a window is
    what its source's `quadrat.sources.SignalSource.totals` answers,
    summed in ``float64`` per window rather than per batch, so a locus's
    total does not depend on how the windows were batched. For a table
    of counts that is what the window's sites add up to, taken from the
    values as they are stored.

    On a channel of coverage deltas that total is the area under the
    window's coverage, i.e., its per-base coverage summed, rather than
    a count of records: each record adds the bases it covers that fall
    inside the window. That is about the read length times the records
    only where every record lies inside the window, and less where one
    overhangs an end. A band chosen for counts therefore shifts at both
    ends when it is applied to such a total, e.g., by
    `quadrat.loci.within_counts`: five 20-base records inside a window
    total 5 as 5' counts and 100 as coverage, so the floor is cleared by
    fewer records than on counts and the ceiling exceeded by fewer too.
    Nothing refuses a band for the kind of channel it is applied to.

    On a bigWig channel the total is its per-base values summed over the
    window, read as `quadrat.stores.bigwig_windows` reads them, so a NaN
    counts as zero. Whether that is a count, an area or something else
    is the bigWig's to say: a bigWig of 5' counts totals as the counts
    track of the same reads does, and one of coverage as a channel of
    coverage deltas does.

    :param totals: A ``float64`` array of shape ``(windows, channels)``,
        as `quadrat.cache.WindowSignalCache.totals` and
        `quadrat.dynamic.SourceWindows.totals` answer it.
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
    """Return the bytes this process may use, as a grouping and a fill of the window cache take them.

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
    existing directory, rather than held. ``sources`` are as
    `_checked_sources` answers them and ``budget`` as `_checked_budget`
    does. What it holds while it works is fitted to ``budget``, as
    `group_track` states, and what it spills on the way is a scratch
    directory inside ``directory``, removed before this returns, whether
    it returns or raises; the array files are left in place where it
    raises. Answers the arrays' counts, as `_array_counts` spells them,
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
    """Return the channel, window and site counts of grouped arrays, in their one spelling."""

    return {
        "n_channels": int(n_channels),
        "n_windows": int(n_windows),
        "n_sites": int(n_sites),
    }


@contextlib.contextmanager
def _unwrapped_writes():
    """Raise a `_CacheWriteError` as the failure `_writing` took it from.

    So a failed write reaches a caller as what the write raised (e.g., a `PermissionError` as one), and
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


def _hash_file(digest, path):
    """Fold a file's bytes into ``digest``, or the fact of its absence."""

    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        digest.update(b"<absent>")


def _reap_early(root, owner_pid):
    """Remove a scratch directory before exit, and drop the exit hook `owned_scratch_dir` registered for it."""

    if os.getpid() != owner_pid:
        return
    _unregistered(root)
    shutil.rmtree(root, ignore_errors=True)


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


def _store_meta(reader, key):
    """What a store records of the reader it was made for."""

    return {
        "version": _STORE_VERSION,
        "key": key,
        "n_windows": reader.n_windows,
        "n_channels": reader.n_channels,
    }


def _require_store(root, reader, key):
    """Refuse a store whose record is not ``reader``'s, as `WindowSignalCache.open` states."""

    with open(os.path.join(root, "store.json")) as handle:
        recorded = json.load(handle)
    if recorded != _store_meta(reader, key):
        raise ValueError(
            "The store at {} records {}, and this reader needs {}; remove the "
            "directory to start it again.".format(
                root, recorded, _store_meta(reader, key)
            )
        )


def _sweep_staging(directory, key):
    """Remove staging siblings of ``key`` older than `_STALE_STAGING_SECONDS`."""

    now = time.time()
    for staging in glob.glob(os.path.join(directory, glob.escape(key) + ".staging-*")):
        try:
            stale = now - os.stat(staging).st_mtime > _STALE_STAGING_SECONDS
        except OSError:
            continue
        if stale:
            shutil.rmtree(staging, ignore_errors=True)


def _record_bytes(n_sites, n_channels):
    """The bytes a record of ``n_sites`` sites over ``n_channels`` channels takes."""

    return _HEADER.itemsize + 8 * n_channels + n_sites * _SITE_BYTES
