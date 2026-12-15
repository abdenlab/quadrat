"""Reading windows' signal straight from their sources, as they are drawn.

Provides `SourceWindows`, a reader of a fixed set of windows from
their signal sources at each read, and `FilledWindows`, the same
reader behind a store on disk that keeps each window once it is read.

Both answer the interface `quadrat.dataset.LocusDataset` reads signal
through, as `quadrat.cache.SiteReader` states it, and what
`quadrat.cache.WindowSignalCache` answers for the same windows of the
same sources, byte for byte.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import copy
import errno
import fcntl
import glob
import hashlib
import json
import os
import shutil
import tempfile
import time
from importlib.metadata import version

import numpy

from quadrat.cache import SiteReader, require_index
from quadrat.sources import SITE_DTYPES, SourceStack, framed_key, leaves, site_order

#: Folded into every key first, so a store key can never equal a key
#: minted for anything else from the same bytes.
_KEY_DOMAIN = b"quadrat-filled-windows\x00"

#: The store's layout. Folded into the key and recorded in the store,
#: so a change to the layout files a new store rather than misreading
#: an old one.
_STORE_VERSION = 3

#: A record's header: the window's row plus one, so a zeroed hole a
#: crash leaves never reads as row ``0``'s record, and how many sites
#: follow.
_HEADER = numpy.dtype([("row", "<i8"), ("n", "<i8")])

#: The site columns, in the order a record holds them, at the widths
#: `quadrat.cache.WindowSignalCache` holds them.
_SITE_COLUMNS = (("pos", "<i4"), ("val", "<f4"), ("chan", "<i2"))

#: The bytes one site takes in a record.
_SITE_BYTES = sum(numpy.dtype(dtype).itemsize for _, dtype in _SITE_COLUMNS)

#: Why a store's files could not be opened for writing, read as "read
#: the store as it is" rather than as a failure.
_UNWRITABLE = frozenset((errno.EACCES, errno.EPERM, errno.EROFS))

#: Why a store's file could not be locked, read as "keep nothing"
#: rather than as a failure: a filesystem with no ``flock``.
_UNLOCKABLE = frozenset((errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL))

#: How old a staging sibling must be before `FilledWindows.open` takes it
#: for one a killed process left, in seconds.
_STALE_STAGING_SECONDS = 3600


class SourceWindows(SiteReader):
    """Signal for a fixed set of windows, read from its sources at each read.

    The channels are the sources', laid end to end in the order given,
    as `quadrat.sources.SourceStack` lays them. Nothing is kept between
    reads but what the sources keep: every read asks each source for
    the windows it names, every window of a fetch in one call, and the
    draws `quadrat.cache.SiteReader` answers come from one
    `quadrat.sources.SignalSource.sites` of each. A window's sites are
    put in `quadrat.sources.site_order` wherever a source may repeat
    one, so repeated sites add as the window cache adds them. So a
    draw costs what its sources' reads cost, and answers what
    `quadrat.cache.WindowSignalCache` answers for the same windows of
    the same sources, byte for byte, and a total what
    `quadrat.cache.source_totals` totals.

    :param sources: The sources, each a `quadrat.sources.SignalSource`,
        prepared, in channel order.
    :param chroms: Each window's contig, one per window.
    :param starts: Each window's first base, as integers: the base a
        jitter of ``0`` reads first.
    :param ends: Each window's end, one past its last base.
    :raises ValueError: if ``chroms``, ``starts`` and ``ends`` differ in
        length.
    """

    def __init__(self, sources, chroms, starts, ends):
        chroms = numpy.asarray(chroms, dtype=str)
        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        if not len(chroms) == len(starts) == len(ends):
            raise ValueError(
                "SourceWindows takes one contig, start and end per window; got "
                "{}, {} and {}.".format(len(chroms), len(starts), len(ends))
            )
        names, codes = numpy.unique(chroms, return_inverse=True)
        self.source = SourceStack(sources)
        self._names = names
        self._codes = codes.astype(numpy.int32)
        self._starts = starts
        self._ends = ends
        self._key = None

    @property
    def n_channels(self):
        """Return how many channels a read answers with."""

        return self.source.n_channels

    @property
    def n_windows(self):
        """Return how many windows this reader reads."""

        return len(self._starts)

    def subset(self, rows):
        """Return a reader over the windows ``rows`` names, in that order.

        The sources are this reader's, with whatever they keep.

        :param rows: Row numbers of this reader's windows, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `SourceWindows` over the same sources.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        rows = _rows(rows, self.n_windows)
        picked = copy.copy(self)
        picked._codes = self._codes[rows]
        picked._starts = self._starts[rows]
        picked._ends = self._ends[rows]
        picked._key = None
        return picked

    def key(self):
        """Return the key a store of this reader's windows is filed under.

        It holds the installed version of this package and the store's
        layout version; each source's
        `quadrat.sources.SignalSource.key`, framed as
        `quadrat.sources.framed_key` frames it, in channel order, a
        stack counting as the sources it holds; and every
        window's contig, start and end, in row order. A change to any
        of them files a new store. Made at the first call and kept, so
        a copy of the reader, a worker's among them, answers it without
        asking the sources again.

        :returns: The key, as a hex `str`.
        :raises TypeError: if a source has no key.
        :raises: whatever else a source's ``key`` raises.
        """

        if self._key is None:
            digest = hashlib.sha256()
            digest.update(_KEY_DOMAIN)
            digest.update(version("quadrat").encode())
            digest.update(str(_STORE_VERSION).encode())
            for source in leaves([self.source]):
                digest.update(framed_key(source.key()).encode())
            for chrom in self._names[self._codes].tolist():
                digest.update(chrom.encode() + b"\x00")
            digest.update(self._starts.astype("<i8").tobytes())
            digest.update(self._ends.astype("<i8").tobytes())
            self._key = digest.hexdigest()
        return self._key

    def read(self, indices):
        """Return each window's sites and totals over its whole width, in one read of each source.

        :param indices: The windows, as row numbers, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `list`, one entry per window in the order given, of
            ``((pos, val, chan), totals)``: each position holding
            anything, as its offset from the window's start, its value
            and its channel, at the widths
            `quadrat.cache.WindowSignalCache` holds them; and each
            channel's total over the window, ``float64``, as its source
            totals it.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        :raises: whatever a source's read raises.
        """

        rows = _rows(indices, self.n_windows)
        if not len(rows):
            return []
        unique = numpy.unique(rows)
        parts, totals = self.source.read(*self._bounds(unique))
        sites = self._by_window(parts, len(unique))
        found = {
            row: (sites[place], totals[place])
            for place, row in enumerate(unique.tolist())
        }
        return [found[row] for row in rows.tolist()]

    def read_sites(self, indices):
        """Return each window's sites, as `read` answers them, totalling nothing.

        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        :raises: whatever a source's read raises.
        """

        rows = _rows(indices, self.n_windows)
        if not len(rows):
            return []
        unique = numpy.unique(rows)
        sites = self._by_window(self.source.sites(*self._bounds(unique)), len(unique))
        place = {row: at for at, row in enumerate(unique.tolist())}
        return [sites[place[row]] for row in rows.tolist()]

    def totals(self, indices):
        """Return each window's per-channel totals, as the sources' ``totals`` answer them.

        :param indices: The windows, as `read` takes them.
        :returns: A ``float64`` array of shape ``(len(indices),
            n_channels)``.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        return self.source.totals(*self._bounds(_rows(indices, self.n_windows)))

    def _bounds(self, rows):
        """The contig, start and end of each of ``rows``, as a source's read takes them."""

        return self._names[self._codes[rows]], self._starts[rows], self._ends[rows]

    def _by_window(self, parts, n_windows):
        """Site parts as one ``(pos, val, chan)`` per window of a read, in the read's order.

        Each window's sites are in `quadrat.sources.site_order` where a
        source may repeat one, and otherwise as the sources answered
        them, source by source.
        """

        # An empty part first, so a read of windows holding nothing
        # concatenates to empty arrays of the right types.
        parts = [tuple(numpy.zeros(0, dtype=dtype) for dtype in SITE_DTYPES)] + [
            tuple(
                numpy.asarray(column).astype(dtype, copy=False)
                for column, dtype in zip(part, SITE_DTYPES)
            )
            for part in parts
        ]
        index, pos, val, chan = (numpy.concatenate(column) for column in zip(*parts))
        if self.source.distinct:
            order = numpy.argsort(index, kind="stable")
        else:
            width = int(pos.max()) + 1 if len(pos) else 1
            order = site_order(index, pos, val, chan, width, self.n_channels)
        index, pos, val, chan = index[order], pos[order], val[order], chan[order]
        places = numpy.arange(n_windows)
        lows = numpy.searchsorted(index, places, side="left").tolist()
        highs = numpy.searchsorted(index, places, side="right").tolist()
        return [(pos[lo:hi], val[lo:hi], chan[lo:hi]) for lo, hi in zip(lows, highs)]


class FilledWindows(SiteReader):
    """Signal for a fixed set of windows, read once per window and kept.

    The first read of a window reads it whole from its
    `SourceWindows`, and keeps its totals and the positions that hold
    anything as a record in a store on disk; every later read of it, at
    any jitter and either orientation, is served from the record as
    `quadrat.cache.WindowSignalCache` serves its own, so it answers
    what `SourceWindows` answers, byte for byte. A read of several
    windows reads every one the store lacks in one read.

    **One store, every process on a host.** The store is a directory
    any number of processes read and fill at once, loader workers among
    them. A window's record is appended to one file under an exclusive
    ``flock`` on it, and only then is the window marked filled in an
    index every process maps, so a window is kept once and a reader
    never sees half a record. Two readers that miss one window at once
    both read it, and the second to take the lock finds it kept and
    keeps nothing. ``flock`` serialises processes on one host and on a
    filesystem that honours it; processes on several hosts should not
    share a store.

    **Kept until removed.** A store is never authoritative: a window it
    has not filled is read, and a record the index points past the end
    of the file, as a crash of the host can leave, is read again.
    Nothing reclaims a store, as `quadrat.cache.default_cache_dir`
    states of an entry. A store whose files cannot be opened for
    writing, for want of permission or on a read-only filesystem, is
    read as it is, and a window it has not filled is read at every
    draw; so is one on a filesystem with no ``flock``.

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
    store it opens records its reader's key, so a reader serves only a
    store of its own windows.

    Opened through `open`; `subset` makes the others, over the same
    store.

    :param reader: The `SourceWindows` the store's rows are read
        from, over every window the store holds.
    :param root: The store's directory, as `open` answers it.
    :param rows: The store row each window of this reader reads, as
        integers, or ``None`` for every row in order.
    """

    def __init__(self, reader, root, rows=None):
        self.reader = reader
        self.root = root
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
    def open(cls, reader, directory):
        """Return the store of ``reader``'s windows under ``directory``, made empty where absent.

        The store is ``directory/<key>``, the key being
        `SourceWindows.key`, so a store is found again by a reader of
        the same windows and sources and by no other. A staging
        sibling of the same key older than an hour, which only a killed
        process leaves, is removed when the store is made.

        :param reader: The `SourceWindows` the store is filled from.
        :param directory: Where stores are kept, as a `str`. Created if
            absent.
        :returns: A `FilledWindows` over every window ``reader`` reads.
        :raises ValueError: if the store found under the key records
            another key or count of windows or channels, which only a
            collision of keys or a store written by hand can make.
        :raises OSError: if the store is absent and cannot be made.
        :raises TypeError: for a source with no key, as
            `SourceWindows.key` refuses one.

        .. rubric:: Implementation notes

        A store is made in a staging sibling and renamed into place, so
        no process ever opens one half made; of two processes making
        one at once, the second's rename fails and it opens the first's.
        """

        key = reader.key()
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
                    json.dump(_meta(reader, key), handle)
                try:
                    os.rename(staging, root)
                except OSError:
                    if not os.path.isdir(root):
                        raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        _require_store(root, reader, key)
        return cls(reader, root)

    def subset(self, rows):
        """Return a reader over the windows ``rows`` names, in that order, on this store.

        :param rows: Row numbers of this reader's windows, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `FilledWindows` sharing this one's store.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        return FilledWindows(
            self.reader, self.root, self._rows[_rows(rows, self.n_windows)]
        )

    def read(self, indices):
        """Return each window's sites and totals, reading every one the store lacks in one read.

        As `SourceWindows.read` answers and refuses.

        :raises ValueError: also, at a process's first read, if the
            store does not record this reader's key, as `open` refuses.
        """

        rows = self._rows[_rows(indices, self.n_windows)].tolist()
        index, sites_file, writable = self._store()
        fd = sites_file.fileno()
        found = {}
        for row in rows:
            if row not in found:
                record = _recorded(fd, row, int(index[row]), self.n_channels)
                if record is not None:
                    found[row] = record
        missing = sorted(set(rows) - set(found))
        if missing:
            read = self.reader.read(missing)
            found.update(zip(missing, read))
            if writable:
                self._keep(index, fd, list(zip(missing, read)))
        return [found[row] for row in rows]

    def read_sites(self, indices):
        """Return each window's sites, as `read` answers and refuses them."""

        return [sites for sites, _ in self.read(indices)]

    def totals(self, indices):
        """Return each window's per-channel totals, as `read` answers and refuses them.

        :returns: A ``float64`` array of shape ``(len(indices),
            n_channels)``.
        """

        totals = numpy.zeros((len(indices), self.n_channels), dtype=numpy.float64)
        for at, (_, row) in enumerate(self.read(indices)):
            totals[at] = row
        return totals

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
            # Kept by another process since the look in `read`.
            records = [
                (row, record)
                for row, record in records
                if _recorded(fd, row, int(index[row]), self.n_channels) is None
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
        """The mapped index, the sites file and whether both can be written, per process."""

        local = self._handles()
        store = local.get("store")
        if store is None:
            # Checked once a process, so a reader built by hand over
            # another reader's store is refused rather than served.
            _require_store(self.root, self.reader, self.reader.key())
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


def _meta(reader, key):
    """What a store records of the reader it was made for."""

    return {
        "version": _STORE_VERSION,
        "key": key,
        "n_windows": reader.n_windows,
        "n_channels": reader.n_channels,
    }


def _require_store(root, reader, key):
    """Refuse a store whose record is not ``reader``'s, as `FilledWindows.open` states."""

    with open(os.path.join(root, "store.json")) as handle:
        recorded = json.load(handle)
    if recorded != _meta(reader, key):
        raise ValueError(
            "The store at {} records {}, and this reader needs {}; remove the "
            "directory to start it again.".format(root, recorded, _meta(reader, key))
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


def _rows(rows, n_windows):
    """Rows as an ``int64`` array, each refused as `quadrat.cache.require_index` refuses."""

    return numpy.asarray(
        [require_index("row", row, n_windows, "the windows read here") for row in rows],
        dtype=numpy.int64,
    )


def _record_bytes(n_sites, n_channels):
    """The bytes a record of ``n_sites`` sites over ``n_channels`` channels takes."""

    return _HEADER.itemsize + 8 * n_channels + n_sites * _SITE_BYTES


def _recorded(fd, row, entry, n_channels):
    """The ``(sites, totals)`` a store record at index entry ``entry`` holds for ``row``, or ``None``."""

    if entry <= 0:
        return None
    offset = entry - 1
    head = os.pread(fd, _HEADER.itemsize, offset)
    if len(head) < _HEADER.itemsize:
        return None
    ((recorded, n),) = numpy.frombuffer(head, dtype=_HEADER).tolist()
    if recorded != row + 1:
        return None
    size = _record_bytes(n, n_channels) - _HEADER.itemsize
    body = os.pread(fd, size, offset + _HEADER.itemsize)
    if len(body) < size:
        return None
    totals = numpy.frombuffer(body, dtype="<f8", count=n_channels)
    columns, at = [], 8 * n_channels
    for _, dtype in _SITE_COLUMNS:
        columns.append(numpy.frombuffer(body, dtype=dtype, count=n, offset=at))
        at += numpy.dtype(dtype).itemsize * n
    return tuple(columns), totals
