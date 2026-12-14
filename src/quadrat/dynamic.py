"""Reading windows' signal straight from their alignments, as they are drawn.

Provides `AlignmentWindows`, a reader of windows' signal from their
alignments' regions; `FilledWindows`, the same reader behind a store
on disk; `require_alignment_channels`, the checks both make of their
channels; and `group_totals`, which pools per-channel totals.

Both readers answer the interface `quadrat.dataset.LocusDataset`
reads signal through, as `quadrat.cache.SiteReader` states it; what
they answer, against the window cache of a pileup, `AlignmentWindows`
states.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`. Reading needs the
``pileup`` extra, as a pileup does.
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

from quadrat._engine import (
    SIZES_TABLE,
    engine,
    exclusive_pileup,
    import_on_first_use,
    registered_frames,
)
from quadrat.alignments import (
    bam_contigs,
    bam_index_path,
    deregister_alignments,
    register_alignments,
)
from quadrat.cache import (
    SiteReader,
    channel_groups,
    count_sites,
    coverage_sites,
    require_index,
    rows_window_totals,
)
from quadrat.managed import Alignments, alignments_key
from quadrat.pileup.sql import pileup_sql, record_filters
from quadrat.pileup.track import (
    chrom_sizes_frame,
    skipped_records,
    skipped_reference_error,
)
from quadrat.reference import chrom_lengths
from quadrat.tables import COUNTS, strand_slices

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

#: The most regions one query reads, over all the tables of a channel;
#: `AlignmentWindows`' notes give the figures that set it.
_REGIONS_PER_QUERY = 256

#: Why a store's files could not be opened for writing, read as "read
#: the store as it is" rather than as a failure.
_UNWRITABLE = frozenset((errno.EACCES, errno.EPERM, errno.EROFS))

#: Why a store's file could not be locked, read as "keep nothing"
#: rather than as a failure: a filesystem with no ``flock``.
_UNLOCKABLE = frozenset((errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL))

#: How old a staging sibling must be before `FilledWindows.open` takes it
#: for one a killed process left, in seconds.
_STALE_STAGING_SECONDS = 3600


class _TotallingReader(SiteReader):
    """A `quadrat.cache.SiteReader` whose ``read`` answers each window's totals beside its sites.

    A subclass provides ``read(indices)``, answering one ``(sites,
    totals)`` per index, in order; the sites are what `read_sites`
    answers.
    """

    def read_sites(self, indices):
        """Return each window's sites, as ``read`` answers and refuses them."""

        return [sites for sites, _ in self.read(indices)]


class AlignmentWindows(_TotallingReader):
    """Signal for a fixed set of windows, piled up from alignments at each read.

    Each channel is an `quadrat.managed.Alignments`: one row of the
    answer where its aggregate is unstranded, else two, ``+`` then
    ``-``, as `quadrat.managed.Alignments` lays them out, its paths
    pooled into its rows.

    **A read.** Each window a read asks for is widened by how far a
    record can start from a position it counts at, merged with its
    neighbours where they meet, and each channel's alignments are piled
    up over those regions alone, by one query per channel per
    `_REGIONS_PER_QUERY` regions across its tables:
    `quadrat.pileup.sql.pileup_sql` given ``regions``, which reads each
    region through the alignment's index. It is the query a pileup of
    the whole alignment runs, over the records whose start lies in a
    region, so every position inside a window holds what the pileup's
    track holds there. Each window's sites are taken from those rows as
    `quadrat.cache.WindowSignalCache` holds a track's, through
    `quadrat.cache.coverage_sites` for coverage, and its totals as
    `quadrat.cache.window_group_sums` takes a track's, through
    `quadrat.cache.rows_window_totals`, so a draw answers what the
    window cache answers for it, byte for byte, and a total what the
    tracks total.

    How far a record can start from a position it counts at, on a
    contig, `reaches` states: it turns on the longest reference any
    record there that the channel counts spans. The longest spans are
    read at the first read, by one pass over each channel's alignments,
    and kept, so a store that holds every window a run draws never
    makes the pass; a read costs in
    proportion to the records near its windows and to the longest
    record on each window's contig: one record across a long intron
    widens every window on its contig by the intron.

    `read` reads every window of a fetch in one read, and the draws
    `quadrat.cache.SiteReader` answers come from it. The alignments and
    the contig sizes are registered into the engine's session for each
    read and dropped after it, under `quadrat._engine.exclusive_pileup`,
    waiting for whatever else in the process holds it.

    :param channels: The channels, as `require_alignment_channels`
        takes them.
    :param sequences: The reference, as `quadrat.pileup_alignments`
        takes it.
    :param chroms: Each window's contig, one per window.
    :param starts: Each window's first base, as integers: the base a
        jitter of ``0`` reads first.
    :param ends: Each window's end, one past its last base.
    :raises ValueError: if ``chroms``, ``starts`` and ``ends`` differ in
        length; and as `require_alignment_channels` raises, before any
        alignment is read.
    :raises TypeError: as `require_alignment_channels` raises.
    :raises FileNotFoundError: as `require_alignment_channels` raises.

    .. rubric:: Implementation notes

    Measured over two million records on one 50 Mb contig: a query of
    16 to 256 regions of 2,400 bases costs 1.0 to 1.5 ms a region, one
    of 1,024 regions 3.4 ms a region, and one region alone 18 to 60 ms,
    the cost of a query. A region reaches the index only where both its
    bounds are on ``start``: ``start < hi AND "end" > lo`` reads the
    contig from its first base, and an ``OR`` of ranges in one
    ``WHERE`` reads it whole. That is why the reach is bounded by the
    longest record rather than taken from each record's end, and why
    the regions are ``UNION ALL`` branches.
    """

    def __init__(self, channels, sequences, chroms, starts, ends):
        channels = require_alignment_channels(channels)
        chroms = numpy.asarray(chroms, dtype=str)
        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        if not len(chroms) == len(starts) == len(ends):
            raise ValueError(
                "AlignmentWindows takes one contig, start and end per window; got "
                "{}, {} and {}.".format(len(chroms), len(starts), len(ends))
            )
        names, codes = numpy.unique(chroms, return_inverse=True)
        self.channels = channels
        self.sequences = os.fspath(sequences)
        self._names = tuple(str(name) for name in names)
        self._codes = codes.astype(numpy.int32)
        self._starts = starts
        self._ends = ends
        self._key = None
        self._local = None
        self._lengths = dict(chrom_lengths(self.sequences))
        self._contigs = tuple(
            tuple(frozenset(bam_contigs(path)) for path in channel.paths)
            for channel in channels
        )
        self._reach = None

    @property
    def n_channels(self):
        """Return how many channels a read answers with."""

        return sum(channel.n_channels for channel in self.channels)

    @property
    def n_windows(self):
        """Return how many windows this reader reads."""

        return len(self._starts)

    def subset(self, rows):
        """Return a reader over the windows ``rows`` names, in that order.

        Nothing is read again: the contigs, and the reach once read,
        are this reader's.

        :param rows: Row numbers of this reader's windows, each as
            `quadrat.cache.require_index` takes one.
        :returns: An `AlignmentWindows` over the same channels.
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
        layout version; each channel's `quadrat.managed.alignments_key`,
        which holds its alignments' paths, sizes and modification times,
        their indexes', its aggregate and the reference, in channel
        order; and every window's contig, start and end, in row order. A
        change to any of them files a new store. Made at the first call
        and kept, so a copy of the reader, a worker's among them, answers
        it without the alignments.

        :returns: The key, as a hex `str`.
        :raises: whatever `quadrat.managed.alignments_key` raises.
        """

        if self._key is None:
            self._key = self._made_key()
        return self._key

    def _made_key(self):
        """The key `key` answers, made from the alignments' files."""

        digest = hashlib.sha256()
        digest.update(_KEY_DOMAIN)
        digest.update(version("quadrat").encode())
        digest.update(str(_STORE_VERSION).encode())
        for channel in self.channels:
            digest.update(alignments_key(channel, self.sequences).encode())
        for code in self._codes.tolist():
            digest.update(self._names[code].encode() + b"\x00")
        digest.update(self._starts.astype("<i8").tobytes())
        digest.update(self._ends.astype("<i8").tobytes())
        return digest.hexdigest()

    def read(self, indices):
        """Return each window's sites and totals over its whole width, in one read.

        :param indices: The windows, as row numbers, each as
            `quadrat.cache.require_index` takes one.
        :returns: A `list`, one entry per window in the order given, of
            ``((pos, val, chan), totals)``: each position holding
            anything, as its offset from the window's start, its value
            and its channel, at the widths
            `quadrat.cache.WindowSignalCache` holds them; and each
            channel's total over the window, ``float64``, as
            `quadrat.cache.rows_window_totals` totals it.
        :raises ValueError: for a record a ``"span"`` channel without
            ``spliced`` refuses, as `quadrat.pileup_alignments` refuses
            it, whose start lies in any of the windows' regions.
        :raises TypeError: as `quadrat.cache.require_index` raises.
        :raises IndexError: as `quadrat.cache.require_index` raises.
        """

        rows = _rows(indices, self.n_windows)
        if not len(rows):
            return []
        unique = numpy.unique(rows)
        totals = numpy.zeros((len(unique), self.n_channels), dtype=numpy.float64)
        place = {row: at for at, row in enumerate(unique.tolist())}
        # An empty part first, so a read of windows holding nothing
        # concatenates to empty arrays of the right types.
        parts = [
            (
                numpy.zeros(0, dtype=numpy.int64),
                *(numpy.zeros(0, dtype=dtype) for _, dtype in _SITE_COLUMNS),
            )
        ]
        for batch in self._batches(unique):
            parts.extend(self._read(batch, totals, place))
        index, pos, val, chan = (numpy.concatenate(c) for c in zip(*parts))
        order = numpy.argsort(index, kind="stable")
        index, pos, val, chan = index[order], pos[order], val[order], chan[order]
        lows = numpy.searchsorted(index, unique, side="left").tolist()
        highs = numpy.searchsorted(index, unique, side="right").tolist()
        found = {
            row: ((pos[lo:hi], val[lo:hi], chan[lo:hi]), totals[place[row]])
            for row, lo, hi in zip(unique.tolist(), lows, highs)
        }
        return [found[row] for row in rows.tolist()]

    def reaches(self):
        """Return how far below and above a window each channel's records can start, per contig.

        Read by one pass over each channel's alignments at the first
        call, which a first read makes, and kept, as the class states; a caller that
        will copy the reader to processes that each read calls it first,
        so the copies inherit it.

        :returns: A `tuple`, one `dict` per channel, from each contig of
            this reader's windows to ``(below, above)``: a window
            ``[start, end)`` reads the records starting in ``[start -
            below, end + above)``. ``above`` is the shifts plus, for
            midpoints, the template-length ceiling, plus one; ``below``
            is ``above`` plus the longest reference a record the channel
            counts spans there.
        """

        if self._reach is None:
            self._reach = self._scanned_reaches()
        return self._reach

    def _scanned_reaches(self):
        """The reaches `reaches` keeps, by one pass over each alignment."""

        reaches = []
        with exclusive_pileup(blocking=True):
            for channel in self.channels:
                aggregate = channel.aggregate
                longest = {}
                tables = register_alignments(list(channel.paths))
                try:
                    for table in tables:
                        frame = (
                            engine()
                            .sql(
                                'SELECT b.chrom AS chrom, MAX(CAST(b."end" AS BIGINT) '
                                "- CAST(b.start AS BIGINT)) AS span FROM {} AS b "
                                "WHERE {} GROUP BY b.chrom".format(
                                    table, " AND ".join(record_filters(aggregate))
                                )
                            )
                            .collect()
                        )
                        for chrom, span in frame.iter_rows():
                            if span is not None:
                                longest[chrom] = max(longest.get(chrom, 0), int(span))
                finally:
                    deregister_alignments(tables)
                shifts = abs(aggregate.start_shift) + abs(aggregate.end_shift)
                ceiling = (
                    aggregate.max_template_length
                    if aggregate.position == "midpoint"
                    else 0
                )
                above = shifts + ceiling + 1
                reaches.append(
                    {
                        chrom: (longest.get(chrom, 0) + above, above)
                        for chrom in self._names
                    }
                )
        return tuple(reaches)

    def _span(self, row, reach):
        """Window ``row``'s region of record starts under one channel's reach."""

        chrom = self._names[self._codes[row]]
        below, above = reach[chrom]
        return chrom, int(self._starts[row]) - below, int(self._ends[row]) + above

    def _batches(self, rows):
        """Split ``rows`` so no channel's query in a batch reads more than its share of regions.

        A channel's share is `_REGIONS_PER_QUERY` across its tables,
        each of which reads every region of the batch. A region split
        between two batches is read by each, which costs a read and
        changes nothing a window answers.
        """

        rows = rows[numpy.lexsort((self._starts[rows], self._codes[rows]))]
        shares = [
            max(1, _REGIONS_PER_QUERY // len(channel.paths)) for channel in self.channels
        ]
        batches, batch = [], []
        last = [None] * len(self.channels)
        counts = [0] * len(self.channels)
        for row in rows.tolist():
            spans = [self._span(row, reach) for reach in self.reaches()]
            opens = [
                previous is None or previous[0] != chrom or lo > previous[1]
                for previous, (chrom, lo, _) in zip(last, spans)
            ]
            if batch and any(
                opened and count == share
                for opened, count, share in zip(opens, counts, shares)
            ):
                batches.append(batch)
                batch = []
                last = [None] * len(self.channels)
                counts = [0] * len(self.channels)
                opens = [True] * len(self.channels)
            for channel, (chrom, _, hi) in enumerate(spans):
                if opens[channel]:
                    last[channel] = [chrom, hi]
                    counts[channel] += 1
                else:
                    last[channel][1] = max(last[channel][1], hi)
            batch.append(row)
        if batch:
            batches.append(batch)
        return [numpy.asarray(batch, dtype=numpy.int64) for batch in batches]

    def _read(self, rows, totals, place):
        """Pile every channel up over the regions of ``rows``; answer their sites, fill their totals.

        Answers a `list` of ``(index, pos, val, chan)`` arrays, the
        window's row in ``index``, and sets each window's per-channel
        totals in ``totals`` at the row ``place`` names for it.
        """

        piled = _pile_up_regions(
            self.channels,
            self._contigs,
            self._lengths,
            [
                _merged([self._span(row, reach) for row in rows.tolist()])
                for reach in self.reaches()
            ],
        )
        codes = self._codes[rows]
        parts = []
        channel = 0
        for source, strands in zip(self.channels, piled):
            aggregate = source.aggregate
            for by_contig in strands:
                for code in numpy.unique(codes).tolist():
                    read = by_contig.get(self._names[code])
                    if read is None:
                        continue
                    on = rows[codes == code]
                    totals[[place[row] for row in on.tolist()], channel] = (
                        rows_window_totals(
                            read,
                            aggregate.signal,
                            aggregate.scale_factor,
                            self._starts[on],
                            self._ends[on],
                        )
                    )
                    if aggregate.signal == COUNTS:
                        sites = count_sites(read, on, self._starts, self._ends, channel)
                    else:
                        sites = coverage_sites(
                            read,
                            aggregate.scale_factor,
                            on,
                            self._starts,
                            self._ends,
                            channel,
                        )
                    index, pos, val, chan = sites
                    parts.append((index.astype(numpy.int64), pos, val, chan))
                channel += 1
        return parts


class FilledWindows(_TotallingReader):
    """Signal for a fixed set of windows, piled up once per window and kept.

    The first read of a window reads it whole from its
    `AlignmentWindows`, and keeps its totals and the positions that hold
    anything as a record in a store on disk; every later read of it, at
    any jitter and either orientation, is served from the record as
    `quadrat.cache.WindowSignalCache` serves its own, so it answers
    what `AlignmentWindows` answers, byte for byte. A read of several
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

    :param reader: The `AlignmentWindows` the store's rows are read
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
        `AlignmentWindows.key`, so a store is found again by a reader of
        the same windows and channels and by no other. A staging
        sibling of the same key older than an hour, which only a killed
        process leaves, is removed when the store is made.

        :param reader: The `AlignmentWindows` the store is filled from.
        :param directory: Where stores are kept, as a `str`. Created if
            absent.
        :returns: A `FilledWindows` over every window ``reader`` reads.
        :raises ValueError: if the store found under the key records
            another key or count of windows or channels, which only a
            collision of keys or a store written by hand can make.
        :raises OSError: if the store is absent and cannot be made.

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

        As `AlignmentWindows.read` answers and refuses.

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


def require_alignment_channels(channels, label="channels"):
    """Return channels a per-window read can read, as a `tuple`, refusing any it cannot.

    Every check needs nothing but the channels and their files' first
    bytes, so a caller can make them for every channel it has before
    reading any of them.

    :param channels: The channels, as a `list` or `tuple` of
        `quadrat.managed.Alignments`, in channel order.
    :param label: What the channels are, for the messages, e.g.,
        ``"signals"``.
    :returns: ``channels`` as a `tuple`.
    :raises TypeError: if a channel is not a `quadrat.managed.Alignments`.
    :raises ValueError: if a channel's aggregate counts midpoints with
        no ``max_template_length``, so nothing bounds how far from a
        window a fragment's record can sit; or if an alignment's header
        cannot be read as a BAM's, which a read by region needs, to
        know the contigs it may ask for.
    :raises FileNotFoundError: if an alignment does not exist, or has
        no index, which a read by region needs.

    .. rubric:: Implementation notes

    The midpoint refusal is what makes a read exact: a fragment's
    midpoint can sit as far from its record as the fragment is long.
    """

    channels = tuple(channels)
    for channel in channels:
        if not isinstance(channel, Alignments):
            raise TypeError(
                "A per-window read reads every channel from alignments, and {} "
                "holds a {}; give every channel as an Alignments, or read tracks "
                "with alignment_mode 'pileup'.".format(label, type(channel).__name__)
            )
        aggregate = channel.aggregate
        if aggregate.position == "midpoint" and aggregate.max_template_length is None:
            raise ValueError(
                "Reading midpoints per window needs Aggregate.max_template_length, "
                "which bounds how far from a window a fragment's record can sit; "
                "{} in {} gives none. Set it, e.g., to the longest fragment you "
                "mean to count.".format(channel, label)
            )
        for path in channel.paths:
            if not os.path.exists(path):
                raise FileNotFoundError("No alignment at {!r}.".format(path))
            if bam_index_path(path) is None:
                raise FileNotFoundError(
                    "Reading alignments per window reads each by region, which "
                    "needs an index, and {!r} has none; index it, e.g., with "
                    "samtools index.".format(path)
                )
            if bam_contigs(path) is None:
                raise ValueError(
                    "Reading alignments per window reads each by region, which "
                    "needs a BAM whose header names its contigs, and {!r}'s "
                    "header cannot be read as one.".format(path)
                )
    return channels


def group_totals(totals, channel_group_sizes):
    """Return per-channel totals pooled into groups, as the loader's filters weigh them.

    Each group's channels are added in channel order in ``float64`` and
    the result answered as ``float32``, as
    `quadrat.cache.window_group_sums` answers it.

    :param totals: A ``float64`` array of shape ``(windows, channels)``,
        as the readers' ``read`` answers them.
    :param channel_group_sizes: How many consecutive channels each
        group pools, in group order, summing to the channel count.
    :returns: A `torch.Tensor` of shape ``(windows,
        len(channel_group_sizes))`` and dtype ``float32``.
    :raises ValueError: as `quadrat.cache.channel_groups` raises.
    """

    torch = import_on_first_use("torch")
    group_of = channel_groups(channel_group_sizes, totals.shape[1])
    pooled = numpy.zeros((len(totals), len(channel_group_sizes)), dtype=numpy.float64)
    for channel, group in enumerate(group_of):
        pooled[:, group] += totals[:, channel]
    return torch.from_numpy(pooled.astype(numpy.float32))


def _pile_up_regions(channels, contigs, lengths, regions):
    """Pile each channel up over its regions alone, as a genome-wide pileup would there.

    The narrow seam a per-region reader of alignments goes through, and
    the shape it answers in: for each channel, for each of
    its rows (``+`` then ``-`` where stranded), the rows it holds per
    contig as ``(positions, values)``, ascending, as
    `quadrat.stores.chrom_track` answers a track's, counts scaled and
    coverage deltas unscaled. One query per channel, through
    `quadrat.pileup.sql.pileup_sql` given ``regions``, with the
    alignments and the contig sizes registered for this call alone,
    waiting for the process's pileup slot.

    :param channels: The `quadrat.managed.Alignments`, in channel order.
    :param contigs: For each channel, for each of its paths, the
        contigs its header names.
    :param lengths: The reference's contig lengths, ``{chrom: length}``.
    :param regions: For each channel, its merged ``(chrom, lo, hi)``
        regions of record starts, as `_merged` answers them.
    :returns: A `list`, per channel, of a `list`, per row, of a `dict`
        from contig to ``(positions, values)``.
    :raises ValueError: for a record an unspliced ``"span"`` refuses.
    """

    polars = import_on_first_use("polars")
    paths = [path for channel in channels for path in channel.paths]
    frames = []
    with (
        exclusive_pileup(blocking=True),
        registered_frames({SIZES_TABLE: chrom_sizes_frame(lengths)}) as pb,
    ):
        tables = register_alignments(paths)
        try:
            at = 0
            for channel, held, spans in zip(channels, contigs, regions):
                own = tables[at : at + len(channel.paths)]
                at += len(channel.paths)
                sql = pileup_sql(
                    own,
                    channel.aggregate,
                    regions={
                        table: [span for span in spans if span[0] in names]
                        for table, names in zip(own, held)
                    },
                )
                frames.append(None if sql is None else pb.sql(sql).collect())
        finally:
            deregister_alignments(tables)
    piled = []
    for channel, frame in zip(channels, frames):
        if frame is None:
            piled.append([{} for _ in range(channel.n_channels)])
            continue
        skipped = skipped_records(frame)
        if skipped is not None:
            raise skipped_reference_error(
                *skipped, "no window of {} was read".format(channel)
            )
        piled.append(
            [
                {
                    chrom: (
                        rows["pos"].cast(polars.Int64).to_numpy(),
                        rows["value"].cast(polars.Float64).to_numpy(),
                    )
                    for (chrom,), rows in part.partition_by(
                        "chrom", as_dict=True, maintain_order=True
                    ).items()
                }
                for part in strand_slices(frame, channel.aggregate.unstranded)
            ]
        )
    return piled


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


def _merged(regions):
    """Merge ``(chrom, lo, hi)`` regions that meet, clipped at zero, answered sorted."""

    merged = []
    for chrom, lo, hi in sorted(regions):
        lo = max(0, lo)
        if merged and merged[-1][0] == chrom and lo <= merged[-1][2]:
            merged[-1][2] = max(merged[-1][2], hi)
        else:
            merged.append([chrom, lo, hi])
    return [tuple(region) for region in merged]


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
