"""Signal sources: what every channel is read through.

Provides `SignalSource`, the interface a channel's storage answers a
set of windows through; `TrackSource` and `BigWigSource`, the sources
of a Parquet track and of a bigWig; `SourceStack`, several sources read
as one; `TrackStore`, the dense reader of windows by coordinate over
sources; `as_source`, which reads a path or a frame as the built-in
source for it; `track_list` and `as_sources`, which take a
one-per-channel argument and read it as sources;
`rows_answer`, `coverage_sites`, `count_sites` and
`rows_window_totals`, the sites and totals a contig's rows put in its
windows, which a source of rows answers with; `site_order`, the order
repeated sites are added in; `leaves` and `framed_key`, the sources a
stack holds and the form their keys are folded in; `by_contig`, the split of a read's windows by contig; and
`path_key` and `file_stamp`, what a key holds for a track and for a
file it does not hash.

The source of alignments is `quadrat.managed.Alignments`.

Nothing here needs the ``pileup`` extra. Everything here is
package-internal, as the loader that takes sources is: no name carries
a ``# public`` marker and none is re-exported from `quadrat`. A
caller's own `SignalSource` is supported all the same, with the
interface its docstring states, but that interface may change until it
is published with the loader.
"""

import collections.abc
import json
import os
import sys

import numpy

from quadrat._engine import fspath_or_none, import_on_first_use
from quadrat.stores import (
    ProcessLocalHandles,
    bigwig_windows,
    chrom_plan,
    chrom_track,
    coverage_levels,
    coverage_runs,
)
from quadrat.tables import (
    BIGWIG,
    COUNTS,
    COVERAGE_DELTAS,
    ROW_GROUP_SIZE,
    TRACK_SUFFIX,
    read_manifest,
    track_contigs,
    track_signal,
)

#: The widths a site is answered at: the window it is in, its offset
#: from the window's start, its value and its channel, the last three
#: being the widths `quadrat.cache.WindowSignalCache` holds them at.
SITE_DTYPES = (numpy.int64, numpy.int32, numpy.float32, numpy.int16)

#: The most windows on one contig a `TrackSource` reads each by a scan
#: of its own rows; more are read from one scan of the contig.
FILTERED_READS = 256

#: The most rows `rows_window_totals` gathers at once for a channel of
#: counts, over the windows it totals together: 32 MiB of ``float64``
#: weights and about twice that of ``int64`` indices.
_TOTALS_ROWS = 1 << 22


#: The refusal of something that is no channel, by `as_source` and by
#: the built-in sources alike.
_NO_SOURCE = (
    "{} reads a channel: a signal source, a "
    + TRACK_SUFFIX
    + " directory, a single Parquet file, a bigWig, or an in-memory polars "
    "frame with chrom, pos and value columns. Got {}."
)


class SignalSource(ProcessLocalHandles):
    """Answer the signal one or more channels hold inside a set of windows.

    The interface every channel is read through, whatever stores it: a
    Parquet track, a bigWig, alignments piled up as they are asked for,
    or a caller's own. A source is built by the caller with whatever
    arguments apply to it, and everything above it, i.e., the window
    cache's build, the totals the filters weigh and the per-draw
    readers, asks it one question, `read`, and learns nothing of what
    is behind the answer.

    **What a subclass answers.** ``n_channels`` and `read` are required.
    The rest have defaults: `sites` and `totals`, for a source that can
    answer one without the cost of the other; `prepare`, for one that needs the
    reference or has work to do before its first read; `contigs` and
    `key`, for one that can name the contigs it holds and state what
    decides its values; and the two class attributes below.

    **Sites and totals.** A window ``[start, end)`` on a contig holds
    *sites*: one per base and channel holding anything, as the base's
    offset from ``start``, the value there (a count, or the coverage
    at that base) and the channel, counted from ``0`` within this
    source. Sites are answered as parts, each a tuple ``(index, pos,
    val, chan)`` of equally long arrays at `SITE_DTYPES`, ``index``
    being the window's place in the request. A window's sites may be
    split among parts and come in any order; two on one base of one
    channel are added by whatever reads them, in one order whatever
    order they came in, `site_order`'s. A base holding zero need not
    be a site, and a site whose value is zero reads as the zero it
    holds. A window's *total* per channel is what the filters
    weigh, as ``float64``; where it is not the plain sum of the
    window's site values, e.g., where the stored values are wider than
    ``float32``, it is the source's to say what it is, and it must be
    the same number however the window is asked for.

    **Determinism.** A window's answer must not depend on which other
    windows are read with it, on ``threads``, or on the process that
    reads it: the same window is read whole for a cache, alone at a
    draw, and by any worker, and the batches agree only if the answers
    do.

    **Processes and what a source may keep.** A source is a value: it
    is copied into every loader worker, pickled under ``spawn`` and
    ``forkserver``, and has no teardown. Anything it opens (a file, a
    reader, a scan plan) it keeps in the mapping `_handles` answers,
    which is emptied in a new process and dropped by a pickle, so each
    process opens its own on its first read; `release` drops this
    process's, and a source must be able to open them again. Anything
    else it learns at a read and keeps in an ordinary attribute travels
    with a later copy, so what a first read learns in the calling
    process is learnt once. `quadrat.loader.build_training_loader`
    reads the totals of the signals' windows in the calling process
    before its workers start, but for windows its window cache already
    holds, which it reads no source for; and it reads one control window
    there, so each worker copies what a control source's first read
    teaches rather than learning it again.

    A window cache may be filled from a source on several threads at
    once, each reading other windows, where the source sets
    ``concurrent``. The threads share one copy of the source, so such
    a source guards whatever it keeps between reads.

    .. rubric:: Implementation notes

    A source answers sites rather than rows or dense arrays because
    sites are what a window holds whatever its storage: a table of
    counts has a row per position, a table of coverage a row per
    change, a bigWig a run per interval, and only the source knows how
    to turn its own into the bases of a window. `count_sites`,
    `coverage_sites` and `rows_window_totals` do that for rows.
    """

    #: Whether `read`, `sites` and `totals` may be called on several
    #: threads at once, each over other windows, as a build of a window
    #: cache calls them for up to eight such sources at a time, allowing
    #: each read the memory `quadrat.cache.group_track` states for one.
    #: It also places the source's channels in the order a group's
    #: totals are added in, as `quadrat.cache.pooled_totals` states.
    concurrent = False

    #: Whether no two sites of one window share a base and a channel,
    #: which spares every reader the ordering `site_order` gives them.
    #: It is trusted: a source that sets it and repeats a site has the
    #: repeats added in whatever order they came, or one of them kept.
    distinct = False

    @property
    def n_channels(self):
        """Return how many channels the source answers, which never changes."""

        raise NotImplementedError

    def prepare(self, sequences, *, verbose=False):
        """Return the source that reads against a reference, doing whatever must precede a read.

        `quadrat.loader.build_training_loader` calls it once for every
        source it is given, in the calling process, after every refusal
        that needs nothing read and before any `read`; what it reads
        from then on is the source answered here, which has the same
        ``n_channels``. Nothing else calls it: every other reader of
        sources takes them prepared. The default answers the source
        itself; a source that holds other sources prepares each, as
        `SourceStack` does.

        :param sequences: The reference the windows are on, as the
            loader was given it: a `str`, `bytes` or `os.PathLike`.
        :param verbose: Whether to print progress.
        :returns: A `SignalSource`.
        """

        return self

    def contigs(self):
        """Return the contigs the source holds signal on, or ``None`` where it cannot say.

        A `set` of names lets a loader refuse a set of sources none of
        which names any contig its windows are on, as
        `quadrat.loci.require_track_contigs` does. ``None``, the
        default, is never refused.
        """

        return None

    def key(self):
        """Return text that changes whenever what the source answers may have.

        What a persisted cache of this source's windows is keyed by, as
        `quadrat.dynamic.SourceWindows.key` folds it in, beside the
        windows and nothing else of the source. So it must also tell
        this source from every other a caller may give, of any class:
        two sources answering one key share a store. Keys are folded
        in as `framed_key` frames them, so one source's key never runs
        into the next's. The default refuses, so a cache of a source
        that states no key is never persisted.

        :returns: The key, as a `str`.
        :raises TypeError: if the source has no key.
        """

        raise TypeError(
            "{} states no key, so nothing read from it can be kept under one "
            "and found again: pass cache_dir=False, which keeps the window "
            "cache for this process alone, or define its key().".format(
                type(self).__name__
            )
        )

    def read(self, chroms, starts, ends, *, threads=1):
        """Return the sites and the totals of every window asked for.

        :param chroms: Each window's contig, as an array of `str`.
        :param starts: Each window's first base, as an ``int64`` array.
            May be negative; a base before the contig's first holds
            nothing.
        :param ends: Each window's end, one past its last base,
            likewise. A window that ends at or before its start holds
            nothing.
        :param threads: How many threads the read may use; a source
            with no use for them ignores it.
        :returns: ``(parts, totals)``: a `list` of site parts, as the
            class states them, and a ``float64`` array of shape
            ``(len(starts), n_channels)``. A contig the source does not
            hold answers no site and zero totals.
        """

        raise NotImplementedError

    def sites(self, chroms, starts, ends, *, threads=1):
        """Return the site parts `read` answers for the same windows, alone.

        What a build of a window cache asks for, of windows and
        ``threads`` as `read` takes them. The default reads the totals
        too and drops them; a source that can spare them overrides it,
        to the same sites.

        :returns: The `list` of parts `read` answers first.
        """

        return self.read(chroms, starts, ends, threads=threads)[0]

    def totals(self, chroms, starts, ends, *, threads=1):
        """Return the totals `read` answers for the same windows, alone.

        What the filters ask for, of windows and ``threads`` as `read`
        takes them. The default reads the sites and drops them; a
        source that can total a window more cheaply overrides it, to
        the same bits.

        :returns: The ``float64`` array `read` answers second.
        """

        return self.read(chroms, starts, ends, threads=threads)[1]

    def release(self):
        """Drop what this process has opened for the source; a later read opens it again."""

        object.__setattr__(self, "_local", None)


class TrackSource(SignalSource):
    """Read one channel from a Parquet track, of counts or of coverage deltas.

    The track's own record says which, as `quadrat.read_manifest`
    states; the source takes nothing but the track. A channel of counts
    holds a site per recorded position inside a window, and totals as
    the values of those rows added in position order. A channel of
    coverage deltas holds a site per base whose coverage is not zero,
    the coverage as `quadrat.stores.coverage_levels` sums it, and
    totals as the area under it. A position recorded twice is two
    sites, so every reader adds them.

    Up to `FILTERED_READS` windows on a contig are read by filtered
    scans of their own rows, windows whose rows meet sharing one, which
    is what a draw costs: about a row group a window. More are read from one scan of the contig, which is what a
    build of a window cache costs. Either answers the same bytes.

    On a channel of coverage deltas a window's first base depends on
    every delta before it, so the first read of a few windows on a
    contig, in each process, reads that contig's ``pos`` and ``value``
    columns once and keeps a checkpoint every
    `quadrat.tables.ROW_GROUP_SIZE` rows, 16 bytes each: the running
    total there, from which a window is read forwards. The checkpoints
    are kept with the source, so a copy made after that read, a loader
    worker's among them, has them already.

    :param track: A track directory or a single Parquet file, as a
        `str`, `bytes` or `os.PathLike`, verified complete here as
        `quadrat.require_complete` verifies it; or a `polars.DataFrame`
        or `polars.LazyFrame` carrying ``chrom``, ``pos`` and
        ``value``, read as counts and taken as given.
    :raises TypeError: if ``track`` is none of those.
    :raises FileNotFoundError: if ``track`` is a path at which nothing
        exists.
    :raises ValueError: if ``track`` does not verify complete, or is a
        bigWig, which `BigWigSource` reads.
    :raises OSError: as `quadrat.require_complete` raises it.

    .. rubric:: Implementation notes

    A checkpoint is the running sum itself, taken from one pass over
    the contig's deltas in position order, rather than a sum of the
    rows below it taken some other way: a window read forwards from it
    then steps through the very additions a read of the whole contig
    makes, so the two agree to the bit for any deltas, not only whole
    ones.
    """

    def __init__(self, track):
        polars = import_on_first_use("polars")
        path = fspath_or_none(track)
        self.path = path
        self._frame = None
        self._local = None
        self._marks = {}
        if path is not None:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "{} is not a track; there is no such file or directory.".format(path)
                )
            self.signal, self.scale = track_signal(path)
            if self.signal == BIGWIG:
                raise ValueError(
                    "{} is a bigWig, which BigWigSource reads; as_source tells "
                    "the two apart.".format(path)
                )
        elif isinstance(track, polars.LazyFrame):
            self._frame, self.signal, self.scale = track, COUNTS, None
        elif isinstance(track, polars.DataFrame):
            self._frame, self.signal, self.scale = track.lazy(), COUNTS, None
        else:
            raise TypeError(_NO_SOURCE.format("TrackSource", type(track).__name__))

    def __repr__(self):
        return "TrackSource({})".format(
            "<in-memory frame>" if self.path is None else repr(self.path)
        )

    @property
    def n_channels(self):
        """Return ``1``: a track is one channel."""

        return 1

    @property
    def distinct(self):
        """Whether no two sites share a base: true of coverage, which is per base."""

        return self.signal == COVERAGE_DELTAS

    def contigs(self):
        """Return the contigs the track holds, as `quadrat.track_contigs` answers them."""

        return track_contigs(self._frame if self.path is None else self.path)

    def key(self):
        """Return the track's key: its path, its record and a stat of each of its files.

        A track directory is keyed by its absolute path, its record and
        the name, size and modification time of every Parquet file in
        it; a single file by its absolute path, size and modification
        time, not by its bytes, for the reason
        `quadrat.managed.alignments_key` gives for an alignment.

        :raises TypeError: for a frame held in memory, which has no
            key.
        """

        if self.path is None:
            raise TypeError(
                "a track held in memory has no key, so nothing read from it "
                "can be kept under one and found again; pass cache_dir=False "
                "to build without an entry."
            )
        return path_key(self.path)

    def read(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites and totals, as the class states them."""

        return self._read(chroms, starts, ends, True, True)

    def sites(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites, totalling nothing."""

        return self._read(chroms, starts, ends, True, False)[0]

    def totals(self, chroms, starts, ends, *, threads=1):
        """Return the windows' totals from their rows, building no site."""

        return self._read(chroms, starts, ends, False, True)[1]

    def _read(self, chroms, starts, ends, sites, total):
        """``(parts, totals)`` as `read` answers them: the parts empty unless ``sites``, the totals zero unless ``total``."""

        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        totals = numpy.zeros((len(starts), 1), dtype=numpy.float64)
        parts = []
        for chrom, rows in by_contig(chroms):
            plan = self._plan(chrom)
            if plan is None:
                continue
            for on, read, before in self._rows(plan, chrom, rows, starts, ends):
                rows_answer(
                    read,
                    self.signal,
                    self.scale,
                    on,
                    starts,
                    ends,
                    0,
                    parts if sites else None,
                    totals if total else None,
                    before=before,
                )
        return parts, totals

    def _rows(self, plan, chrom, rows, starts, ends):
        """Yield ``(windows, rows read, coverage before them)`` covering ``rows`` on one contig.

        One entry holding the whole contig where there are more than
        `FILTERED_READS` windows; otherwise one per run of windows whose
        rows meet, read by a filter on position.
        """

        polars = import_on_first_use("polars")
        if len(rows) > FILTERED_READS:
            read = chrom_track(plan)
            if read is not None:
                if self.signal == COVERAGE_DELTAS and chrom not in self._marks:
                    # The contig is in hand, so its checkpoints are
                    # taken here and a later copy of the source reads
                    # a few windows without reading it whole again.
                    self._marks[chrom] = _checkpoints(*read)
                yield rows, read, 0.0
            return
        rows = rows[ends[rows] > starts[rows]]
        if not len(rows):
            return
        lows = starts[rows]
        befores = numpy.zeros(len(rows), dtype=numpy.float64)
        if self.signal == COVERAGE_DELTAS:
            checkpoints = self._checkpoints(plan, chrom)
            if checkpoints is None:
                return
            marks, sums = checkpoints
            mark = numpy.searchsorted(marks, lows, side="right") - 1
            held = mark >= 0
            # Read from the checkpoint at or before the window, or from
            # the contig's first row where there is none.
            lows = numpy.where(held, marks[numpy.maximum(mark, 0)], lows)
            befores = numpy.where(held, sums[numpy.maximum(mark, 0)], 0.0)
        order = numpy.argsort(lows, kind="stable")
        rows, lows, befores = rows[order], lows[order], befores[order]
        highs = numpy.maximum.accumulate(ends[rows])
        opens = numpy.concatenate(([True], lows[1:] > highs[:-1]))
        edges = numpy.flatnonzero(numpy.concatenate((opens, [True])))
        for first, last in zip(edges[:-1].tolist(), edges[1:].tolist()):
            read = chrom_track(
                plan.filter(
                    (polars.col("pos") >= int(lows[first]))
                    & (polars.col("pos") < int(highs[last - 1]))
                )
            )
            if read is not None:
                yield rows[first:last], read, float(befores[first])

    def _plan(self, chrom):
        """This process's scan of one contig's ``pos`` and ``value``, or ``None`` where it has none."""

        plans = self._handles().setdefault("plans", {})
        chrom = str(chrom)
        if chrom not in plans:
            if self.path is None:
                polars = import_on_first_use("polars")
                plans[chrom] = self._frame.filter(polars.col("chrom") == chrom).select(
                    "pos", "value"
                )
            else:
                plans[chrom] = chrom_plan(self.path, chrom)
        return plans[chrom]

    def _checkpoints(self, plan, chrom):
        """The coverage checkpoints for one contig, or ``None`` where it has no rows.

        ``(marks, sums)``: every `quadrat.tables.ROW_GROUP_SIZE`-th
        row's position, once each, and the unscaled running sum of the
        contig's deltas below it, as the class notes state it. Kept in
        an ordinary attribute, so a copy of the source carries them.
        """

        chrom = str(chrom)
        if chrom not in self._marks:
            read = chrom_track(plan)
            self._marks[chrom] = None if read is None else _checkpoints(*read)
        return self._marks[chrom]


class BigWigSource(SignalSource):
    """Read one channel from a bigWig, through figwig.

    A bigWig is already processed, so the source takes nothing but the
    file: its values mean what its writer made them. A site is every
    base of a window whose ``float32`` value is not all zero bits, read
    as `quadrat.stores.bigwig_windows` reads it, so a ``-0.0`` is a
    site; a total is the window's per-base values, as read there,
    added in ``float64``, so a NaN counts as zero.

    The file's index is walked and checked when the source is made, as
    `quadrat.require_complete` checks it, so a bigWig figwig would
    refuse is refused here and not at a read. The figwig reader is made
    at each process's first read and keeps the file's data index from
    then on, 32 bytes a data block, until `release`.

    :param path: The bigWig, as a `str`, `bytes` or `os.PathLike`.
    :raises TypeError: if ``path`` is not a path.
    :raises FileNotFoundError: if nothing exists at ``path``.
    :raises ValueError: if the file is not a bigWig, or its header,
        chromosome tree or data index cannot be read.
    :raises OSError: if the file cannot be read.
    """

    concurrent = True
    distinct = True

    def __init__(self, path):
        converted = fspath_or_none(path)
        if converted is None:
            raise TypeError(_NO_SOURCE.format("BigWigSource", type(path).__name__))
        if not os.path.exists(converted):
            raise FileNotFoundError(
                "{} is not a track; there is no such file or directory.".format(
                    converted
                )
            )
        if track_signal(converted)[0] != BIGWIG:
            raise ValueError(
                "{} is not a bigWig; TrackSource reads a table, and as_source "
                "tells the two apart.".format(converted)
            )
        self.path = converted
        self._local = None
        # The walk that checks the index, made once, here; a bigWig
        # holding no interval has no data index for figwig to read.
        self._names = frozenset(track_contigs(converted))

    def __repr__(self):
        return "BigWigSource({!r})".format(self.path)

    @property
    def n_channels(self):
        """Return ``1``: a bigWig is one channel."""

        return 1

    def contigs(self):
        """Return the contigs the bigWig's data index holds a block on."""

        return set(self._names)

    def key(self):
        """Return the bigWig's key: its absolute path, size and modification time."""

        return path_key(self.path)

    def read(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites and totals, as the class states them.

        :raises ValueError: if figwig cannot read a data block a window
            overlaps, naming the file.

        .. rubric:: Implementation notes

        A chunk's sites are found as flat positions, one ``int64`` a
        site, and turned into the window in place, so beside the chunk
        the transient is that array, the offset taken from it, and the
        narrowed columns, about 26 bytes a site. The chunk is released
        as soon as its sites are taken, so the next is not read beside
        it.
        """

        return self._read(chroms, starts, ends, threads, True, True)

    def sites(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites, totalling nothing."""

        return self._read(chroms, starts, ends, threads, True, False)[0]

    def totals(self, chroms, starts, ends, *, threads=1):
        """Return the windows' totals, each chunk released as soon as it is summed."""

        return self._read(chroms, starts, ends, threads, False, True)[1]

    def _read(self, chroms, starts, ends, threads, sites, total):
        """``(parts, totals)`` as `read` answers them: the parts empty unless ``sites``, the totals zero unless ``total``."""

        index_dtype, offset_dtype, value_dtype, chan_dtype = SITE_DTYPES
        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        totals = numpy.zeros((len(starts), 1), dtype=numpy.float64)
        parts = []
        for chrom, rows in by_contig(chroms):
            for chunk, values in bigwig_windows(
                self._reader(), chrom, rows, starts, ends, threads
            ):
                if total:
                    totals[chunk, 0] = values.sum(axis=1, dtype=numpy.float64)
                if not sites:
                    del values
                    continue
                width = values.shape[1]
                flat = numpy.flatnonzero(values.view(numpy.uint32))
                value = values.reshape(-1)[flat].astype(value_dtype, copy=False)
                del values
                if not len(flat):
                    continue
                offset = (flat % width).astype(offset_dtype)
                flat //= width
                # `mode="clip"` lets `take` write into the array it
                # reads; every position is in range by construction.
                index = chunk.astype(index_dtype, copy=False).take(
                    flat, out=flat, mode="clip"
                )
                parts.append(
                    (index, offset, value, numpy.zeros(len(flat), dtype=chan_dtype))
                )
        return parts, totals

    def _reader(self):
        """This process's `figwig.BigWigReader`, or ``None`` for a bigWig holding no data.

        Made straight from figwig, the index having been walked and
        checked when the source was made. Two threads that both find
        none each make one, and one of them is kept.
        """

        if not self._names:
            return None
        local = self._handles()
        reader = local.get("reader")
        if reader is None:
            figwig = import_on_first_use("figwig")
            reader = local.setdefault("reader", figwig.BigWigReader(self.path))
        return reader


class SourceStack(SignalSource):
    """Read several sources as one, their channels laid end to end.

    Source ``i``'s channels follow those of the sources before it, in
    the order given, which is the channel axis of everything read
    through the stack. The stack is read one source after another, and
    keeps nothing of its own.

    :param sources: The sources, in channel order, each a
        `SignalSource` or shorthand for one, read as `as_source` reads
        it.
    :raises: as `as_source` raises.
    """

    def __init__(self, sources):
        self.sources = tuple(as_source(source) for source in sources)
        self._local = None

    def __repr__(self):
        return "SourceStack({!r})".format(list(self.sources))

    @property
    def n_channels(self):
        """Return the channels of every source together."""

        return sum(source.n_channels for source in self.sources)

    @property
    def distinct(self):
        """Whether every source's sites are distinct."""

        return all(source.distinct for source in self.sources)

    def contigs(self):
        """Return the contigs any source holds, or ``None`` where any cannot say."""

        held = set()
        for source in self.sources:
            names = source.contigs()
            if names is None:
                return None
            held |= names
        return held

    def key(self):
        """Return the key of every source the stack holds, each framed, in channel order.

        The sources are the stack's `leaves`, so a stack keys as the
        sources it holds do when given one by one.

        :raises TypeError: if a source has no key.
        """

        return "".join(framed_key(source.key()) for source in leaves(self.sources))

    def members(self):
        """Return each source beside the channel its first channel is, in channel order.

        :returns: A `list` of ``(first channel, source)``.
        """

        members, first = [], 0
        for source in self.sources:
            members.append((first, source))
            first += source.n_channels
        return members

    def prepare(self, sequences, *, verbose=False):
        """Return a stack of every source prepared, in order."""

        return SourceStack(
            source.prepare(sequences, verbose=verbose) for source in self.sources
        )

    def read(self, chroms, starts, ends, *, threads=1):
        """Return every source's sites, each at its own channels, and their totals side by side."""

        parts, totals = [], []
        for first, source in self.members():
            read, total = source.read(chroms, starts, ends, threads=threads)
            parts.extend(_moved(read, first))
            totals.append(total)
        return parts, self._beside(totals, len(starts))

    def sites(self, chroms, starts, ends, *, threads=1):
        """Return every source's sites, each at its own channels."""

        parts = []
        for first, source in self.members():
            parts.extend(
                _moved(source.sites(chroms, starts, ends, threads=threads), first)
            )
        return parts

    def totals(self, chroms, starts, ends, *, threads=1):
        """Return every source's totals side by side, in channel order."""

        return self._beside(
            [
                source.totals(chroms, starts, ends, threads=threads)
                for source in self.sources
            ],
            len(starts),
        )

    def release(self):
        """Drop what this process has opened for every source."""

        for source in self.sources:
            source.release()

    def _beside(self, totals, n_windows):
        """Each source's totals as one ``float64`` array of shape ``(n_windows, n_channels)``."""

        return numpy.concatenate(
            [numpy.zeros((n_windows, 0), dtype=numpy.float64)]
            + [
                numpy.asarray(total, dtype=numpy.float64).reshape(
                    n_windows, source.n_channels
                )
                for total, source in zip(totals, self.sources)
            ],
            axis=1,
        )


class TrackStore(object):
    """Read dense signal windows by coordinate, one or more channels per source.

    Each source's channels follow those of the sources before it, so
    the order is the channel axis, and two stores built from the same
    sources in different orders are different stores.

    Every source is read as `as_source` reads it, here, so a track is
    verified complete once rather than per read. A truncated channel
    would otherwise surface as nothing at all: a contig whose file
    never landed reads as a contig with no signal, which is
    indistinguishable from one that is genuinely empty.

    A window is one `SignalSource.sites` of each source, at the cost the
    source states for a read of one window; a store keeps what its
    sources keep, in every process that reads through it.

    :param sources: One entry per source, each a `str`, `bytes` or
        `os.PathLike` naming a track directory, a single Parquet file
        or a bigWig, or a `SignalSource`. A single path is refused
        rather than treated as a one-channel set.
    :raises TypeError: if ``sources`` is itself a path, or if any
        element is neither a path nor a `SignalSource`.
    :raises ValueError: if any path does not verify complete, one
        naming nothing included; see `quadrat.require_complete`.
    :raises OSError: as `quadrat.require_complete` raises it.
    """

    def __init__(self, sources):
        if fspath_or_none(sources) is not None:
            raise TypeError(
                "TrackStore reads one track per channel: sources must be a "
                "sequence of tracks, not a single path. Pass [{!r}] for one "
                "channel.".format(sources)
            )
        self.sources = []
        for index, source in enumerate(sources):
            path = fspath_or_none(source)
            if path is None and not isinstance(source, SignalSource):
                raise TypeError(
                    "TrackStore reads tracks from disk: source {} must be a "
                    "str, bytes or os.PathLike, or a signal source, got "
                    "{}.".format(index, type(source).__name__)
                )
            if path is not None:
                # Verified first, so a path naming nothing is refused as
                # one that does not verify, as the docstring states.
                track_signal(path)
            self.sources.append(as_source(source))

    @property
    def n_channels(self):
        """Return how many channels this store reads, over all its sources."""

        return sum(source.n_channels for source in self.sources)

    def window(self, chrom, start, end):
        """Return the dense signal over ``[start, end)`` of ``chrom``, every channel.

        A track records one value per position, so a position recorded
        twice is a malformed track. Both values are added rather than
        one of them being kept, as every reader of a track in this
        package adds them, so all of them agree on a total; the reading
        that cannot silently drop signal is the right one for input
        nothing promised.

        :returns: A `torch.Tensor` of shape ``(n_channels, end -
            start)`` and dtype ``float32``, each channel holding its
            source's sites at their bases, as the source states them,
            and zero everywhere else: a channel of counts is zero at
            every position where it recorded nothing, and a channel of
            coverage wherever every span has ended. A contig absent
            from a channel reads as that channel's row of zeros rather
            than as an error, which is routine for the small unplaced
            contigs.
        :raises ValueError: if ``end`` is before ``start``, or as a
            source's read raises.
        :raises TypeError: as a source's read raises, as a
            `quadrat.managed.Alignments` that was not prepared does.

        .. rubric:: Implementation notes

        A reversed span is refused here although numpy refuses the
        negative width on its own, because numpy's refusal names
        neither this function nor the contig, in a module where every
        other refusal names both.

        A source whose sites are distinct is written by assignment, so
        a ``-0.0`` a bigWig holds reads back as it is; any other is
        added in `site_order`, which is what totals a position recorded
        more than once as every other reader totals it.
        """

        torch = import_on_first_use("torch")
        start, end = int(start), int(end)
        if end < start:
            raise ValueError(
                "TrackStore.window reads a window forwards: end must not be "
                "before start, got [{}, {}) on {!r}.".format(start, end, str(chrom))
            )
        width = end - start
        out = numpy.zeros((self.n_channels, width), dtype=numpy.float32)
        flat = out.reshape(-1)
        chroms = numpy.array([str(chrom)])
        starts = numpy.array([start], dtype=numpy.int64)
        ends = numpy.array([end], dtype=numpy.int64)
        for first, source in SourceStack(self.sources).members():
            parts = source.sites(chroms, starts, ends)
            if parts and not source.distinct:
                index, pos, val, chan = (
                    numpy.concatenate([numpy.asarray(part[at]) for part in parts])
                    for at in range(4)
                )
                order = site_order(index, pos, val, chan, width, source.n_channels)
                parts = [(index[order], pos[order], val[order], chan[order])]
            for _, pos, val, chan in parts:
                cells = (numpy.asarray(chan).astype(numpy.intp) + first) * width + pos
                if source.distinct:
                    flat[cells] = val
                else:
                    numpy.add.at(flat, cells, val)
        return torch.from_numpy(out)


def as_source(channel):
    """Return a channel as the source it is read through.

    A `SignalSource` is answered as it is. A path is shorthand for the
    built-in source of what is at it, told by its first bytes rather
    than its name: a bigWig is a `BigWigSource`, and a track directory
    or a single Parquet file a `TrackSource`. An in-memory polars frame
    is a `TrackSource` of counts.

    :param channel: A `SignalSource`; a track directory, a single
        Parquet file or a bigWig, as a `str`, `bytes` or `os.PathLike`;
        or a `polars.DataFrame` or `polars.LazyFrame` carrying
        ``chrom``, ``pos`` and ``value``.
    :returns: A `SignalSource`.
    :raises TypeError: if ``channel`` is none of those.
    :raises FileNotFoundError: if ``channel`` is a path at which nothing
        exists.
    :raises ValueError: if ``channel`` is a path that does not verify
        complete, see `quadrat.require_complete`, which refuses a
        bigWig whose header, chromosome tree or data index cannot be
        read.
    :raises OSError: as `quadrat.require_complete` raises it.
    :raises ImportError: for a bigWig, if figwig is not installed, at
        its first read.
    """

    if isinstance(channel, SignalSource):
        return channel
    path = fspath_or_none(channel)
    if path is not None:
        if os.path.isfile(path) and track_signal(path)[0] == BIGWIG:
            return BigWigSource(path)
        return TrackSource(path)
    polars = import_on_first_use("polars")
    if isinstance(channel, (polars.DataFrame, polars.LazyFrame)):
        return TrackSource(channel)
    raise TypeError(_NO_SOURCE.format("as_source", type(channel).__name__))


def track_list(caller, label, tracks):
    """Return a one-track-per-channel argument as a list, refusing a single track.

    The elements are not looked at: each is refused or read by
    `as_source` when it is opened.

    :param caller: The name of the function the tracks were given to,
        for the message.
    :param label: The name of the argument they were given as.
    :param tracks: A sequence of channels, one per entry, in channel
        order: a `list`, a `tuple`, or any other iterable that yields
        its elements in an order of its own, a generator included. It
        is walked once.
    :returns: The entries, as a `list`.
    :raises TypeError: if ``tracks`` is itself a path, i.e., a `str`,
        `bytes` or `os.PathLike`; itself a frame, polars or pandas;
        itself a `SignalSource`; or a `set`, a `frozenset` or a mapping,
        none of which states the order its tracks are in.

    .. rubric:: Implementation notes

    This is where a track argument's answer to a single item is
    decided, and it is the opposite of a locus argument's, for the
    reason `quadrat._engine.item_list` gives. Tracks are taken as any
    ordered iterable, and how many there are is the channel axis of everything
    read from them, so one track is written ``[track]``, as
    `quadrat.sources.TrackStore` also requires. It has to be refused by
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
        tracks, (polars.DataFrame, polars.LazyFrame, SignalSource)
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


def as_sources(caller, label, tracks):
    """Return a one-track-per-channel argument as a `list` of sources.

    The argument is taken as `track_list` takes it and each entry read
    as `as_source` reads it, every one before this returns, so an
    entry that is no source is refused whichever would have been read
    first.

    :raises: as `track_list` and `as_source` raise.
    """

    return [as_source(track) for track in track_list(caller, label, tracks)]


def leaves(sources):
    """Return sources with every `SourceStack` replaced by the sources it holds, in channel order.

    The channels are the same channels, so whatever is read, keyed or
    totalled over the leaves is what is over the stacks. Only a
    `SourceStack` itself is opened up: a subclass may answer otherwise
    than its sources do, and is read as it answers.

    :param sources: The sources, each a `SignalSource`.
    :returns: A `list` of `SignalSource`, none of them a `SourceStack`.
    """

    found = []
    for source in sources:
        if type(source) is SourceStack:
            found.extend(leaves(source.sources))
        else:
            found.append(source)
    return found


def framed_key(key):
    """Return a source's key with its length ahead of it, as a key of several sources folds each in.

    So ``("ab", "c")`` and ``("a", "bc")`` fold to different text, and
    no key a source states can run into its neighbour's.

    :param key: The key, as `SignalSource.key` answers it.
    :returns: ``"<length>:<key>"``.
    """

    return "{}:{}".format(len(key), key)


def by_contig(chroms):
    """Return a read's windows split by contig, as ``(contig, rows)`` pairs.

    :param chroms: Each window's contig, as anything `numpy.asarray`
        reads as an array of `str`.
    :returns: A `list` pairing each contig, as a `str`, with the
        ascending places of the windows on it, in ascending order of
        contig name; empty for no windows.

    .. rubric:: Implementation notes

    One stable ``argsort`` with the runs sliced out of it, rather than
    a scan of the whole column per distinct contig: O(windows log
    windows) where the scan is O(windows x contigs), which is the
    direction a scaffold-bearing reference goes. The sort is stable,
    so the places inside a run stay ascending.
    """

    chroms = numpy.asarray(chroms, dtype=str)
    if len(chroms) == 0:
        return []
    order = numpy.argsort(chroms, kind="stable")
    ordered = chroms[order]
    edges = numpy.flatnonzero(
        numpy.concatenate(([True], ordered[1:] != ordered[:-1], [True]))
    )
    return [
        (str(ordered[edges[index]]), order[edges[index] : edges[index + 1]])
        for index in range(len(edges) - 1)
    ]


def site_order(index, pos, val, chan, width, n_channels, ties=True):
    """Return the permutation that puts sites in the one order every reader adds them in.

    By window, then offset, then channel, then value: the order
    `quadrat.cache.group_track` keeps a window's rows in. Sites on one
    base of one channel are added in ``float32``, and three or more
    add to different bits in different orders, so every reader that
    adds them orders them this way first; a reader of a source that
    sets ``distinct`` has no repeated site to order.

    :param index: Each site's window.
    :param pos: Each site's offset.
    :param val: Each site's value.
    :param chan: Each site's channel.
    :param width: A bound above every offset, e.g., the widest window.
    :param n_channels: A bound above every channel.
    :param ties: Whether two sites may share a window, an offset and a
        channel, which leaves the value to order them. ``False``
        spares the check for them.
    :returns: An index array, as `numpy.argsort` answers one.

    .. rubric:: Implementation notes

    One stable sort over a single integer key, the window, the offset
    and the channel packed together, rather than a sort over four
    keys: over 4M sites in random order the four-key sort takes 2.6 s
    and the one-key sort 1.0 s. The value is a key only where two
    sites share the other three, so the sorted key is checked for a
    tie only where one is possible, and those sites take the four-key
    sort, as do sites whose packed key would not fit in 64 bits.
    """

    if len(index) == 0:
        return numpy.zeros(0, dtype=numpy.intp)
    if (int(numpy.max(index)) + 1) * width * n_channels >= 2**63:
        return numpy.lexsort((val, chan, pos, index))
    key = numpy.asarray(index).astype(numpy.int64)
    key *= width
    key += pos
    key *= n_channels
    key += chan
    order = numpy.argsort(key, kind="stable")
    if ties:
        key = key[order]
        if bool((key[1:] == key[:-1]).any()):
            del key, order
            return numpy.lexsort((val, chan, pos, index))
    return order


def rows_answer(
    read, signal, scale, rows, starts, ends, channel, parts, totals, *, before=0.0
):
    """Add what a contig's rows put in some of its windows to a read's answer.

    The one place a source of rows turns them into its answer, so two
    sources holding the same rows answer the same sites and the same
    totals. ``read``, ``signal``, ``scale`` and ``before`` are as
    `rows_window_totals` takes them, and ``rows`` the windows on the
    contig, indexing ``starts`` and ``ends``.

    :param channel: The channel the rows are, within the source.
    :param parts: The `list` the windows' sites are appended to as one
        part, by `count_sites` or `coverage_sites`, where they hold
        any; or ``None`` to build no site.
    :param totals: The ``float64`` array of shape ``(windows,
        channels)`` whose ``[rows, channel]`` is set, by
        `rows_window_totals`; or ``None`` to total nothing.
    """

    if totals is not None:
        totals[rows, channel] = rows_window_totals(
            read, signal, scale, starts[rows], ends[rows], before=before
        )
    if parts is None:
        return
    if signal == COUNTS:
        part = count_sites(read, rows, starts, ends, channel)
    else:
        part = coverage_sites(read, scale, rows, starts, ends, channel, before=before)
    if len(part[0]):
        parts.append(part)


def coverage_sites(read, scale, rows, starts, ends, channel, before=0.0):
    """Return a contig's coverage at every base of its windows where it is not zero.

    ``read`` is the contig's deltas as `quadrat.stores.chrom_track`
    answers them, or any part of them that holds every record reaching
    the windows, which sums to the same coverage there, or every delta
    at or past some position at or before every window, with
    ``before`` the unscaled coverage in force there; ``scale`` the
    track's, ``rows`` the windows on the contig, indexing ``starts``
    and ``ends``, and ``channel`` the channel they are. Answers
    ``(index, offset, value, chan)`` at `SITE_DTYPES`, one entry per
    site: the window's row, the base's offset from the window's start,
    the coverage there, and ``channel``.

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
        positions, coverage_levels(deltas, scale, before), lo_bound, ends[rows]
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
    index_dtype, _, value_dtype, chan_dtype = SITE_DTYPES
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
    windows; ``rows`` the windows on the contig, indexing ``starts``
    and ``ends``, and ``channel`` the channel they are. Answers
    ``(index, offset, value, chan)`` at `SITE_DTYPES`, as
    `coverage_sites` does: every row inside a window, at its offset
    from the window's start, its value cast to ``float32``.

    .. rubric:: Implementation notes

    The rows are ascending, so two searches a window place them, the
    ones `rows_window_totals` makes; no interval join is run, and
    nothing here needs the engine.
    """

    positions, values = read
    lo, widths = _rows_inside(positions, starts[rows], ends[rows])
    take = _taken(lo, widths)
    index_dtype, offset_dtype, value_dtype, chan_dtype = SITE_DTYPES
    return (
        numpy.repeat(rows.astype(index_dtype, copy=False), widths),
        (positions[take] - numpy.repeat(starts[rows], widths)).astype(offset_dtype),
        values[take].astype(value_dtype),
        numpy.full(len(take), channel, dtype=chan_dtype),
    )


def rows_window_totals(
    read, signal, scale, starts, ends, chunk_rows=_TOTALS_ROWS, *, before=0.0
):
    """Return one channel's total over each of a contig's windows ``[starts, ends)``.

    ``read`` is the contig's rows as `quadrat.stores.chrom_track`
    answers them, or any part of them `count_sites` or `coverage_sites`
    takes for the same windows: every part answers the same totals, to
    the bit. For counts, the sums run over the same rows in the same
    order. For coverage, the level a window starts at is the same:
    read from part-way through, it starts from ``before``, the running
    sum itself; read from the records reaching the windows alone, the
    deltas are whole numbers summed exactly before they are scaled, as
    `quadrat.stores.coverage_levels` states, so those of records ending
    before the window cancel to nothing and the rest are the same. A
    channel of counts is totalled as the values of its rows inside each
    window, added in position order; one of coverage as each run's
    level times its width, the runs `quadrat.stores.coverage_runs` cuts.
    Both in ``float64``.

    :param read: ``(positions, values)``, positions ascending.
    :param signal: The track's signal, `quadrat.tables.COUNTS` or
        `quadrat.tables.COVERAGE_DELTAS`.
    :param scale: The track's ``scale``, applied to coverage.
    :param starts: Each window's first base, as an ``int64`` array.
    :param ends: Each window's end, likewise.
    :param chunk_rows: The most rows of counts gathered at once, over
        the windows totalled together, where no one window holds more;
        the totals are the same whatever it is.
    :param before: The unscaled coverage before the first of ``read``,
        as `coverage_sites` takes it. Unused for counts.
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
            positions, coverage_levels(values, scale, before), starts, ends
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


def path_key(path):
    """Return the text a key holds for a track or a bigWig at ``path``, without reading its rows.

    What `TrackSource.key` and `BigWigSource.key` answer. Nothing is
    opened or verified, so a path at which nothing exists has a key
    too, and whatever reads it refuses it.

    :param path: The path, as a `str`.
    :returns: The key, as a `str`.
    """

    parts = [os.path.abspath(path)]
    if os.path.isfile(path):
        # A single file has no record.
        parts.append("<file>:{}".format(file_stamp(path)))
        return "".join(parts)
    manifest = read_manifest(path)
    parts.append(
        json.dumps(manifest, sort_keys=True) if manifest is not None else "<no manifest>"
    )
    try:
        entries = sorted(os.listdir(path))
    except OSError:
        parts.append("<unreadable>")
        return "".join(parts)
    for name in entries:
        if name.endswith(".parquet"):
            parts.append("{}:{}".format(name, file_stamp(os.path.join(path, name))))
    return "".join(parts)


def file_stamp(path):
    """Return a file's size and modification time, as the text a key folds in.

    What a key holds for a file it does not hash by content, as
    `TrackSource.key` holds a track's Parquet files.

    :param path: The file, as a `str`.
    :returns: ``"<size>:<mtime_ns>"``.
    :raises OSError: if the file cannot be stat'd, `FileNotFoundError`
        included.
    """

    info = os.stat(path)
    return "{}:{}".format(info.st_size, info.st_mtime_ns)


def _checkpoints(positions, deltas):
    """A coverage contig's checkpoints, ``(marks, sums)``, as `TrackSource` keeps them.

    Every `quadrat.tables.ROW_GROUP_SIZE`-th row's position, once
    each, and the unscaled running sum of the contig's ascending
    deltas below it: the running sum itself, one addition a row, read
    at the row before each mark, nothing lying below the first.
    """

    marks = numpy.unique(positions[::ROW_GROUP_SIZE])
    below = numpy.searchsorted(positions, marks, side="left")
    running = numpy.cumsum(deltas, dtype=numpy.float64)
    return marks, numpy.where(below > 0, running[numpy.maximum(below - 1, 0)], 0.0)


def _moved(parts, first):
    """Site parts with their channels counted from ``first``, the parts themselves where it is ``0``."""

    if not first:
        return parts
    return [
        (index, pos, val, (numpy.asarray(chan) + first).astype(SITE_DTYPES[3]))
        for index, pos, val, chan in parts
    ]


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
