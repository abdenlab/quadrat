"""The per-window readers: one-hot sequence, and dense signal.

Provides `SequenceStore` and `TrackStore`, the readers addressed by
coordinate; `ProcessLocalHandles`, the base that keeps their handles
per process; the functions that open one track whole or read one contig
of it; `coverage_levels`, the one place coverage is summed from its
deltas; `coverage_runs`, the one place summed coverage is cut into the
runs that tile a window; and `bigwig_windows`, the one place a bigWig's
values are read over windows.

Nothing here needs the ``pileup`` extra, and every third-party module
is imported on first use rather than with this one;
`quadrat._engine.engine` says why ``tqdm`` in particular must not
arrive early.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import os

import numpy

from quadrat._engine import fspath_or_none, import_on_first_use
from quadrat.reference import require_reference
from quadrat.tables import (
    BIGWIG,
    COUNTS,
    COVERAGE_DELTAS,
    ROW_GROUP_SIZE,
    TRACK_SUFFIX,
    track_chrom_path,
    track_contigs,
    track_signal,
)

#: The most dense ``float32`` one bigWig read holds, in bytes, unless
#: one window is wider; see `bigwig_windows`. 64 MiB is about 8,000
#: windows of 2,114 bases.
_BIGWIG_CHUNK_BYTES = 64 << 20


# Defined ahead of the stores that use it, against the public-first
# ordering, because a base class has to exist when the subclass
# statement runs. Un-underscored because classes outside this module
# derive from it too, and a name that crosses modules carries no
# underscore here.
class ProcessLocalHandles(object):
    """Keep a reader's handles from outliving the process that opened them.

    A dataset is re-created in every loader worker -- pickled under
    ``spawn``, inherited copy-on-write under ``fork`` -- and neither
    mode tolerates a live file handle. A `pyfaidx.Fasta` cannot be
    pickled at all, so ``spawn`` fails loudly; ``fork`` is the worse of
    the two, because an inherited descriptor appears to work while two
    processes seek the same file out from under each other and neither
    read looks wrong afterwards.

    So handles open on first use, keyed to the pid that opened them,
    and are dropped on the way into a pickle. A subclass keeps
    everything process-local in the mapping `_handles` answers and
    reads nothing else across a fork.

    .. rubric:: Implementation notes

    A polars scan is a plan rather than a descriptor, and current
    polars pickles one, so it is not the same hazard -- the reason it
    is process-local too is that a plan is built for and cached by the
    process that will run it, and shipping a parent's cache into every
    worker pays for plans the worker may never ask for.

    The two halves of that dropping are each sufficient on their own:
    with the state pruned there is nothing for the restore to clear,
    and with the restore clearing there is nothing stale to read even
    unpruned. Only the pruning is load-bearing for picklability, so
    only the pruning is strictly required -- but a test of the cache
    being fresh passes with either one present, which is worth knowing
    before deleting whichever looks redundant.
    """

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_local", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._local = None

    def _handles(self):
        """The current process's handle mapping, emptied if the pid moved."""

        pid = os.getpid()
        local = getattr(self, "_local", None)
        if local is None or local.get("pid") != pid:
            local = self._local = {"pid": pid}
        return local


class SequenceStore(ProcessLocalHandles):
    """Read one-hot sequence windows from an indexed FASTA.

    One window per call, holding nothing between them. A reference
    with no faidx index beside it has one built, as ``<path>.fai``, by
    the first read, which needs the reference's directory to be
    writable and raises `OSError` where it is not, naming the reference
    and the command that indexes it. Build the index in advance to
    avoid that write. Nothing is ever read by scanning the reference.

    :param path: The FASTA, as a `str`, `bytes` or `os.PathLike`.
    :param alphabet: The residues that get a row, in row order.
    :param ignore: Residues that encode to an all-zero column. The
        ambiguity codes belong here, so an ambiguous base reads as no
        base rather than as one of them.
    :raises TypeError: if ``path`` is not a path.

    .. rubric:: Implementation notes

    Nothing is held between calls because a dataset is re-created in
    every loader worker, so anything a store keeps is kept once per
    worker. The eager alternative, pulling whole chromosomes through
    the engine and holding the residues, costs about 248 MB for hg38
    chr1 alone, in each of them.

    Random access through ``pyfaidx`` is a flat ~34 us per 2 kb window
    and holds nothing between calls. That is not noise beside the
    signal read: the sequence read is channel-independent, so it is
    about 52% of a sample at one channel and still about 39% at twenty,
    where the signal read finally matches it (34.8 us against 36.0 us
    of 89.1 us total).

    Caching the one-hot windows instead would cost on the order of
    1.3 GB for a human peak set, far less than densifying the signal
    would, so it is the better of the two trades if the per-sample read
    ever becomes the limit. Measured, it is not: an epoch is bound by
    the loader's collate and IPC, which saturates at eight workers, and
    all the reading in an epoch is about a quarter of it.
    """

    def __init__(self, path, alphabet=("A", "C", "G", "T"), ignore=("N",)):
        converted = fspath_or_none(path)
        if converted is None:
            raise TypeError(
                "SequenceStore reads sequence from a FASTA: path must be "
                "a str, bytes or os.PathLike, got {}.".format(type(path).__name__)
            )
        self.path = converted
        self.alphabet = list(alphabet)
        self.ignore = list(ignore)
        self._local = None

    def window(self, chrom, start, end):
        """One-hot encode ``[start, end)`` of ``chrom``.

        Residues are upper-cased before they are encoded, so
        soft-masked sequence reads as the bases it is.

        A span reaching past either end of the contig is read as far as
        the contig goes and zero-padded to the width asked for, so the
        shape depends on the span and not on where the span sits. A
        padded column is all-zero, which is also how a residue in
        ``ignore`` reads, so the two are not distinguishable in the
        tensor; a caller that needs to tell them apart has the contig's
        length.

        :returns: A `torch.Tensor` of shape ``(len(alphabet), end -
            start)`` and dtype ``int8``, with an all-zero column
            wherever the residue is one of ``ignore`` or the position
            is outside the contig.
        :raises ValueError: if ``end`` is before ``start``, or if a
            residue read, once upper-cased, is in neither ``alphabet``
            nor ``ignore``.
        :raises FileNotFoundError: for a reference `quadrat.chrom_lengths` refuses as missing.
        :raises OSError: if the reference cannot otherwise be read, or
            has no index and none can be written beside it.

        .. rubric:: Implementation notes

        A reversed span is refused because the clipping to the contig
        would otherwise answer it as an empty window.
        """

        torch = import_on_first_use("torch")
        start, end = int(start), int(end)
        if end < start:
            raise ValueError(
                "SequenceStore.window reads a window forwards: end must not "
                "be before start, got [{}, {}) on {!r}.".format(start, end, str(chrom))
            )
        contig = self._fasta()[str(chrom)]
        # The readable part of the span. `pyfaidx` truncates a slice
        # that runs off the end and answers nothing at all for a
        # negative start, so without clipping here the tensor's width
        # would be a function of where the window sat: a 2 kb window
        # would read 10 columns wide at a contig's last base, against
        # the 2000 the signal reader answers for the same coordinates,
        # and nothing would raise until the two were paired.
        lo, hi = max(start, 0), min(end, len(contig))
        if hi <= lo:
            return torch.zeros(
                (len(self.alphabet), max(end - start, 0)), dtype=torch.int8
            )

        encode = import_on_first_use("tangermeme.utils").one_hot_encode
        encoded = encode(
            contig[lo:hi].seq.upper(), alphabet=self.alphabet, ignore=self.ignore
        )
        if (lo, hi) == (start, end):
            return encoded

        padded = torch.zeros((len(self.alphabet), end - start), dtype=encoded.dtype)
        padded[:, lo - start : hi - start] = encoded
        return padded

    def contig_lengths(self):
        """Return the length of every contig, as the reference's index states it.

        No residue is read. This counts as a first read where the
        reference has no index.

        :returns: A `dict` of contig name to length in bases, in the
            reference's own order.
        :raises FileNotFoundError: for a reference `quadrat.chrom_lengths` refuses as missing.
        :raises OSError: if the reference cannot otherwise be read, or has no
            index and none can be written beside it.
        """

        fasta = self._fasta()
        return {name: len(fasta[name]) for name in fasta.keys()}

    def _fasta(self):
        """This process's open reference, opened on first use.

        .. rubric:: Implementation notes

        ``pyfaidx`` reports an index it could not write as a bare
        `OSError` about its own ``rebuild`` options, which names
        nothing a caller of this package passed. A missing reference is
        refused first, as `quadrat.chrom_lengths` states. One that
        exists and cannot be opened is pyfaidx's
        `pyfaidx.FastaNotFoundError`, which already names the path and
        is left as it is.
        """

        local = self._handles()
        fasta = local.get("fasta")
        if fasta is None:
            pyfaidx = import_on_first_use("pyfaidx")
            require_reference(self.path)
            try:
                fasta = pyfaidx.Fasta(self.path)
            except pyfaidx.FastaNotFoundError:
                raise
            except OSError as error:
                raise OSError(
                    "{0} has no usable faidx index and none could be written "
                    "beside it ({1}). Sequence is read through the index and "
                    "never by scanning the reference. Build {0}.fai with "
                    "`samtools faidx {0}` as a user who can write there, or "
                    "copy the reference to a directory that can be "
                    "written.".format(self.path, error)
                ) from error
            local["fasta"] = fasta
        return fasta


class TrackStore(ProcessLocalHandles):
    """Read dense signal windows from a set of tracks, one per channel.

    Each source is one channel and the order is the channel axis, so
    two stores built from the same tracks in different orders are
    different stores.

    Every source is verified complete once, here, rather than per read.
    A truncated channel would otherwise surface as nothing at all: a
    contig whose file never landed reads as a contig with no signal,
    which is indistinguishable from one that is genuinely empty.

    Reads a track of either ``signal`` `quadrat.read_manifest` documents,
    each channel as its own manifest declares, and a bigWig, so every
    channel's window holds per-base values whichever it is; `window`
    states what each holds. On a channel of coverage deltas the first
    read of a contig in a process briefly takes about the memory
    collecting that contig's ``pos`` and ``value`` columns would, so
    once per contig in every loader worker that reads it; the notes
    give the figures. On a bigWig channel each window is one figwig
    read, at the cost `bigwig_windows` states, where reading many
    windows at once, as the window cache is built, costs about a
    microsecond a window. figwig keeps a bigWig's index once it has
    read it, 56 bytes a block, so a store holds about 12 MB a bigWig
    channel of 220,000 blocks in every process that has read a window
    of it: about 440 MB a process for 36 such channels, 1.7 GB across
    four loader workers.

    :param sources: One track per channel, each a `str`, `bytes` or
        `os.PathLike` naming a track directory, a single Parquet file
        or a bigWig. A single path is refused rather than treated as a
        one-channel set.
    :raises TypeError: if ``sources`` is itself a path, or if any
        element is not one.
    :raises ValueError: if any source does not verify complete; see
        `quadrat.require_complete`.
    :raises OSError: as `quadrat.require_complete` raises it.

    .. rubric:: Implementation notes

    The scan plan for a contig is cached per process. It is a plan and
    not data, and reusing it saves about 20% of a window read
    (0.76 ms to 0.61 ms) now that the read itself is small enough for
    plan construction to show up in it.

    A channel of coverage deltas keeps only checkpoints: the position
    of every `quadrat.tables.ROW_GROUP_SIZE`-th delta row of a contig's
    file and the total of the deltas below it, taken the first time the
    contig is read in a process. The coverage at a window's first base
    depends on every delta before it, and the nearest checkpoint at or
    before the window answers that prefix, so a window reads only its
    own deltas and those back to the checkpoint -- about one row group
    -- through the same position filter a channel of counts uses. What
    a process keeps is 16 bytes per checkpoint, i.e., the contig's
    delta rows divided by the row-group size, rather than the rows
    themselves.

    The checkpoints are taken in two scans of the file: one keeps every
    `quadrat.tables.ROW_GROUP_SIZE`-th row's position, and one sums the
    deltas between consecutive positions so kept. The checkpoints are
    what stays; taking them reads the contig's columns once, and the
    first read of a contig costs about what collecting those columns
    would. Measured on one contig's file under polars 2.0, the two
    scans raised peak resident memory by 73 MB against 70 MB for
    collecting its ``pos`` and ``value`` at 1M rows, and by 157 MB
    against 187 MB at 4M. polars' streaming engine lowered neither
    figure, so the scans run on the default one.

    The checkpoints need nothing of the file's order: the totals are
    sums below a position, which no order changes, and a position
    filter selects the same rows in any order, while `chrom_track` sorts
    what it reads only when it is out of order. The order still matters
    to speed: `TrackWriter` writes every contig's file sorted by
    position, as the format requires, which is what spaces the
    checkpoints a row group apart and lets the filter skip every row
    group before the checkpoint.
    """

    def __init__(self, sources):
        if fspath_or_none(sources) is not None:
            raise TypeError(
                "TrackStore reads one track per channel: sources must be a "
                "sequence of tracks, not a single path. Pass [{!r}] for one "
                "channel.".format(sources)
            )
        self.sources = []
        self._signals = []
        self._local = None
        for index, source in enumerate(sources):
            converted = fspath_or_none(source)
            if converted is None:
                raise TypeError(
                    "TrackStore reads tracks from disk: source {} must be a "
                    "str, bytes or os.PathLike, got {}.".format(
                        index, type(source).__name__
                    )
                )
            signal = track_signal(converted)
            self._signals.append(signal)
            self.sources.append(converted)
            if signal[0] == BIGWIG:
                # Opened here, so a bigWig cut short is refused with the
                # rest of the verification, and kept for this process's
                # first window.
                self._bigwig(index)

    @property
    def n_channels(self):
        """Return how many channels this store reads, which is its source count."""

        return len(self.sources)

    def window(self, chrom, start, end):
        """Return the dense signal over ``[start, end)`` of ``chrom``, every channel.

        A track records one value per position, so a position recorded
        twice is a malformed track. Both values are added rather than
        one of them being kept, as every reader of a track in this
        package adds them, so all of them agree on a total; the reading
        that cannot silently drop signal is the right one for input
        nothing promised.

        :returns: A `torch.Tensor` of shape ``(n_channels, end -
            start)`` and dtype ``float32``. A channel of counts is zero
            at every position where it recorded nothing; a channel of
            coverage deltas holds the coverage at every position, as
            `coverage_levels` sums it, which is zero before its contig's
            first delta and wherever every span has ended. A bigWig
            channel holds its values as `bigwig_windows` reads them. A
            contig absent from a channel reads as that channel's row of
            zeros rather than as an error, which is routine for the
            small unplaced contigs.
        :raises ValueError: if ``end`` is before ``start``, or for a
            bigWig `bigwig_windows` cannot read.

        .. rubric:: Implementation notes

        A reversed span is refused here although numpy refuses the
        negative width on its own, because numpy's refusal names
        neither this function nor the contig, in a module where every
        other refusal names both.
        """

        polars = import_on_first_use("polars")
        torch = import_on_first_use("torch")
        start, end = int(start), int(end)
        if end < start:
            raise ValueError(
                "TrackStore.window reads a window forwards: end must not be "
                "before start, got [{}, {}) on {!r}.".format(start, end, str(chrom))
            )
        out = numpy.zeros((self.n_channels, end - start), dtype=numpy.float32)

        for channel, (signal, scale) in enumerate(self._signals):
            if signal == BIGWIG:
                for _, values in bigwig_windows(
                    self._bigwig(channel),
                    chrom,
                    numpy.zeros(1, dtype=numpy.int64),
                    numpy.array([start]),
                    numpy.array([end]),
                ):
                    out[channel] = values[0]
                continue
            if signal == COVERAGE_DELTAS:
                if end > start:
                    out[channel] = self._coverage(channel, chrom, start, end, scale)
                continue
            if signal != COUNTS:
                raise ValueError(
                    "TrackStore.window cannot read channel {}, read as {!r}.".format(
                        channel, signal
                    )
                )
            plan = self._frame(channel, chrom)
            if plan is None:
                continue
            hits = plan.filter(
                (polars.col("pos") >= start) & (polars.col("pos") < end)
            ).collect()
            if hits.height:
                # `add.at` rather than an assignment, so a position
                # recorded twice sums. It is unbuffered and therefore
                # slower per element, and it touches only the positions
                # written rather than the dense row, so the cost is in
                # the rows a window holds and not in its span.
                numpy.add.at(
                    out,
                    (channel, hits["pos"].to_numpy() - start),
                    hits["value"].to_numpy(),
                )

        return torch.from_numpy(out)

    def _bigwig(self, channel):
        """Return this process's figwig reader for a bigWig channel, or ``None``.

        ``None`` is what `open_track` answers for a bigWig holding no
        data.

        Held per process, as a scan plan is, although figwig's reader
        holds no open file and would survive a pickle: what it keeps is
        the file's data index, and a worker reads its own rather than
        receiving the parent's.
        """

        local = self._handles()
        readers = local.setdefault("bigwigs", {})
        if channel not in readers:
            readers[channel] = _open_bigwig(self.sources[channel])
        return readers[channel]

    def _frame(self, channel, chrom):
        """This process's scan plan for one channel's view of one contig."""

        local = self._handles()
        plans = local.setdefault("plans", {})
        key = (channel, str(chrom))
        if key not in plans:
            plans[key] = chrom_plan(self.sources[channel], chrom)
        return plans[key]

    def _checkpoints(self, channel, chrom):
        """This process's coverage checkpoints for one channel's contig, or ``None``.

        ``(marks, totals)``, where ``totals[i]`` is the sum of every
        delta whose position is below ``marks[i]``; see the class notes.
        ``None`` where the contig has no rows.
        """

        local = self._handles()
        checkpoints = local.setdefault("checkpoints", {})
        key = (channel, str(chrom))
        if key not in checkpoints:
            found = None
            plan = self._frame(channel, chrom)
            if plan is not None:
                polars = import_on_first_use("polars")
                pos = polars.col("pos").cast(polars.Int64)
                marks = (
                    plan.select(pos)
                    .with_row_index("row")
                    .filter(polars.col("row") % ROW_GROUP_SIZE == 0)
                    .collect()["pos"]
                    .to_numpy()
                )
                if len(marks):
                    marks = numpy.unique(marks)
                    # Segment ``k`` holds the deltas at or past ``marks[k
                    # - 1]`` and below ``marks[k]``, so the total below
                    # ``marks[k]`` is the sum of segments up to ``k``.
                    segment = polars.lit(polars.Series(marks)).search_sorted(
                        pos, side="right"
                    )
                    sums = (
                        plan.group_by(segment.alias("segment"))
                        .agg(polars.col("value").cast(polars.Float64).sum())
                        .collect()
                    )
                    per = numpy.zeros(len(marks) + 1, dtype=numpy.float64)
                    per[sums["segment"].to_numpy()] = sums["value"].to_numpy()
                    found = (marks, numpy.cumsum(per)[: len(marks)])
            checkpoints[key] = found
        return checkpoints[key]

    def _coverage(self, channel, chrom, start, end, scale):
        """One channel's coverage over a non-empty ``[start, end)``, as `window` answers it."""

        polars = import_on_first_use("polars")
        checkpoints = self._checkpoints(channel, chrom)
        if checkpoints is None:
            return 0.0
        marks, totals = checkpoints
        plan = self._frame(channel, chrom)
        mark = int(numpy.searchsorted(marks, start, side="right")) - 1
        within = polars.col("pos") < end
        if mark < 0:
            before = 0.0
        else:
            before = totals[mark]
            within = within & (polars.col("pos") >= int(marks[mark]))
        read = chrom_track(plan.filter(within))
        if read is None:
            positions = numpy.empty(0, dtype=numpy.int64)
            deltas = numpy.empty(0, dtype=numpy.float64)
        else:
            positions, deltas = read
        _, left, right, level = coverage_runs(
            positions,
            coverage_levels(deltas, scale, before),
            numpy.array([start], dtype=numpy.int64),
            numpy.array([end], dtype=numpy.int64),
        )
        return numpy.repeat(level, right - left)


def chrom_plan(source, chrom):
    """Return one contig's ``(pos, value)`` rows in a track as a scan, or ``None``.

    ``None`` means the contig has nothing in this track, which is
    routine for the small unplaced contigs and is not an error: a
    caller leaves that window at zero.

    Both track layouts are read here. A track directory holds one file
    per contig, so the read opens that contig's file and pays for
    nothing else. A single Parquet file holding every contig is
    filtered instead.

    What the rows hold is as `chrom_track` states.

    :param source: The track, as a `str`.
    :param chrom: The contig to read.
    :returns: A `polars.LazyFrame` selecting ``pos`` and ``value``,
        unsorted, or ``None``.
    """

    polars = import_on_first_use("polars")
    if os.path.isdir(source):
        path = track_chrom_path(source, chrom)
        if not os.path.exists(path):
            return None
        return polars.scan_parquet(path).select("pos", "value")
    return (
        polars.scan_parquet(source)
        .filter(polars.col("chrom") == str(chrom))
        .select("pos", "value")
    )


def chrom_track(plan):
    """Return one contig's rows as ascending ``(pos, value)`` arrays, or ``None``.

    The one reader that turns a contig's rows into arrays, for every
    caller that searches them rather than scans them: a prefix sum or a
    pair of ``searchsorted`` calls both need ascending positions. The
    format writes each contig's file sorted already, so on a track this
    package wrote the order is checked and kept, and only rows that
    arrive out of order are sorted.

    The rows are the stored ones whatever the track's signal: a caller
    that reads values knows the signal from `quadrat.tables.track_signal`
    and reads the arrays accordingly.

    :param plan: The contig's rows, as a `polars.LazyFrame` carrying
        ``pos`` and ``value``: `chrom_plan`'s answer, a filter of it, or
        a whole-table frame filtered to one contig. ``None``, which
        `chrom_plan` answers for a contig the track lacks, answers
        ``None``.
    :returns: ``(positions, values)``, ``int64`` and ``float64`` numpy
        arrays, the positions ascending and each value beside its own
        position; or ``None`` where there are no rows.
    """

    if plan is None:
        return None
    polars = import_on_first_use("polars")
    table = plan.select(
        polars.col("pos").cast(polars.Int64), polars.col("value").cast(polars.Float64)
    ).collect()
    if table.height == 0:
        return None
    positions = table["pos"].to_numpy()
    values = table["value"].to_numpy()
    if (positions[1:] < positions[:-1]).any():
        order = numpy.argsort(positions, kind="stable")
        positions, values = positions[order], values[order]
    return positions, values


def coverage_levels(deltas, scale, before=0.0):
    """Return the coverage a contig's ascending deltas step through, summed and then scaled.

    Element ``i`` is the coverage once the first ``i`` deltas have
    applied, multiplied by ``scale``: element ``0`` holds before the
    first delta's position, and element ``i`` from the position of
    delta ``i - 1`` up to that of delta ``i``. Deltas on one position
    are summed through in turn, so the last of them carries their
    total, as a position recorded twice is read everywhere else.

    The deltas are summed before anything is scaled, so where the
    deltas cancel the coverage is exactly zero whatever ``scale`` is:
    a scale applied per delta leaves rounding residue behind, which
    reads as coverage where every span has ended.

    :param deltas: The contig's coverage deltas, unscaled, in ascending
        order of position, as `chrom_track` answers them.
    :param scale: The track's ``scale``; see `quadrat.read_manifest`.
    :param before: The unscaled coverage before the first of
        ``deltas``, i.e., the sum of every delta of the contig before
        them, for a caller that reads a contig from part-way through.
    :returns: A ``float64`` numpy array one longer than ``deltas``.
    """

    running = numpy.concatenate(([before], numpy.asarray(deltas, dtype=numpy.float64)))
    return numpy.cumsum(running) * scale


def coverage_runs(positions, levels, starts, ends):
    """Return the runs of constant coverage that tile each of a contig's windows.

    A window ``[starts[i], ends[i])`` is cut at every delta position
    inside it, and each piece is one run at the coverage in force
    there: the deltas at or before a window's first base set its first
    run's level, and each delta inside it starts a run lasting to the
    next. Empty runs, i.e., those between deltas on one position or of
    an empty window, are left out, so the runs of window ``i`` tile it
    exactly.

    :param positions: Ascending ``int64`` positions of one contig's
        deltas: every delta of the contig, or every one at or past some
        position, in which case each window must start at or past it
        too.
    :param levels: The coverage those deltas step through, one longer
        than ``positions``, as `coverage_levels` sums them: its first
        element is the coverage before the first of ``positions``,
        which for deltas taken from part-way through is the total of
        every delta before them, passed to `coverage_levels` as
        ``before``.
    :param starts: Each window's first base, as an ``int64`` array.
    :param ends: Each window's end, one past its last base, as an
        ``int64`` array as long as ``starts``.
    :returns: ``(window, left, right, level)``, one entry per run: the
        window's index into ``starts``, the run's ``[left, right)`` as
        ``int64``, and its coverage as ``levels`` holds it, ordered by
        window and then by ``left``.
    """

    lo = numpy.searchsorted(positions, starts, side="right")
    hi = numpy.maximum(numpy.searchsorted(positions, ends, side="left"), lo)
    runs = hi - lo + 1
    window = numpy.repeat(numpy.arange(len(starts)), runs)
    rank = numpy.arange(len(window)) - numpy.repeat(numpy.cumsum(runs) - runs, runs)
    at = lo[window] + rank
    first, last = rank == 0, rank == runs[window] - 1
    if len(positions):
        left = numpy.where(first, starts[window], positions[numpy.maximum(at - 1, 0)])
        right = numpy.where(
            last, ends[window], positions[numpy.minimum(at, len(positions) - 1)]
        )
    else:
        # One run per window, from its start to its end; nothing to cut at.
        left, right = starts[window], ends[window]
    level = numpy.asarray(levels)[at]
    keep = right > left
    return window[keep], left[keep], right[keep], level[keep]


def bigwig_windows(reader, chrom, rows, starts, ends, threads=1):
    """Yield a bigWig's values over windows on one contig, in dense chunks.

    The one reader of a bigWig's values: every reader of one reads
    through it, so no two can disagree about a base.

    ``reader`` is a `figwig.BigWigReader`, or ``None`` for a bigWig
    holding no data, as `open_track` answers them, and ``rows`` the
    windows on ``chrom``, indexing ``starts`` and ``ends``. Yields
    ``(rows, values)``: some of ``rows`` sharing one width, and
    ``values``, their per-base values at ``float32`` of shape
    ``(len(rows), width)``, column ``j`` being the base ``j`` past the
    window's start. Values are read from the full-resolution data, never
    a zoom level. A base no interval covers reads as zero, and so does
    one whose interval's value is NaN, which figwig treats as covering
    nothing. A NaN, which figwig answers past a contig's end, reads as
    zero too, and an infinity as the largest finite ``float32`` of its
    sign: `numpy.nan_to_num` is applied, as tangermeme applies it to the
    same read. A base before the contig's first reads as zero. Nothing
    is yielded for a ``None`` reader, for a contig the file does not
    name, for an empty window, or for one that ends at or before the
    contig's first base, and nothing it would have held is anything but
    zero. ``threads`` is how many threads figwig reads a chunk on.

    Each figwig read scans the file's whole index before it decodes
    anything: about 0.06 ms for an index of a few thousand blocks, as
    figwig writes a sample's, and about 0.6 ms for one of 200,000, as
    UCSC's tools write a genome's coverage. A read covers one width on
    one contig, at most `_BIGWIG_CHUNK_BYTES` of it, so a set of
    windows costs one read per contig, per distinct width and per
    chunk: a few dozen for a training set's two widths on a genome's
    main contigs, and thousands for windows of a thousand widths or on
    a thousand contigs. A chunk holds at most `_BIGWIG_CHUNK_BYTES` of
    dense ``float32``, or one window where a window is wider than that.

    :raises ValueError: if figwig cannot read a data block a window
        overlaps, naming the file.

    .. rubric:: Implementation notes

    figwig reads windows of one width per call, so the rows are
    grouped by width -- a peak and a negative differ by twice the
    jitter margin -- and each width is read in chunks of at most
    `_BIGWIG_CHUNK_BYTES`. A chunk is released before the next is
    read, so a reader that releases what it was given before asking
    for more holds one chunk at a time, and the mask that tests it
    for a value that is not finite, a quarter of its size. figwig reads
    a chunk into a fresh, writable ``float32`` array, which is changed
    in place below; one that is not ``float32`` or not writable is
    copied first. Its ``missing`` is passed as zero rather than left to
    figwig's default. A window starting before base 0, which figwig
    refuses, is read from base 0 at the same width and its row shifted
    right by its overhang in place. `numpy.nan_to_num` runs only on a
    chunk holding a value that is not finite, since testing a chunk
    costs a tenth of cleaning it and almost every chunk is finite
    throughout.
    """

    if reader is None or str(chrom) not in reader.chrom_sizes or not len(rows):
        return
    lo, hi = starts[rows], ends[rows]
    keep = (hi > lo) & (hi > 0)
    rows, lo, widths = rows[keep], lo[keep], (hi - lo)[keep]
    for width in numpy.unique(widths).tolist():
        same = widths == width
        group, group_lo = rows[same], lo[same]
        step = max(1, _BIGWIG_CHUNK_BYTES // (4 * width))
        for at in range(0, len(group), step):
            chunk, chunk_lo = group[at : at + step], group_lo[at : at + step]
            lead = numpy.maximum(-chunk_lo, 0)
            values = numpy.asarray(
                reader.read(
                    str(chrom), chunk_lo + lead, width, n_jobs=threads, missing=0.0
                ),
                dtype=numpy.float32,
            )
            if not values.flags.writeable:
                values = values.copy()
            if not numpy.isfinite(values).all():
                numpy.nan_to_num(values, copy=False)
            # Row by row and in place, so a window over the contig's
            # start costs a copy of its own row and not of the chunk.
            for row in numpy.flatnonzero(lead).tolist():
                shift = int(lead[row])
                values[row, shift:] = values[row, : width - shift].copy()
                values[row, :shift] = 0
            yield chunk, values
            del values


def open_track(source):
    """Open one track for reading, and return its reader beside its signal.

    The reader is what a caller reads the track's values through, and
    the signal beside it says how. For a table it is one frame covering
    every contig, the whole-table counterpart of `chrom_plan` for the
    callers that filter on ``chrom`` themselves: a directory is globbed
    back together and verified complete, a single-file table is scanned
    as it is, and an in-memory polars frame is taken as given, which is
    what lets a caller go from alignments to tensors without a track on
    disk. What its rows hold is as `chrom_track` states. For a bigWig
    the reader is a `figwig.BigWigReader`, and `quadrat.tables.BIGWIG`
    beside it tells the caller to read it by window, through
    `bigwig_windows`. Opening a bigWig walks and checks its index as
    `quadrat.require_complete` does, so a file figwig would refuse is
    refused here, before any window is read. A bigWig holding no
    interval answers ``None`` in the reader's place, which
    `bigwig_windows` reads as zeros. Nothing opened here holds a file
    open, so nothing needs closing.

    :param source: A track directory, a single Parquet file, a bigWig,
        or a `polars.DataFrame` or `polars.LazyFrame` carrying
        ``chrom``, ``pos`` and ``value``.
    :returns: ``(reader, signal, scale)``: a `polars.LazyFrame` for a
        table or a frame, or for a bigWig a `figwig.BigWigReader`, or
        ``None`` for one holding no data; and the track's signal and
        scale as `quadrat.tables.track_signal` answers them for
        ``source``.
    :raises TypeError: if ``source`` is none of those shapes.
    :raises FileNotFoundError: if ``source`` is a path at which nothing
        exists.
    :raises ValueError: if ``source`` is a path that does not verify
        complete, see `quadrat.require_complete`, which refuses a
        bigWig whose header, chromosome tree or data index cannot be
        read.
    :raises OSError: as `quadrat.require_complete` raises it.
    :raises ImportError: for a bigWig, if figwig is not installed.

    .. rubric:: Implementation notes

    A bigWig has no rows to scan: its values are runs of bases, held
    behind an index that answers a window rather than a filter, which
    is why its reader is figwig's and not a frame.

    A missing path is refused here because the scan would not refuse
    it: a scan is a plan, and a plan over a file that is not there
    raises only when it is collected, which a caller with no window to
    read never does. A file that is no Parquet is refused for the reason
    in `quadrat.require_complete`'s notes.
    """

    polars = import_on_first_use("polars")
    path = fspath_or_none(source)
    if path is not None:
        if not os.path.exists(path):
            raise FileNotFoundError(
                "{} is not a track; there is no such file or directory.".format(path)
            )
        signal, scale = track_signal(path)
        if signal == BIGWIG:
            return _open_bigwig(path), signal, scale
        scanned = os.path.join(path, "*.parquet") if os.path.isdir(path) else path
        return polars.scan_parquet(scanned), signal, scale
    if isinstance(source, polars.LazyFrame):
        return source, COUNTS, None
    if isinstance(source, polars.DataFrame):
        return source.lazy(), COUNTS, None
    raise TypeError(
        "open_track reads a track: a {} directory, a single Parquet "
        "file, a bigWig, or an in-memory polars frame with chrom, pos and "
        "value columns. Got {}.".format(TRACK_SUFFIX, type(source).__name__)
    )


def _open_bigwig(path):
    """Open a bigWig for reading, or answer ``None`` for one holding no data.

    The data index is read and checked first, by
    `quadrat.tables.track_contigs`, rather than left to figwig's first
    read, so a file figwig would refuse is refused on opening instead of
    in the middle of a build. A bigWig holding no interval has no data
    index, which figwig refuses to read, and answers ``None``.

    The walk costs what `quadrat.tables._bigwig_contigs` states, and
    figwig walks the index again on its first read, at about the same
    cost: tens of milliseconds an open for an index of 200,000 blocks,
    paid one bigWig after another, as often as a build opens it.

    :raises ValueError: as `quadrat.tables.track_contigs` raises it.
    :raises OSError: if the file cannot be read.
    """

    if not track_contigs(path):
        return None
    figwig = import_on_first_use("figwig")
    return figwig.BigWigReader(path)
