"""The per-window sequence reader, and how a track's and a bigWig's values are read.

Provides `SequenceStore`, the reader of one-hot sequence addressed by
coordinate; `ProcessLocalHandles`, the base that keeps a reader's
handles per process; `chrom_plan` and `chrom_track`, which read one
contig of a track; `coverage_levels`, the one place coverage is summed
from its deltas; `coverage_runs`, the one place summed coverage is cut
into the runs that tile a window; and `bigwig_windows`, the one place a
bigWig's values are read over windows. The sources that read channels
through them are in `quadrat.sources`.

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
from quadrat.tables import track_chrom_path

#: The most dense ``float32`` one bigWig read holds, in bytes, unless
#: one window is wider; see `bigwig_windows`. 64 MiB is about 8,000
#: windows of 2,114 bases.
BIGWIG_CHUNK_BYTES = 64 << 20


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
    reads nothing else across a fork. The mapping is no part of a
    subclass's value, so a frozen dataclass can be one.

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
        object.__setattr__(self, "_local", None)

    def _handles(self):
        """The current process's handle mapping, emptied if the pid moved."""

        pid = os.getpid()
        local = getattr(self, "_local", None)
        if local is None or local.get("pid") != pid:
            local = {"pid": pid}
            # Set past a frozen subclass's own `__setattr__`: the handles
            # are no part of the value.
            object.__setattr__(self, "_local", local)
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
    holding no data, as `quadrat.sources.BigWigSource` holds one, and ``rows`` the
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
    one contig, at most `BIGWIG_CHUNK_BYTES` of it, so a set of
    windows costs one read per contig, per distinct width and per
    chunk: a few dozen for a training set's two widths on a genome's
    main contigs, and thousands for windows of a thousand widths or on
    a thousand contigs. A chunk holds at most `BIGWIG_CHUNK_BYTES` of
    dense ``float32``, or one window where a window is wider than that.

    :raises ValueError: if figwig cannot read a data block a window
        overlaps, naming the file.

    .. rubric:: Implementation notes

    figwig reads windows of one width per call, so the rows are
    grouped by width -- a peak and a negative differ by twice the
    jitter margin -- and each width is read in chunks of at most
    `BIGWIG_CHUNK_BYTES`. A chunk is released before the next is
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
        step = max(1, BIGWIG_CHUNK_BYTES // (4 * width))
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
