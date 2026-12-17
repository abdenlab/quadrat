"""Alignments as a signal source: piled up whole into tracks, or by region as asked.

Provides `Alignments`, the source of channels stated as the alignments
they are piled up from; `RASTERIZATIONS`, the ways it rasterizes them;
`AlignmentRegions`, the source it is read through where it piles up by
region, `EngineRegions`, the default reader behind that one, and
`OxbowRegions`, a reader through oxbow2;
`managed_tracks`, which piles an `Alignments` up whole into an entry
keyed by what decides its contents, or finds the entry already there;
and `alignments_key`, that key.

Everything here is package-internal: no name carries a ``# public``
marker and none is re-exported from `quadrat`.
"""

import dataclasses
import fcntl
import hashlib
import json
import os
import shutil
from importlib.metadata import version

import numpy

from quadrat._engine import (
    SIZES_TABLE,
    engine,
    exclusive_pileup,
    fspath_or_none,
    import_on_first_use,
    item_list,
    registered_frames,
)
from quadrat.alignments import (
    bam_contigs,
    bam_index_path,
    deregister_alignments,
    register_alignments,
)
from quadrat.cache import default_cache_dir, hash_reference, owned_scratch_dir
from quadrat.pileup import Aggregate, pileup_alignments
from quadrat.pileup.sql import pileup_sql, record_filters
from quadrat.pileup.track import (
    chrom_sizes_frame,
    skipped_records,
    skipped_reference_error,
)
from quadrat.reference import chrom_lengths
from quadrat.sources import (
    SignalSource,
    SourceStack,
    TrackSource,
    by_contig,
    file_stamp,
    rows_answer,
)
from quadrat.stores import ProcessLocalHandles
from quadrat.tables import (
    COVERAGE_DELTAS,
    MANIFEST_VERSION,
    commit_directory,
    read_manifest,
    require_complete,
    stage_directory,
    strand_slices,
    track_paths,
)

#: How an `Alignments` piles its alignments up: whole, once, into
#: tracks it then reads, the default; or by region, at each read, over
#: the windows the read asks for.
RASTERIZATIONS = ("whole", "regions")

#: Folded into every key first, so a managed track key can never equal
#: a key minted for anything else from the same bytes.
_KEY_DOMAIN = b"quadrat-managed-tracks"

#: The ``name`` every entry's pileup writes under, inside the entry. One
#: name for every entry, because the entry's directory is what tells
#: two entries apart.
_TRACK_NAME = "channel"

#: The refusal of an `Alignments` used where a prepared source is.
_UNPREPARED = (
    "An Alignments is read through the source its prepare(sequences) "
    "answers, which has the reference it is piled up against; {} was {} "
    "itself."
)

#: The most regions one query of `EngineRegions` reads, over all the
#: alignments of its channel; its notes give the figures that set it.
_REGIONS_PER_QUERY = 256

#: The most zones, windows merged where they overlap, one batch of
#: `OxbowRegions` holds.
_OXBOW_ZONES = 1024

#: The most bases the regions of one batch of `OxbowRegions` span, each
#: zone widened by the reach, summed over its zones: what bounds the
#: records a batch holds in memory.
_OXBOW_BASES = 1 << 20

#: The columns of a record `OxbowRegions` reads: its place, and what the
#: record filter and the position rule read.
_OXBOW_COLUMNS = (
    "chrom",
    "start",
    "end",
    "flags",
    "cigar",
    "template_length",
    "mapping_quality",
)

#: A mapping quality of 255 means "unavailable"; oxbow2 reads it as
#: null, where the whole pileup compares it as the number.
_MAPQ_UNAVAILABLE = 255


@dataclasses.dataclass(frozen=True)
class Alignments(SignalSource):
    """The source of a channel stated as the alignments it is piled up from.

    An unstranded ``aggregate`` makes one channel. A stranded one makes
    two, the ``+`` channel then the ``-`` one, and is a group of its
    own, so a mirrored draw swaps them as it swaps a stranded pair of
    tracks. Several paths are pooled into the same channel or channels.

    **How it is rasterized** is ``rasterize``'s to say, and nothing that
    reads the source can tell which it was: either answers the same
    sites and the same totals, to the bit.

    ``"whole"``
        Every alignment is piled up genome-wide by
        `quadrat.pileup_alignments`, once, into tracks kept under
        ``track_dir``, as `managed_tracks` states, or found there from
        an earlier run, and the source reads those tracks as
        `quadrat.sources.TrackSource` reads one. The cost is paid
        before the first read, in proportion to the records.
    ``"regions"``
        Nothing is piled up ahead and nothing is written. Each read
        piles up the regions of the windows it is asked for, through
        ``reader``, as `AlignmentRegions` states. The cost is paid at
        every read, in proportion to the windows.

    Needs the ``pileup`` extra: under ``"whole"`` wherever its tracks
    are not already under ``track_dir``, as `quadrat.pileup_alignments`
    does, and under ``"regions"`` wherever its reader does, as
    `EngineRegions` states for the default; `OxbowRegions` needs
    oxbow2 in its place, and the extra only for a reference with no
    usable index that cannot be indexed in place, as it states.

    A value: it compares and hashes by its fields, and every field is
    validated when it is constructed. It is not itself read: `prepare`
    answers the source that is. It cannot be subclassed: its readers
    trust its fields as validated, which a subclass could override.

    :param paths: The alignments, BAM or SAM, as one path or a `list`
        or `tuple` of them, each a `str`, `bytes` or `os.PathLike`.
        Held as a `tuple` of `str`.
    :param aggregate: What the pileup counts, as a `quadrat.Aggregate`.
    :param rasterize: One of `RASTERIZATIONS`, as above.
    :param reader: What reads the alignments' regions under
        ``"regions"``: a reader class, as `EngineRegions` is, or any
        callable taking this `Alignments` and the reference and
        answering a reader, an object whose ``rasterize(chroms,
        starts, ends)`` answers as `EngineRegions.rasterize` does; or
        ``None`` for `EngineRegions`, which reads with polars-bio
        through this package's engine. `OxbowRegions` reads with
        oxbow2 instead, where it is installed. The callable and the object
        it answers are both copied into every loader worker that reads
        the source, so both must pickle, a callable by reference as a
        class or a module-level function does. What the object opens
        it keeps per process, as `quadrat.stores.ProcessLocalHandles`
        keeps a reader's, and drops in a ``release()`` where it has
        one, which the source's own release calls. Its batches must
        hold every window asked for exactly once, which each read
        checks. The reader is no part of `alignments_key`:
        every reader answers what the whole pileup holds, so what one
        filled another may serve.
    :param track_dir: Where the tracks of ``"whole"`` are kept, as a
        `str`, `bytes` or `os.PathLike`; ``None`` for
        ``quadrat.cache.default_cache_dir("tracks")``; or ``False`` for
        a scratch directory of this process's, as
        `quadrat.cache.owned_scratch_dir` makes one where
        ``QUADRAT_SCRATCH_DIR`` or the platform says, a new one at
        every `prepare`, removed when the process exits. Tracks piled
        up there are keyed by `alignments_key` rather than by where
        they are, so a cache of them is found again by a later run.
        Held as a `str` where it is a path.
    :raises TypeError: if ``paths`` is neither a path nor a `list` or
        `tuple` of paths, ``aggregate`` is not a `quadrat.Aggregate`,
        ``reader`` is neither ``None`` nor callable, or ``track_dir``
        is none of the above.
    :raises ValueError: if ``paths`` holds no path; if ``rasterize`` is
        not one of `RASTERIZATIONS`; if a ``reader`` is given under
        ``"whole"``, which reads no region; or if a ``track_dir`` is
        given under ``"regions"``, which keeps no track.
    """

    paths: object
    aggregate: Aggregate = Aggregate()
    rasterize: str = "whole"
    reader: object = None
    track_dir: object = None

    def __init_subclass__(cls, **kwargs):
        raise TypeError(
            "Alignments cannot be subclassed, and {} derives from it. Its "
            "readers trust its fields as validated; build one with the "
            "fields you need instead.".format(cls.__name__)
        )

    def __post_init__(self):
        paths = [fspath_or_none(path) for path in item_list(self.paths)]
        if None in paths:
            raise TypeError(
                "Alignments.paths is one path or a list or tuple of paths, "
                "each a str, bytes or os.PathLike; got {!r}.".format(self.paths)
            )
        if not paths:
            raise ValueError(
                "Alignments.paths holds no path: a channel is piled up from at "
                "least one alignment."
            )
        if not isinstance(self.aggregate, Aggregate):
            raise TypeError(
                "Alignments.aggregate is what the pileup counts, as an "
                "Aggregate; got {}.".format(type(self.aggregate).__name__)
            )
        if self.rasterize not in RASTERIZATIONS:
            raise ValueError(
                "Alignments.rasterize is one of {}, got {!r}.".format(
                    ", ".join(repr(choice) for choice in RASTERIZATIONS), self.rasterize
                )
            )
        if self.reader is not None and not callable(self.reader):
            raise TypeError(
                "Alignments.reader is called with the Alignments and the "
                "reference for what reads their regions, so it must be "
                "callable or None; got {}.".format(type(self.reader).__name__)
            )
        track_dir = self.track_dir
        if track_dir is not None and track_dir is not False:
            track_dir = fspath_or_none(track_dir)
            if track_dir is None:
                raise TypeError(
                    "Alignments.track_dir is a directory, None or False, got "
                    "{!r}.".format(self.track_dir)
                )
        if self.rasterize == "whole" and self.reader is not None:
            raise ValueError(
                "Alignments.reader reads regions, and rasterize='whole' reads "
                "none: the whole alignments are piled up by this package's "
                "engine. Give the reader with rasterize='regions'."
            )
        if self.rasterize == "regions" and track_dir is not None:
            raise ValueError(
                "Alignments.track_dir is where rasterize='whole' keeps its "
                "tracks, and rasterize='regions' keeps none."
            )
        object.__setattr__(self, "paths", tuple(paths))
        object.__setattr__(self, "track_dir", track_dir)

    @property
    def n_channels(self):
        """Return how many channels the alignments make: ``1`` unstranded, ``2`` stranded."""

        return 1 if self.aggregate.unstranded else 2

    def prepare(self, sequences, *, verbose=False):
        """Return the source the alignments are read through, piling them up first under ``"whole"``.

        :param sequences: The reference, as `quadrat.pileup_alignments`
            takes it.
        :param verbose: Whether a pileup prints its progress, as
            `quadrat.pileup_alignments` takes ``verbose``.
        :returns: Under ``"whole"``, a source over the tracks
            `managed_tracks` answers; under ``"regions"``, an
            `AlignmentRegions`.
        :raises TypeError: under ``"regions"``, if what ``reader``
            answers has no ``rasterize`` to call.
        :raises: under ``"whole"``, whatever `managed_tracks` raises,
            or `quadrat.cache.owned_scratch_dir` for a scratch
            ``track_dir``; under ``"regions"``, whatever the reader
            raises when it is made, as `EngineRegions` states for the
            default.
        """

        if self.rasterize == "regions":
            reader = (EngineRegions if self.reader is None else self.reader)(
                self, sequences
            )
            if not callable(getattr(reader, "rasterize", None)):
                raise TypeError(
                    "Alignments.reader answers what reads the alignments' "
                    "regions, an object with a rasterize(chroms, starts, ends); "
                    "it answered a {}.".format(type(reader).__name__)
                )
            return AlignmentRegions(self, sequences, reader)
        scratch = None
        if self.track_dir is False:
            # Removed at once where the pileup fails, as
            # `owned_scratch_dir` states.
            with owned_scratch_dir() as scratch:
                tracks = managed_tracks(self, sequences, scratch, verbose=verbose)
        else:
            tracks = managed_tracks(
                self,
                sequences,
                default_cache_dir("tracks")
                if self.track_dir is None
                else self.track_dir,
                verbose=verbose,
            )
        if scratch is None:
            sources = [TrackSource(track) for track in tracks]
        else:
            key = alignments_key(self, sequences)
            sources = [
                _ScratchTrack(track, "{}:{}".format(key, channel))
                for channel, track in enumerate(tracks)
            ]
        return sources[0] if len(sources) == 1 else SourceStack(sources)

    def key(self):
        """Refuse: an `Alignments` is keyed through what `prepare` answers.

        :raises TypeError: always.
        """

        raise TypeError(_UNPREPARED.format(self, "keyed"))

    def read(self, chroms, starts, ends, *, threads=1):
        """Refuse: an `Alignments` is read through what `prepare` answers.

        :raises TypeError: always.
        """

        raise TypeError(_UNPREPARED.format(self, "read"))


class AlignmentRegions(SignalSource):
    """Read an `Alignments`' channels by piling up the regions each read asks for.

    Each read hands its windows to the reader, which answers, for
    batches of them, the rows a pileup of the whole alignments holds
    there; each window's sites and totals are taken from those rows as
    `quadrat.sources.TrackSource` takes a track's, through
    `quadrat.sources.rows_answer`. So a window answers what the tracks piled up from the same alignments
    answer for it, sites and totals, byte for byte.

    Nothing is written and nothing is kept but what the reader keeps.
    No two sites of a window share a base and a channel, a pileup
    holding one row a position.

    :param alignments: The `Alignments`.
    :param sequences: The reference, as `quadrat.pileup_alignments`
        takes it.
    :param reader: What reads the regions, as `Alignments` states its
        ``reader`` answers one.
    """

    distinct = True

    def __init__(self, alignments, sequences, reader):
        self.alignments = alignments
        self.sequences = os.fspath(sequences)
        self.reader = reader
        self._local = None

    def __repr__(self):
        return "AlignmentRegions({!r})".format(self.alignments)

    @property
    def n_channels(self):
        """Return the channels the `Alignments` makes."""

        return self.alignments.n_channels

    def key(self):
        """Return `alignments_key` of the alignments and the reference.

        :raises: whatever `alignments_key` raises.
        """

        return alignments_key(self.alignments, self.sequences)

    def read(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites and totals, as the class states them.

        :raises ValueError: for a record a ``"span"`` aggregate without
            ``spliced`` refuses, as `quadrat.pileup_alignments` refuses
            it, where the reader meets one; or if the reader's batches
            do not hold every window asked for exactly once.
        """

        return self._read(chroms, starts, ends, True, True)

    def sites(self, chroms, starts, ends, *, threads=1):
        """Return the windows' sites from the rows piled up, totalling nothing."""

        return self._read(chroms, starts, ends, True, False)[0]

    def totals(self, chroms, starts, ends, *, threads=1):
        """Return the windows' totals from the rows piled up, building no site."""

        return self._read(chroms, starts, ends, False, True)[1]

    def release(self):
        """Drop what this process has opened, the reader's included where it has a ``release``."""

        super().release()
        release = getattr(self.reader, "release", None)
        if callable(release):
            release()

    def _read(self, chroms, starts, ends, sites, total):
        """``(parts, totals)`` as `read` answers them: the parts empty unless ``sites``, the totals zero unless ``total``."""

        chroms = numpy.asarray(chroms, dtype=str)
        starts = numpy.asarray(starts, dtype=numpy.int64)
        ends = numpy.asarray(ends, dtype=numpy.int64)
        aggregate = self.alignments.aggregate
        totals = numpy.zeros((len(starts), self.n_channels), dtype=numpy.float64)
        parts = []
        answered = numpy.zeros(len(starts), dtype=numpy.int64)
        for asked, piled in self.reader.rasterize(chroms, starts, ends):
            asked = numpy.asarray(asked, dtype=numpy.int64)
            numpy.add.at(answered, asked, 1)
            contigs = by_contig(chroms[asked])
            for channel, held in enumerate(piled):
                for chrom, places in contigs:
                    read = held.get(chrom)
                    if read is not None:
                        rows_answer(
                            read,
                            aggregate.signal,
                            aggregate.scale_factor,
                            asked[places],
                            starts,
                            ends,
                            channel,
                            parts if sites else None,
                            totals if total else None,
                        )
        if not (answered == 1).all():
            raise ValueError(
                "{!r} answered {} of the {} windows it was asked for other "
                "than once; a reader's batches hold every window exactly "
                "once.".format(self.reader, int((answered != 1).sum()), len(starts))
            )
        return parts, totals


class EngineRegions(object):
    """Read an `Alignments`' regions with polars-bio, through this package's engine.

    The default reader behind `AlignmentRegions`, and the model for
    another: a reader is made from an `Alignments` and the reference,
    answers `rasterize`, and is copied into every process that reads.

    **A read.** Each window is widened by how far a record can start
    from a position it counts at, merged with its neighbours where they
    meet, and the alignments are piled up over those regions alone, by
    one query per `_REGIONS_PER_QUERY` regions across the alignments:
    `quadrat.pileup.sql.pileup_sql` given ``regions``, which reads each
    region through the alignment's index. It is the query a pileup of
    the whole alignments runs, over the records whose start lies in a
    region, so every position inside a window holds what the pileup's
    track holds there.

    How far a record can start from a position it counts at turns on
    the longest reference any record the aggregate counts spans on the
    window's contig. The longest spans are read at the first read, by
    one pass over the alignments, and kept, so a copy made after it
    never makes the pass; a read costs in proportion to the records
    near its windows and to the longest record on each window's contig:
    one record across a long intron widens every window on its contig
    by the intron.

    The alignments and the contig sizes are registered into the
    engine's session for each query and dropped after it, under
    `quadrat._engine.exclusive_pileup`, waiting for whatever else in
    the process holds it. Needs the ``pileup`` extra.

    :param alignments: The `Alignments`.
    :param sequences: The reference, as `quadrat.pileup_alignments`
        takes it.
    :raises ValueError: if the aggregate counts midpoints with no
        ``max_template_length``, so nothing bounds how far from a
        window a fragment's record can sit; or if an alignment's header
        cannot be read as a BAM's, which a read by region needs, to
        know the contigs it may ask for.
    :raises FileNotFoundError: if an alignment does not exist, or has
        no index, which a read by region needs.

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

    The midpoint refusal is what makes a read exact: a fragment's
    midpoint can sit as far from its record as the fragment is long.
    """

    def __init__(self, alignments, sequences):
        self.alignments = alignments
        self._contigs = _region_contigs(alignments)
        self._lengths = dict(chrom_lengths(os.fspath(sequences)))
        self._longest = None

    def longest(self):
        """Return the longest reference a record the aggregate counts spans, per contig.

        Read by one pass over the alignments at the first call, which a
        first read makes, and kept, as the class states.

        :returns: A `dict` from each contig holding such a record to
            the span, in bases.
        """

        if self._longest is None:
            self._longest = self._scanned_longest()
        return self._longest

    def rasterize(self, chroms, starts, ends):
        """Yield the windows asked for, in batches, each with the rows that answer it.

        What `AlignmentRegions` reads through, and so what any reader
        given as `Alignments`' ``reader`` answers.

        :param chroms: Each window's contig, as an array of `str`.
        :param starts: Each window's first base, as an ``int64`` array.
        :param ends: Each window's end, likewise.
        :returns: An iterator of ``(asked, rows)``. ``asked`` is some of
            the windows, as their places in the request, every window
            in exactly one batch. ``rows`` is a `list`, one entry per
            channel (``+`` then ``-`` where the aggregate is stranded),
            of a `dict` from contig to ``(positions, values)``:
            ascending ``int64`` positions and ``float64`` values
            holding, inside every window of the batch, what a pileup
            of the whole alignments holds, counts scaled and coverage
            deltas unscaled, as `quadrat.stores.chrom_track` answers a
            track's. Rows outside the windows may be held too; for
            coverage, the deltas of every record reaching a window
            must be.
        :raises ValueError: for a record an unspliced ``"span"``
            refuses, whose start lies in a batch's regions.
        """

        above = _reach(self.alignments.aggregate)
        longest = self.longest()
        share = max(1, _REGIONS_PER_QUERY // len(self.alignments.paths))
        chroms = numpy.asarray(chroms, dtype=str)
        reached = numpy.array(
            [longest.get(str(chrom), 0) for chrom in chroms], dtype=numpy.int64
        )
        lows = numpy.maximum(
            0, numpy.asarray(starts, dtype=numpy.int64) - reached - above
        )
        highs = numpy.asarray(ends, dtype=numpy.int64) + above
        batch, regions = [], []
        for asked, region in _zones(chroms, lows, highs, touching=True):
            if len(regions) == share:
                yield batch, self._piled(regions)
                batch, regions = [], []
            batch.extend(asked)
            regions.append(list(region))
        if batch:
            yield batch, self._piled(regions)

    def _scanned_longest(self):
        """The spans `longest` keeps, by one pass over each alignment."""

        longest = {}
        with exclusive_pileup(blocking=True):
            tables = register_alignments(list(self.alignments.paths))
            try:
                for table in tables:
                    frame = (
                        engine()
                        .sql(
                            'SELECT b.chrom AS chrom, MAX(CAST(b."end" AS BIGINT) '
                            "- CAST(b.start AS BIGINT)) AS span FROM {} AS b "
                            "WHERE {} GROUP BY b.chrom".format(
                                table,
                                " AND ".join(record_filters(self.alignments.aggregate)),
                            )
                        )
                        .collect()
                    )
                    for chrom, span in frame.iter_rows():
                        if span is not None:
                            longest[chrom] = max(longest.get(chrom, 0), int(span))
            finally:
                deregister_alignments(tables)
        return longest

    def _piled(self, regions):
        """Pile the alignments up over disjoint ``[chrom, low, high]`` regions of record starts.

        One query, through `quadrat.pileup.sql.pileup_sql` given
        ``regions``, with the alignments and the contig sizes registered
        for this call alone, waiting for the process's pileup slot.
        Answers the rows `rasterize` yields.
        """

        polars = import_on_first_use("polars")
        alignments = self.alignments
        with (
            exclusive_pileup(blocking=True),
            registered_frames({SIZES_TABLE: chrom_sizes_frame(self._lengths)}) as pb,
        ):
            tables = register_alignments(list(alignments.paths))
            try:
                sql = pileup_sql(
                    tables,
                    alignments.aggregate,
                    regions={
                        table: [tuple(span) for span in regions if span[0] in names]
                        for table, names in zip(tables, self._contigs)
                    },
                )
                frame = None if sql is None else pb.sql(sql).collect()
            finally:
                deregister_alignments(tables)
        if frame is None:
            return [{} for _ in range(alignments.n_channels)]
        skipped = skipped_records(frame)
        if skipped is not None:
            raise skipped_reference_error(
                *skipped, "no window of {} was read".format(alignments)
            )
        return [
            {
                chrom: (
                    rows["pos"].cast(polars.Int64).to_numpy(),
                    rows["value"].cast(polars.Float64).to_numpy(),
                )
                for (chrom,), rows in part.partition_by(
                    "chrom", as_dict=True, maintain_order=True
                ).items()
            }
            for part in strand_slices(frame, alignments.aggregate.unstranded)
        ]


class OxbowRegions(ProcessLocalHandles):
    """Read an `Alignments`' regions with oxbow2, through its kernel.

    A reader behind `AlignmentRegions`, answering what `EngineRegions`
    answers, to the bit: given as `Alignments`'
    ``reader`` with ``rasterize="regions"``. It needs oxbow2
    (abdenlab/oxbow2), which is not yet published and which no extra
    of this package installs: build it from its repository with maturin
    and install the wheel. It was checked against oxbow2 at
    ``c71f543``; oxbow2 is not yet released, and a later revision may
    change what it is called with. It needs neither the ``pileup`` extra nor
    this package's engine, and takes no process-wide slot, given a
    reference whose contig lengths `quadrat.reference.chrom_lengths`
    reads from its index.

    **A read.** The windows are merged where they overlap into zones,
    and the zones gathered, in contig and start order, into batches of
    at most 1,024 zones (`_OXBOW_ZONES`) whose regions span at most
    1,048,576 bases (`_OXBOW_BASES`), a zone wider than that making a
    batch of its own, however wide. Each batch is one scan of each
    alignment, through its index, of the records whose aligned span reaches the batch's zones, each
    widened by how far a position the aggregate counts can lie from its
    record: the shifts, or ``max_template_length`` for midpoints. Each
    record is read once however many zones it reaches. The records the
    aggregate keeps, as `quadrat.pileup.sql.record_filters` states them,
    become members by oxbow2's ``events`` under the aggregate's position
    rule. Counts are oxbow2's ``rasterize`` of the members over the
    zones at one base a cell, scaled here in ``float64``; coverage is
    the deltas of the span members themselves, a ``+1`` where one
    starts and a ``-1`` where it ends, each clamped to its contig's
    length, unscaled. A batch's records, the records kept, their
    members and the cells are held in memory at once, so the bounds
    above limit a batch to a few copies of the records each alignment
    has reaching its bases, the reach included: the bound is on bases,
    so what it holds grows with the depth of the alignments, and with
    their number, as each alignment is read over the same regions.

    Several alignments are pooled, an alignment adding nothing on a
    contig its header does not name, and a record on a contig the
    reference does not name is dropped, as from the whole pileup.

    It reads local paths only. Nothing oxbow2 opens is part of its
    value: the alignments are opened per process at a first read, as
    `quadrat.stores.ProcessLocalHandles` keeps handles, and dropped by
    `release` and from its pickle, which holds its alignments, the
    contigs their headers name and the reference's contig lengths.
    oxbow2 is imported when it is made, after the refusals that need
    nothing of it.

    :param alignments: The `Alignments`.
    :param sequences: The reference, as `quadrat.pileup_alignments`
        takes it.
    :raises ValueError: as `EngineRegions` raises it, for midpoints with
        no ``max_template_length`` or an alignment whose header cannot
        be read as a BAM's.
    :raises FileNotFoundError: as `EngineRegions` raises it, for an
        alignment that does not exist or has no index.
    :raises ImportError: if no oxbow2 can be imported: none installed,
        one installed that fails to import, or an ``oxbow`` module
        lacking a function this reader calls, as py-oxbow's does; naming
        the repository to build oxbow2 from.

    .. rubric:: Implementation notes

    oxbow2 matches a record by its aligned span, reference skipped by an
    ``N`` included, so a spliced record whose counted position lies in
    a window is read however long its intron, with no pass over the
    alignments to bound the longest record, as `EngineRegions` makes.

    The kernel's depth cells are cut at the zones' edges, so they cannot
    give a coverage track's deltas, which run from each record's start
    to its end wherever those lie; the span members can, and do.

    oxbow2 reads a mapping quality of 255 as null, where the whole
    pileup reads the number; the record filter compares a null as 255.
    """

    def __init__(self, alignments, sequences):
        contigs = _region_contigs(alignments)
        import_on_first_use("oxbow")
        self.alignments = alignments
        self._contigs = contigs
        self._lengths = dict(chrom_lengths(os.fspath(sequences)))
        self._local = None

    def __repr__(self):
        return "OxbowRegions({!r})".format(self.alignments)

    def rasterize(self, chroms, starts, ends):
        """Yield the windows asked for, in batches, each with the rows that answer it.

        As `EngineRegions.rasterize` answers, in batches the class
        states.

        :raises ValueError: for a record an unspliced ``"span"``
            refuses, whose aligned span reaches a batch's zones widened
            by a base. Each reader refuses only a record it reads, and
            `EngineRegions` reads by start from as far left as the
            longest record reaches, so it can refuse a record that ends
            short of every window, which this one never reads: the two
            may differ in whether a read raises, never in what one
            that does not raise answers.
        """

        reach = _reach(self.alignments.aggregate)
        batch, zones, bases = [], [], 0
        for asked, zone in _zones(chroms, starts, ends):
            low = max(0, zone[1] - reach)
            span = zone[2] + reach - low
            if batch and (len(zones) == _OXBOW_ZONES or bases + span > _OXBOW_BASES):
                yield batch, self._piled(zones, reach)
                batch, zones, bases = [], [], 0
            batch.extend(asked)
            zones.append(zone)
            bases += span
        if batch:
            yield batch, self._piled(zones, reach)

    def release(self):
        """Drop every alignment this process has opened."""

        object.__setattr__(self, "_local", None)

    def _piled(self, zones, reach):
        """The rows `rasterize` yields for disjoint ``(chrom, start, end)`` zones."""

        aggregate = self.alignments.aggregate
        channels = [{} for _ in range(self.alignments.n_channels)]
        zones = [
            (chrom, max(0, start), min(end, self._lengths[chrom]))
            for chrom, start, end in zones
            if chrom in self._lengths
        ]
        zones = [zone for zone in zones if zone[1] < zone[2]]
        records = self._records(zones, reach)
        if records is None:
            return channels
        records = self._kept(records)
        oxbow = import_on_first_use("oxbow")
        members = oxbow.events(
            records,
            position=aggregate.position,
            start_shift=aggregate.start_shift,
            end_shift=aggregate.end_shift,
            spliced=aggregate.spliced,
            stranded=not aggregate.unstranded,
        )
        if aggregate.signal == COVERAGE_DELTAS:
            self._deltas(members, channels)
        else:
            self._counts(members, zones, channels)
        return channels

    def _records(self, zones, reach):
        """The records of every alignment reaching the widened zones, as one table, or ``None``."""

        oxbow = import_on_first_use("oxbow")
        pyarrow = import_on_first_use("pyarrow")
        handles = self._handles().setdefault("bams", {})
        tables = []
        for path, names in zip(self.alignments.paths, self._contigs):
            regions = [
                (chrom, max(0, start - reach), end + reach)
                for chrom, start, end in zones
                if chrom in names
            ]
            if not regions:
                continue
            bam = handles.get(path)
            if bam is None:
                bam = handles[path] = oxbow.BamFile(path)
            tables.append(
                bam.with_regions(oxbow.union(regions)).read(columns=list(_OXBOW_COLUMNS))
            )
        if not tables:
            return None
        return pyarrow.concat_tables(tables)

    def _kept(self, records):
        """The records the aggregate keeps, refusing one an unspliced span cannot cover."""

        oxbow = import_on_first_use("oxbow")
        pyarrow = import_on_first_use("pyarrow")
        compute = import_on_first_use("pyarrow.compute")
        aggregate = self.alignments.aggregate
        records = oxbow.filter(records, " && ".join(_oxbow_filters(aggregate)))
        if aggregate.position != "span" or aggregate.spliced:
            return records
        # A span from start to end cannot cover a record that skips
        # reference, which the whole pileup refuses where the record
        # starts inside its contig; one starting past it adds nothing.
        names, codes = _labels(records.column("chrom"))
        lengths = numpy.array(
            [self._lengths.get(name, -1) for name in names], dtype=numpy.int64
        )
        inside = records.column("start").to_numpy() < lengths[codes]
        cigar = records.column("cigar").combine_chunks()
        operations = compute.list_flatten(cigar).field("op")
        if pyarrow.types.is_dictionary(operations.type):
            # Compared by code, not as one string per operation.
            skip = operations.dictionary.to_pylist()
            hits = numpy.isin(
                operations.indices.to_numpy(zero_copy_only=False),
                [code for code, op in enumerate(skip) if op == "N"],
            )
        else:
            hits = (
                compute.equal(operations, "N")
                .to_numpy(zero_copy_only=False)
                .astype(bool)
            )
        skips = numpy.zeros(len(records), dtype=bool)
        skips[compute.list_parent_indices(cigar).to_numpy()[hits]] = True
        refused = skips & inside
        if refused.any():
            raise skipped_reference_error(
                int(refused.sum()),
                sorted({names[code] for code in codes[refused]}),
                "no window of {} was read".format(self.alignments),
            )
        return records.filter(pyarrow.array(inside))

    def _counts(self, members, zones, channels):
        """Add the members counted at every base of the zones to ``channels``, scaled."""

        oxbow = import_on_first_use("oxbow")
        pyarrow = import_on_first_use("pyarrow")
        aggregate = self.alignments.aggregate
        held = sorted({chrom for chrom, _, _ in zones})
        cells, _ = oxbow.rasterize(
            members,
            contigs=[(chrom, self._lengths[chrom]) for chrom in held],
            zones=pyarrow.table(
                {
                    "chrom": pyarrow.array(
                        [zone[0] for zone in zones], pyarrow.string()
                    ),
                    "start": pyarrow.array([zone[1] for zone in zones], pyarrow.int64()),
                    "end": pyarrow.array([zone[2] for zone in zones], pyarrow.int64()),
                }
            ),
            oob="clip",
            grid={"bin_size": 1},
            aggregates=["count"],
            group_by=[] if aggregate.unstranded else ["strand"],
            empty="omit",
            # A member past its contig's end, as a shifted position
            # can be, is cut to it on purpose; the report returns what
            # was cut or dropped rather than warning of it, and is not
            # used.
            report=True,
        )
        values = cells.column("count").to_numpy().astype(numpy.float64)
        values *= aggregate.scale_factor
        _add_rows(
            channels,
            cells,
            aggregate.unstranded,
            cells.column("start").to_numpy(),
            values,
        )

    def _deltas(self, members, channels):
        """Add the span members' coverage deltas to ``channels``, clamped to their contigs and unscaled."""

        aggregate = self.alignments.aggregate
        names, codes = _labels(members.column("chrom"))
        lengths = numpy.array(
            [self._lengths.get(name, -1) for name in names], dtype=numpy.int64
        )[codes]
        positions = numpy.concatenate(
            (
                numpy.minimum(members.column("start").to_numpy(), lengths),
                numpy.minimum(members.column("end").to_numpy(), lengths),
            )
        )
        deltas = numpy.concatenate((numpy.ones(len(members)), -numpy.ones(len(members))))
        _add_rows(
            channels,
            members,
            aggregate.unstranded,
            positions,
            deltas,
            repeat=2,
            summed=True,
        )


class _ScratchTrack(TrackSource):
    """A track piled up into a scratch directory, keyed by what it was piled up from.

    A scratch directory has a new name every time, so the track's path
    says nothing a later run can find again; what decides its contents
    is the `alignments_key` of what was piled up, and its channel.

    :param track: The track, as `quadrat.sources.TrackSource` takes it.
    :param key: The key to answer.
    """

    def __init__(self, track, key):
        super().__init__(track)
        self._key = key

    def key(self):
        """Return the key the track was given."""

        return self._key


def alignments_key(alignments, sequences):
    """Return a hash of everything that decides what an entry's tracks hold.

    Over-specified on purpose, because a stale entry would train on the wrong counts and say
    nothing. It holds the installed version of this package and
    `quadrat.MANIFEST_VERSION`, so an upgrade piles everything up
    again; every alignment's absolute path and its size and
    modification time, in the order given; each alignment's index's
    size and modification time, or that it has none; every field of
    the aggregate; and the reference, as `quadrat.cache.hash_reference`
    folds it in.

    :param alignments: The `Alignments`.
    :param sequences: The reference, as a `str`, `bytes` or
        `os.PathLike`.
    :returns: The key, as a hex `str`.
    :raises TypeError: if ``sequences`` is not a path.
    :raises FileNotFoundError: if an alignment does not exist.
    :raises OSError: for a reference `quadrat.cache.hash_reference`
        refuses.

    .. rubric:: Implementation notes

    An alignment is keyed by `quadrat.sources.file_stamp` rather than by
    its bytes. An alignment runs to tens of gigabytes, and hashing it
    on every call would cost a large fraction of the pileup the key
    exists to skip; a stat costs microseconds and catches every rewrite
    that does not restore the size and the modification time to the
    nanosecond. A track is keyed the same way, as
    `quadrat.sources.TrackSource.key` states.
    """

    reference = fspath_or_none(sequences)
    if reference is None:
        raise TypeError(
            "alignments_key hashes the reference it was given: sequences must "
            "be a str, bytes or os.PathLike, got {}.".format(type(sequences).__name__)
        )

    digest = hashlib.sha256()
    digest.update(_KEY_DOMAIN)
    digest.update(version("quadrat").encode())
    digest.update(str(MANIFEST_VERSION).encode())
    for path in alignments.paths:
        digest.update(os.path.abspath(path).encode())
        digest.update(file_stamp(path).encode())
        index = bam_index_path(path)
        digest.update(b"<no index>" if index is None else file_stamp(index).encode())
    digest.update(
        json.dumps(dataclasses.asdict(alignments.aggregate), sort_keys=True).encode()
    )
    hash_reference(digest, reference)
    return digest.hexdigest()


def managed_tracks(alignments, sequences, track_dir, verbose=False):
    """Return the tracks an `Alignments` piles up into, piling them up where absent.

    The entry is ``track_dir/<key>``, the key being `alignments_key`.
    Where a complete entry is there, its tracks are answered and no
    alignment is read. An entry is complete when its record names this
    key and every track passes `quadrat.require_complete`. Otherwise
    `quadrat.pileup_alignments` writes the tracks into a staging
    sibling, which is swapped in as the entry and recorded as complete
    only once every track is written, so an entry is never complete
    before every track is written. An entry is never authoritative: one
    that is missing or incomplete is piled up again.

    Concurrent calls for one entry pile it up once. A call that finds
    the entry complete answers it without a lock, so reading an entry
    needs no write access to ``track_dir``. One that does not takes an
    exclusive lock on ``track_dir/<key>.lock``, looks again, and holds
    the lock until after it commits, so a second call waits for the
    first and then finds the entry complete. The lock is a ``flock``,
    which serialises processes on one host and on a filesystem that
    honours it.

    :param alignments: The `Alignments`.
    :param sequences: The reference, as `quadrat.pileup_alignments`
        takes it.
    :param track_dir: The managed track directory, as a `str`. Created
        if absent.
    :param verbose: Reaches `quadrat.pileup_alignments` unchanged.
    :returns: The entry's track directories, in channel order, as a
        `list` of `str`.
    :raises OSError: on a miss, if ``track_dir`` cannot be created, or
        the entry cannot be locked, staged or committed there, with no
        entry committed.
    :raises: whatever `alignments_key` or `quadrat.pileup_alignments`
        raises, with no entry committed.
    """

    key = alignments_key(alignments, sequences)
    root = os.path.join(track_dir, key)
    paths = track_paths(os.path.join(root, _TRACK_NAME), alignments.aggregate.unstranded)
    # Without the lock first, as the docstring states.
    if _is_complete(root, key, paths):
        return paths
    os.makedirs(track_dir, exist_ok=True)
    with open(root + ".lock", "a") as lock:
        # Released when the file closes, on every exit from the block.
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _is_complete(root, key, paths):
            return paths
        staging = stage_directory(root)
        try:
            pileup_alignments(
                list(alignments.paths),
                sequences,
                os.path.join(staging, _TRACK_NAME),
                aggregate=alignments.aggregate,
                verbose=verbose,
            )
            commit_directory(
                root,
                staging,
                {
                    "version": MANIFEST_VERSION,
                    "files": {},
                    "key": key,
                    "alignments": [os.path.abspath(path) for path in alignments.paths],
                    "aggregate": dataclasses.asdict(alignments.aggregate),
                },
            )
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return paths


def _zones(chroms, starts, ends, touching=False):
    """Yield ``(asked, zone)``: the windows merged where they overlap, in contig and start order.

    ``asked`` is the merged windows' places in the request and ``zone``
    their ``(chrom, start, end)``. Where ``touching``, windows that
    only meet are merged too.
    """

    chroms = numpy.asarray(chroms, dtype=str)
    starts = numpy.asarray(starts, dtype=numpy.int64)
    ends = numpy.asarray(ends, dtype=numpy.int64)
    asked, zone = [], None
    for place in numpy.lexsort((starts, chroms)).tolist():
        chrom, start, end = str(chroms[place]), int(starts[place]), int(ends[place])
        if (
            zone is not None
            and zone[0] == chrom
            and (start < zone[2] or touching and start == zone[2])
        ):
            zone[2] = max(zone[2], end)
        else:
            if zone is not None:
                yield asked, tuple(zone)
            asked, zone = [], [chrom, start, end]
        asked.append(place)
    if zone is not None:
        yield asked, tuple(zone)


def _oxbow_filters(aggregate):
    """The aggregate's record filter, clause for clause as `quadrat.pileup.sql.record_filters` states it, in oxbow2's expression language.

    :returns: A `list` of oxbow2 boolean expressions, as `str`, to be
        joined with ``&&``.
    """

    clauses = ["(flags & 4) == 0"]
    if aggregate.exclude_flags:
        clauses.append("(flags & {}) == 0".format(aggregate.exclude_flags))
    if aggregate.require_flags:
        clauses.append("(flags & {r}) == {r}".format(r=aggregate.require_flags))
    if aggregate.min_mapq:
        clause = "mapping_quality >= {}".format(aggregate.min_mapq)
        if _MAPQ_UNAVAILABLE >= aggregate.min_mapq:
            clause = "(mapping_quality is null || {})".format(clause)
        clauses.append(clause)
    # The language has no abs, so each bound on the template length's
    # magnitude is written as a two-sided test.
    if aggregate.min_template_length:
        clauses.append(
            "(template_length >= {m} || template_length <= -{m})".format(
                m=aggregate.min_template_length
            )
        )
    if aggregate.max_template_length is not None:
        clauses.append(
            "(template_length <= {m} && template_length >= -{m})".format(
                m=aggregate.max_template_length
            )
        )
    if aggregate.position == "midpoint":
        clauses.append("template_length > 0")
    return clauses


def _labels(column):
    """A string column's distinct values held and each row's code into them, as ``(names, codes)``.

    A dictionary column's dictionary may hold a value more than once,
    as oxbow2's kernel leaves one concatenated from several tables, and
    values no row holds, as oxbow2 gives a BAM's every contig its
    header names, so its codes are mapped onto the distinct values the
    rows hold.
    """

    pyarrow = import_on_first_use("pyarrow")
    if isinstance(column, pyarrow.ChunkedArray):
        column = column.combine_chunks()
    if not pyarrow.types.is_dictionary(column.type):
        column = column.dictionary_encode()
    # Only the dictionary's entries the rows use are decoded, so the
    # cost is the rows', not the header's.
    used, codes = numpy.unique(
        column.indices.to_numpy(zero_copy_only=False), return_inverse=True
    )
    names, distinct = numpy.unique(
        numpy.asarray(column.dictionary.take(used).to_pylist(), dtype=object).astype(
            str
        ),
        return_inverse=True,
    )
    return names.tolist(), distinct.astype(numpy.int64)[codes.ravel()]


def _add_rows(channels, table, unstranded, positions, values, repeat=1, summed=False):
    """Split rows by channel and contig into ``channels``, ascending by position.

    ``table`` gives each row's ``chrom`` and, where not ``unstranded``,
    its ``strand``, ``+`` the first channel and ``-`` the second;
    ``positions`` and ``values`` hold ``repeat`` entries a row, one run
    of rows after another. Where ``summed``, values at one position are
    added and a sum of zero is dropped; otherwise positions are distinct.
    """

    names, codes = _labels(table.column("chrom"))
    channel = numpy.zeros(len(codes), dtype=numpy.int64)
    if not unstranded and len(codes):
        strands, strand_codes = _labels(table.column("strand"))
        channel = (numpy.array(strands, dtype=object) == "-")[strand_codes].astype(
            numpy.int64
        )
    codes = numpy.tile(codes, repeat)
    channel = numpy.tile(channel, repeat)
    if not len(codes):
        return
    # One sort by channel, contig and position, cut where the first two
    # change, rather than a pass over every row per channel and contig.
    order = numpy.lexsort((positions, codes, channel))
    keys = channel[order] * len(names) + codes[order]
    for run in numpy.split(order, numpy.flatnonzero(numpy.diff(keys)) + 1):
        at, value = positions[run].astype(numpy.int64), values[run]
        if summed:
            at, inverse = numpy.unique(at, return_inverse=True)
            value = numpy.bincount(inverse, weights=value, minlength=len(at))
            kept = value != 0
            at, value = at[kept], value[kept]
            if not len(at):
                continue
        held = channels[int(channel[run[0]])]
        held[names[int(codes[run[0]])]] = (at, value.astype(numpy.float64))


def _region_contigs(alignments):
    """Return the contigs each alignment's header names, refusing what no read by region can read.

    What `EngineRegions` and `OxbowRegions` refuse when they are made,
    and in this order, before either reads anything.

    :param alignments: The `Alignments`.
    :returns: A `tuple`, one `frozenset` of contig names per path.
    :raises ValueError: if the aggregate counts midpoints with no
        ``max_template_length``, so nothing bounds how far from a
        window a fragment's record can sit; or if an alignment's header
        cannot be read as a BAM's, which a read by region needs, to
        know the contigs it may ask for.
    :raises FileNotFoundError: if an alignment does not exist, or has
        no index, which a read by region needs.
    """

    aggregate = alignments.aggregate
    if aggregate.position == "midpoint" and aggregate.max_template_length is None:
        raise ValueError(
            "Reading midpoints by region needs Aggregate.max_template_length, "
            "which bounds how far from a window a fragment's record can sit; "
            "{} gives none. Set it, e.g., to the longest fragment you "
            "mean to count.".format(alignments)
        )
    contigs = []
    for path in alignments.paths:
        if not os.path.exists(path):
            raise FileNotFoundError("No alignment at {!r}.".format(path))
        if bam_index_path(path) is None:
            raise FileNotFoundError(
                "Reading alignments by region needs an index, and {!r} has "
                "none; index it, e.g., with samtools index.".format(path)
            )
        names = bam_contigs(path)
        if names is None:
            raise ValueError(
                "Reading alignments by region needs a BAM whose header "
                "names its contigs, and the header of {!r} cannot be read "
                "as one.".format(path)
            )
        contigs.append(frozenset(names))
    return tuple(contigs)


def _reach(aggregate):
    """How far, in bases, a position the aggregate counts can lie from its record, plus one."""

    return (
        abs(aggregate.start_shift)
        + abs(aggregate.end_shift)
        + (aggregate.max_template_length if aggregate.position == "midpoint" else 0)
        + 1
    )


def _is_complete(root, key, paths):
    """Whether ``root`` is a committed entry for ``key`` whose every track is complete."""

    record = read_manifest(root)
    if record is None or record.get("key") != key:
        return False
    try:
        for path in paths:
            require_complete(path)
    except ValueError:
        return False
    return True
