"""Build quadrat's training loader over a dataset.json manifest's BAMs.

`build_loader` is `quadrat.loader.build_training_loader` over the first
channels of an assay, each given as a signal source, with one of the
loader's cache choices. A loader is named by the two, ``<source>+<cache>``:

- the source is one of `loaders.SOURCES`: ``whole``, each BAM a
  `quadrat.managed.Alignments` under the assay's `quadrat.pileup.Aggregate`,
  piled up genome-wide into tracks before anything is read; ``regions``,
  the same alignments piled up by region as windows are read, through the
  package's default reader, or ``regions[oxbow]``, through
  `quadrat.managed.OxbowRegions`, which needs oxbow2; or
  ``bigwig``, the bigWigs the manifest lists for the assay;
- the cache is one of `loaders.CACHES`: ``on``, each window kept at its
  first read in a store every worker shares; ``warm``, the same store
  filled with every kept window by the loader's ``warm()`` before the
  first batch; or ``off``, every fetch read from the sources.

Three pairings keep the names they have always had, in `loaders.LOADERS`:
``pileup`` (``whole+warm``), ``dynamic_cached`` (``regions+on``) and
``dynamic`` (``regions+off``).

With one seed, loaders over sources holding the same signal draw the same
batches, byte for byte, whatever the cache, which check_parity.py checks
before anything is timed.

The inputs come from a ``dataset.json`` manifest (see README.md), so the
synthetic dataset can be swapped for a real one.

`BamWindowReader` (pysam) and `PolarsBioWindowReader` (one GIQL query per
BAM per window, through quadrat's engine) are the benchmark's first
per-window readers. They stay as references: `build_bam_loader` puts either
behind the same sampler and dataset, as the ``bam`` and ``polarsbio``
loaders of the grid, and check_parity.py can hold the pileup against them.
They cannot drop outlier peaks, so they may hold a few more peaks than the
package's loader does.
"""

import json
import os
import re

import numpy
import torch
from loaders import CACHES, READERS, REFERENCES, loader_spec, source_spec

from quadrat._engine import engine, import_on_first_use, transpile_intervals
from quadrat.alignments import register_alignments
from quadrat.cache import joint_windows
from quadrat.dataset import LocusDataset
from quadrat.loader import (
    _IGNORED_RESIDUES,
    MAX_FETCH_BYTES,
    RechunkedLoader,
    auto_fetch_size,
    build_training_loader,
    sample_nbytes,
)
from quadrat.loci import readable_windows
from quadrat.managed import Alignments, OxbowRegions
from quadrat.pileup import Aggregate
from quadrat.rules import as_jitter
from quadrat.sampling import PeakNegativeMixSampler
from quadrat.stores import ProcessLocalHandles, SequenceStore

try:
    import pysam
except ImportError:
    # The pysam reference reader needs it and nothing else here does, so
    # the package's own loaders run without it.
    pysam = None

#: How far before a window a record can sit and still put its midpoint in
#: it, where the aggregate sets no template-length ceiling.
DEFAULT_MAX_FRAGMENT = 1000

# CIGAR operations that consume reference: M, D, N, =, X. N is a skipped run.
_REF_OPS = (0, 2, 3, 7, 8)
_SKIP = 3

#: A region the GIQL template is transpiled with, then replaced per window.
_TEMPLATE_REGION = ("chrTEMPLATE", 111111111, 222222222)

_OPS = {"M": 0, "I": 1, "D": 2, "N": 3, "S": 4, "H": 5, "P": 6, "=": 7, "X": 8}

_CIGAR = re.compile(r"(\d+)([MIDNSHP=X])")


class BamWindowReader(ProcessLocalHandles):
    """Signal for a set of windows, read from BAMs one window at a time.

    One channel per BAM where the aggregate is unstranded, else two, ``+``
    then ``-``, in BAM order, as `quadrat.managed.Alignments` lays them out.

    :param bams: The BAM paths, each coordinate-sorted and indexed.
    :param aggregate: The `quadrat.pileup.Aggregate` every BAM is read under.
    :param chroms: Each window's contig, one per row.
    :param sig_starts: Each window's ``sig_start``: the base a jitter of 0
        reads first, as `quadrat.loci.load_windows` writes it in the
        window frame.
    """

    def __init__(self, bams, aggregate, chroms, sig_starts):
        self.bams = [os.fspath(b) for b in bams]
        self.aggregate = aggregate
        names, codes = numpy.unique(
            numpy.asarray(chroms, dtype=str), return_inverse=True
        )
        self._names = tuple(str(n) for n in names)
        self._codes = codes.astype(numpy.int32)
        self._starts = numpy.asarray(sig_starts, dtype=numpy.int64)
        self._stranded = not aggregate.unstranded
        a = aggregate
        if a.position == "midpoint":
            reach = a.max_template_length or DEFAULT_MAX_FRAGMENT
        else:
            reach = 0
        self._pad = reach + abs(a.start_shift) + abs(a.end_shift) + 1
        self._local = None

    @property
    def n_channels(self):
        return len(self.bams) * (2 if self._stranded else 1)

    @property
    def n_windows(self):
        return len(self._starts)

    def windows(self, indices, jitters, length, reverse_complements, perm=None):
        """`window` per draw, the reader interface `LocusDataset` reads a fetch through."""

        return [
            self.window(index, jitter, length, mirrored, perm)
            for index, jitter, mirrored in zip(indices, jitters, reverse_complements)
        ]

    def window(self, index, jitter, length, reverse_complement=False, perm=None):
        index = int(index)
        if index < 0 or index >= len(self._starts):
            raise IndexError("window {} of {}".format(index, len(self._starts)))
        chrom = self._names[self._codes[index]]
        lo = int(self._starts[index]) + int(jitter)
        hi = lo + int(length)
        out = numpy.zeros((self.n_channels, length), dtype=numpy.float32)
        step = 2 if self._stranded else 1
        for b, handle in enumerate(self._files()):
            self._read(handle, chrom, lo, hi, out[b * step : (b + 1) * step])
        if reverse_complement:
            # The permutation is its own inverse, so gathering by it puts each
            # channel where the cache's scatter would.
            out = out[:, ::-1] if perm is None else out[numpy.asarray(perm)][:, ::-1]
            out = numpy.ascontiguousarray(out)
        return torch.from_numpy(out)

    def _files(self):
        local = self._handles()
        files = local.get("files")
        if files is None:
            files = local["files"] = [pysam.AlignmentFile(b, "rb") for b in self.bams]
        return files

    def _read(self, handle, chrom, lo, hi, out):
        a = self.aggregate
        length = hi - lo
        span = a.position == "span"
        if span:
            # Coverage as a difference array per strand, summed at the end.
            delta = numpy.zeros((out.shape[0], length + 1), dtype=numpy.int64)
        else:
            points, strands = [], []
        exclude, require = a.exclude_flags, a.require_flags
        lo_tlen, hi_tlen = a.min_template_length, a.max_template_length
        ss, es = a.start_shift, a.end_shift
        stranded = self._stranded

        for r in handle.fetch(chrom, max(0, lo - self._pad), hi + self._pad):
            flag = r.flag
            if flag & 4 or flag & exclude or (flag & require) != require:
                continue
            if r.mapping_quality < a.min_mapq:
                continue
            tlen = r.template_length
            if lo_tlen and abs(tlen) < lo_tlen:
                continue
            if hi_tlen is not None and abs(tlen) > hi_tlen:
                continue
            forward = not flag & 16
            s = r.reference_start + ss
            e = r.reference_end + es
            if span:
                row = 0 if (forward or not stranded) else 1
                if a.spliced:
                    blocks = _covered_blocks(r.reference_start, r.cigartuples)
                else:
                    blocks = ((s, e),)
                for bs, be in blocks:
                    bs, be = max(bs, lo), min(be, hi)
                    if be > bs:
                        delta[row, bs - lo] += 1
                        delta[row, be - lo] -= 1
                continue
            if a.position == "five_prime":
                p = s if forward else e - 1
            elif a.position == "three_prime":
                p = e - 1 if forward else s
            else:  # midpoint, from the mate with the positive template length
                if tlen <= 0:
                    continue
                p = (s if forward else e - tlen) + (tlen - 1) // 2
            if lo <= p < hi:
                points.append(p - lo)
                strands.append(0 if (forward or not stranded) else 1)

        if span:
            out += numpy.cumsum(delta[:, :length], axis=1).astype(
                numpy.float32
            ) * numpy.float32(a.scale_factor)
        elif points:
            numpy.add.at(out, (numpy.asarray(strands), numpy.asarray(points)), 1.0)
            if a.scale_factor != 1:
                out *= numpy.float32(a.scale_factor)


class PolarsBioWindowReader(BamWindowReader):
    """`BamWindowReader`, reading each window through quadrat's engine.

    The naive form: one query per BAM per window, the window given as a GIQL
    ``INTERSECTS`` predicate, which transpiles to a contig equality, which
    reaches the BAM index, and a range on ``start`` and ``end``, which does
    not, so each query reads its window's contig from the first base, as
    `quadrat.managed.EngineRegions` states of a range on ``end``. The query returns the records' columns and
    the `Aggregate` rules are applied to them in numpy, as the pysam reader
    applies them record by record. Tables are registered once per process,
    on first use, so no engine starts before a worker forks.
    """

    def _files(self):
        local = self._handles()
        tables = local.get("tables")
        if tables is None:
            pb = engine()
            names = register_alignments(self.bams)
            chrom, lo, hi = _TEMPLATE_REGION
            templates = [
                transpile_intervals(
                    'SELECT start, "end", flags, mapping_quality, template_length, '
                    "cigar FROM {} WHERE interval INTERSECTS '{}:{}-{}'".format(
                        name, chrom, lo, hi
                    ),
                    (name, "start", "end"),
                )
                for name in names
            ]
            tables = local["tables"] = (pb, templates)
        pb, templates = tables
        return [(pb, t) for t in templates]

    def _read(self, handle, chrom, lo, hi, out):
        pb, template = handle
        a = self.aggregate
        chrom_t, lo_t, hi_t = _TEMPLATE_REGION
        q = (
            template.replace(chrom_t, chrom)
            .replace(str(lo_t), str(max(0, lo - self._pad)))
            .replace(str(hi_t), str(hi + self._pad))
        )
        frame = pb.sql(q).collect()
        if frame.height == 0:
            return
        start = frame["start"].to_numpy().astype(numpy.int64)
        end = frame["end"].to_numpy().astype(numpy.int64)
        flags = frame["flags"].to_numpy().astype(numpy.int64)
        mapq = frame["mapping_quality"].to_numpy().astype(numpy.int64)
        tlen = frame["template_length"].to_numpy().astype(numpy.int64)
        keep = (flags & 4) == 0
        if a.exclude_flags:
            keep &= (flags & a.exclude_flags) == 0
        if a.require_flags:
            keep &= (flags & a.require_flags) == a.require_flags
        if a.min_mapq:
            keep &= mapq >= a.min_mapq
        if a.min_template_length:
            keep &= numpy.abs(tlen) >= a.min_template_length
        if a.max_template_length is not None:
            keep &= numpy.abs(tlen) <= a.max_template_length
        if a.position == "midpoint":
            keep &= tlen > 0
        forward = (flags & 16) == 0
        row = numpy.where(forward | (not self._stranded), 0, 1)
        s = start + a.start_shift
        e = end + a.end_shift
        length = hi - lo
        if a.position == "span":
            delta = numpy.zeros((out.shape[0], length + 1), dtype=numpy.int64)
            if a.spliced:
                cigars = frame["cigar"].to_list()
                for i in numpy.flatnonzero(keep):
                    for bs, be in _covered_blocks(
                        int(start[i]), _parse_cigar(cigars[i])
                    ):
                        bs, be = max(bs, lo), min(be, hi)
                        if be > bs:
                            delta[row[i], bs - lo] += 1
                            delta[row[i], be - lo] -= 1
            else:
                bs = numpy.clip(s[keep], lo, hi) - lo
                be = numpy.clip(e[keep], lo, hi) - lo
                live = be > bs
                numpy.add.at(delta, (row[keep][live], bs[live]), 1)
                numpy.add.at(delta, (row[keep][live], be[live]), -1)
            out += numpy.cumsum(delta[:, :length], axis=1).astype(
                numpy.float32
            ) * numpy.float32(a.scale_factor)
            return
        if a.position == "five_prime":
            p = numpy.where(forward, s, e - 1)
        elif a.position == "three_prime":
            p = numpy.where(forward, e - 1, s)
        else:
            p = numpy.where(forward, s, e - tlen) + (tlen - 1) // 2
        keep &= (p >= lo) & (p < hi)
        if keep.any():
            numpy.add.at(out, (row[keep], p[keep] - lo), 1.0)
            if a.scale_factor != 1:
                out *= numpy.float32(a.scale_factor)


def load_dataset(path):
    """Read a dataset.json, with its paths made absolute."""

    with open(path) as f:
        ds = json.load(f)
    root = os.path.dirname(os.path.abspath(path))
    for key in ("reference", "peaks", "negatives"):
        ds[key] = os.path.join(root, ds[key])
    ds["bams"] = {k: [os.path.join(root, p) for p in v] for k, v in ds["bams"].items()}
    # Optional: per assay, one entry per channel, a path or, for a stranded
    # assay, its ``[plus, minus]`` pair.
    ds["bigwigs"] = {
        assay: [
            os.path.join(root, entry)
            if isinstance(entry, str)
            else [os.path.join(root, p) for p in entry]
            for entry in entries
        ]
        for assay, entries in ds.get("bigwigs", {}).items()
    }
    return ds


def assay_inputs(ds, assay, channels):
    """The first ``channels`` BAMs of the assay's family, and its Aggregate."""

    spec = ds["assays"][assay]
    pool = ds["bams"][spec["family"]]
    if channels > len(pool):
        raise SystemExit(
            "{} channels asked of the {} family, which holds {} BAMs".format(
                channels, spec["family"], len(pool)
            )
        )
    return pool[:channels], Aggregate(**spec["aggregate"])


def assay_sources(ds, assay, channels, source, track_dir=None):
    """The assay's first ``channels`` channels as the loader's ``signals``, read as ``source``.

    ``track_dir`` is where a ``whole`` source keeps the tracks it piles up,
    or ``None`` for the package's default.
    """

    if source == "bigwig":
        listed = ds["bigwigs"].get(assay, [])
        if channels > len(listed):
            raise SystemExit(
                "{} bigWig channels asked of the {} assay, for which the "
                "manifest lists {}".format(channels, assay, len(listed))
            )
        return listed[:channels]
    bams, aggregate = assay_inputs(ds, assay, channels)
    kind, reader = source_spec(source)
    return [
        Alignments(
            paths=b,
            aggregate=aggregate,
            rasterize=kind,
            reader={None: None, "oxbow": OxbowRegions}[reader],
            track_dir=track_dir if kind == "whole" else None,
        )
        for b in bams
    ]


def missing_reader(loader):
    """Why the reader a loader's name gives cannot be made here, or ``None`` where it can."""

    if loader in REFERENCES:
        return None
    _, reader = source_spec(loader_spec(loader)[0])
    if reader is None:
        return None
    try:
        import_on_first_use(READERS[reader])
    except ImportError as error:
        return str(error)
    return None


def build_loader(
    ds,
    assay,
    channels,
    num_workers,
    loader="pileup",
    random_state=0,
    batch_size=None,
    track_dir=None,
    **kwargs,
):
    """quadrat's loader over the assay's first ``channels`` channels, as ``loader`` names it."""

    source, cache = loader_spec(loader)
    built = build_training_loader(
        signals=assay_sources(ds, assay, channels, source, track_dir),
        pin_memory=False,
        cache=CACHES[cache],
        **_common(ds, num_workers, random_state, batch_size),
        **kwargs,
    )
    if cache == "warm":
        built.warm()
    return built


def reference_reader(name):
    """The reference reader class a name in `loaders.REFERENCES` gives: ``"bam"`` (pysam) or ``"polarsbio"``."""

    return {"bam": BamWindowReader, "polarsbio": PolarsBioWindowReader}[name]


def build_bam_loader(
    ds, assay, channels, num_workers, random_state=0, batch_size=None, reader="bam"
):
    """The per-window loader: the same draws, with signal read from the BAMs.

    ``reader`` picks how a window is read: ``"bam"`` (`BamWindowReader`, pysam)
    or ``"polarsbio"`` (`PolarsBioWindowReader`, quadrat's engine). The
    polars-bio reader fetches one training batch at a time, since a fetch
    the auto size picks would take minutes to warm up at its rate.
    """

    bams, aggregate = assay_inputs(ds, assay, channels)
    c = _common(ds, num_workers, random_state, batch_size)
    jitter = as_jitter(c["max_jitter"])

    def readable(loci, widening):
        windows, keep = readable_windows(
            loci,
            c["sequences"],
            c["in_window"],
            c["out_window"],
            chroms=c["chroms"],
            max_jitter=widening,
        )
        return windows.filter(keep)

    peak_windows = readable(c["peaks"], jitter)
    negative_windows = readable(c["negatives"], 0)
    joint = joint_windows(peak_windows, negative_windows)
    kind = reference_reader(reader)
    reader_name, reader = (
        reader,
        kind(bams, aggregate, joint["chrom"].to_list(), joint["sig_start"].to_numpy()),
    )
    groups = [2 if not aggregate.unstranded else 1] * len(bams)

    sampler = PeakNegativeMixSampler(
        n_peaks=len(peak_windows),
        n_negatives=len(negative_windows),
        negative_ratio=c["negative_ratio"],
        max_jitter=jitter,
        reverse_complement=True,
        shuffle=True,
        random_state=random_state,
    )
    dataset = LocusDataset(
        peak_windows,
        negative_windows,
        SequenceStore(c["sequences"], ignore=_IGNORED_RESIDUES),
        reader,
        c["in_window"],
        c["out_window"],
        signal_groups=groups,
        sampler=sampler,
    )
    step = c["batch_size"]
    fetch = auto_fetch_size(
        len(sampler),
        step,
        num_workers,
        sample_nbytes(dataset),
        max_fetch_bytes=MAX_FETCH_BYTES,
    )
    if reader_name == "polarsbio":
        fetch = step
    loader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=int(fetch),
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )
    return RechunkedLoader(loader, step)


def _covered_blocks(start, cigar):
    """The reference a spliced record covers: its span less each N run."""

    blocks, at, open_at = [], start, start
    for op, n in cigar:
        if op not in _REF_OPS:
            continue
        if op == _SKIP:
            if at > open_at:
                blocks.append((open_at, at))
            at += n
            open_at = at
        else:
            at += n
    if at > open_at:
        blocks.append((open_at, at))
    return blocks


def _common(ds, num_workers, random_state, batch_size):
    return dict(
        peaks=ds["peaks"],
        negatives=ds["negatives"],
        sequences=ds["reference"],
        chroms=ds.get("chroms"),
        in_window=ds["in_window"],
        out_window=ds["out_window"],
        max_jitter=ds["max_jitter"],
        negative_ratio=ds.get("negative_ratio", 0.25),
        random_state=random_state,
        num_workers=num_workers,
        batch_size=batch_size or ds["batch_size"],
    )


def _parse_cigar(text):
    """A CIGAR string as pysam's ``cigartuples``: ``[(op, length), ...]``."""

    return [(_OPS[op], int(n)) for n, op in _CIGAR.findall(text)]
