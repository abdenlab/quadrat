"""Synthetic genomics inputs for the test suite.

Not a ``test_`` module, so pytest does not collect it. Everything here
is a plain function taking an output path and the geometry to render at
it, so one builder serves every fixture that needs that shape of input
rather than each fixture carrying its own copy.

`pysam` and `polars` are imported under a guard, so this module
imports without either. figwig, a base dependency, is not.
"""

import gzip
import json
import os
import random
import struct

import figwig
import numpy

try:
    import polars
except ImportError:
    # Left unbound rather than re-raised, because ``conftest`` imports
    # this module for every test module and the tests that build a
    # track skip without polars rather than fail to collect.
    polars = None

try:
    import pysam
except ImportError:
    # Left unbound rather than re-raised, because the suite's `pysam`
    # fixture owns the skip and nothing reaches a builder below without
    # requesting it.
    pysam = None


def write_fasta(
    path, chrom_sizes, *, seed=0, soft_mask=(), n_runs=(), index=False, line_width=60
):
    """Write a random FASTA over ``chrom_sizes`` and return its path.

    ``soft_mask`` and ``n_runs`` are iterables of ``(chrom, start,
    stop)`` half-open intervals, lowercased and replaced with ``N``
    respectively, so masked sequence is something a caller can ask for
    rather than something a real reference happens to carry. An
    interval running past either end of its contig is clipped to it,
    and every contig is written at exactly its declared length. Where
    the two overlap ``n_runs`` wins, so a position in both reads as an
    upper-case ``N`` rather than a lower-case base.

    ``index`` writes a ``.fai`` beside the file. It needs pysam, so it
    is off by default.

    .. rubric:: Implementation notes

    Both coordinates are clamped at both ends rather than left to
    slice truncation, which diverges from the stated contract at every
    negative one. A negative start truncates to an empty slice, so
    ``bases[-5:3]`` would mask nothing instead of masking from the
    contig's start; a negative stop is instead counted back from the
    end, so ``bases[0:-10]`` is a slice of almost the whole contig —
    which lowercases positions no interval named and, where the
    replacement is built from the clamped width rather than from the
    slice, deletes bases from a contig whose length is a guarantee.

    The masks are applied in the order the contract states rather than
    merged, so the precedence is the loop order and nothing has to
    reconcile an overlap. A caller wanting the other precedence has
    both inputs and can subtract.
    """

    rng = random.Random(seed)
    sequences = {}
    for chrom, size in chrom_sizes.items():
        sequences[chrom] = [rng.choice("ACGT") for _ in range(size)]

    # Both loops clip to the contig; see this function's docstring.
    for chrom, start, stop in soft_mask:
        bases = sequences[chrom]
        start = min(max(start, 0), len(bases))
        stop = min(max(stop, 0), len(bases))
        bases[start:stop] = [base.lower() for base in bases[start:stop]]
    for chrom, start, stop in n_runs:
        bases = sequences[chrom]
        start = min(max(start, 0), len(bases))
        stop = min(max(stop, 0), len(bases))
        bases[start:stop] = ["N"] * max(0, stop - start)

    with open(path, "w") as handle:
        for chrom, size in chrom_sizes.items():
            handle.write(">{}\n".format(chrom))
            bases = "".join(sequences[chrom])
            for offset in range(0, size, line_width):
                handle.write(bases[offset : offset + line_width] + "\n")

    if index:
        pysam.faidx(path)
    return path


def alignment_header(chrom_sizes):
    """Build a coordinate-sorted header over ``chrom_sizes``.

    A contig the reference does not declare is accepted without
    complaint, so a header-versus-reference mismatch is constructible.
    """

    return pysam.AlignmentHeader.from_dict(
        {
            "HD": {"VN": "1.6", "SO": "coordinate"},
            "SQ": [{"SN": chrom, "LN": size} for chrom, size in chrom_sizes.items()],
        }
    )


def aligned_read(header, name, chrom, pos, cigar="20M", flag=0, mapq=30):
    """Build one aligned segment with a dummy query and qualities.

    ``chrom=None`` builds an unplaced record: no reference id and no
    start, but the CIGAR it was given either way. Query length follows
    the CIGAR, so soft clips and deletions stay self-consistent, and
    falls back to 20 bases for a CIGAR that consumes no query at all.

    A ``chrom`` the header does not declare builds a half-placed
    record: no reference id, because the header resolves an unknown
    contig to one, while the start and the CIGAR are kept. That is how
    a header-versus-reference mismatch reaches a reader.
    """

    read = pysam.AlignedSegment(header)
    read.query_name = name
    read.flag = flag
    if chrom is None:
        read.reference_id = -1
        read.reference_start = -1
    else:
        read.reference_id = header.get_tid(chrom)
        read.reference_start = pos
    read.cigarstring = cigar

    length = read.infer_query_length() or 20
    read.query_sequence = "A" * length
    read.query_qualities = pysam.qualitystring_to_array("I" * length)
    read.mapping_quality = mapq
    return read


def write_bam(path, reads, header):
    """Sort ``reads`` into ``path``, index it, and return the path.

    The file is coordinate-sorted and indexed on return whatever order
    the reads arrive in, and no intermediate survives beside it.

    .. rubric:: Implementation notes

    Written unsorted and sorted afterwards rather than sorted in
    memory, because the index is what the sort exists to make valid,
    and a BAM whose order disagrees with its index is a failure mode
    worth being unable to produce by accident.
    """

    staging = path + ".unsorted.bam"
    with pysam.AlignmentFile(staging, "wb", header=header) as out:
        for read in reads:
            out.write(read)
    pysam.sort("-o", path, staging)
    pysam.index(path)
    os.remove(staging)
    return path


def write_random_bam(path, header, chrom_sizes, *, n_reads=40, seed=0, read_length=20):
    """Write a BAM of ``n_reads`` randomly placed records, half per strand.

    Every contig holds at least one read once ``n_reads`` reaches the
    contig count and, once ``n_reads`` exceeds it, the first contig
    holds more than any other, so a per-contig count is not the same
    number everywhere. A read may start anywhere a record of
    ``read_length`` still ends inside its contig, so no stretch of a
    contig is systematically uncovered.

    Raises `ValueError` for a contig shorter than ``read_length``, which
    cannot hold a read at all without running past the end the header
    declares.

    .. rubric:: Implementation notes

    The skew is deliberate: a uniform draw over contigs would satisfy
    neither the per-contig floor nor the unevenness, and a suite that
    splits work per contig needs both at once to be worth testing
    against.
    """

    rng = random.Random(seed)
    chroms = list(chrom_sizes)
    short = [chrom for chrom in chroms if chrom_sizes[chrom] < read_length]
    if short:
        raise ValueError(
            "contig shorter than the read length of {}: {}".format(
                read_length, ", ".join(short)
            )
        )

    reads = []
    for index in range(n_reads):
        if index < len(chroms):
            chrom = chroms[index]
        else:
            offset = index - len(chroms)
            chrom = chroms[0] if offset % 3 else chroms[(offset // 3) % len(chroms)]
        span = chrom_sizes[chrom] - read_length + 1
        reads.append(
            aligned_read(
                header,
                "r{}".format(index),
                chrom,
                rng.randrange(0, span),
                cigar="{}M".format(read_length),
                flag=16 if index % 2 else 0,
            )
        )
    return write_bam(path, reads, header)


def mate_pair(header, name, chrom, left, length, positive, flags=(0, 0), mapq=(30, 30)):
    """Return the two records of one pair spanning ``length`` bases from ``left``.

    The forward mate's 5' end is ``left`` and the reverse mate's is the
    fragment's last base, each record 20 bases long, so the template
    length is the distance between the two 5' ends, inclusive.
    ``positive`` names the mate carrying the positive template length,
    ``"forward"`` or ``"reverse"``, whatever their order by position.
    """

    right = left + length - 1
    forward = aligned_read(
        header, name, chrom, left, "20M", 0x1 | 0x40 | flags[0], mapq=mapq[0]
    )
    reverse = aligned_read(
        header,
        name,
        chrom,
        right - 19,
        "20M",
        0x1 | 0x80 | 0x10 | flags[1],
        mapq=mapq[1],
    )
    sign = 1 if positive == "forward" else -1
    forward.template_length = sign * length
    reverse.template_length = -sign * length
    return [forward, reverse]


def write_mixed_pairs(path, chrom_sizes):
    """Write pairs and unpaired records of every shape the filter and the rules judge.

    Sixty pairs over ``chr1`` and ``chr2``, both of which ``chrom_sizes``
    names, of seeded
    fragment lengths from 20 to 199, with the positive template length
    on a seeded mate, a seeded flag from the default exclusion mask or
    none on each mate, and a seeded mapping quality; and ten unpaired
    records with no template length on ``chr1``, which must be at least
    1,000 bases. Every record is unspliced, so its span is the
    bases it aligns. Returns the path, sorted and indexed.
    """

    rng = random.Random(11)
    header = alignment_header(chrom_sizes)
    extras = [0, 0, 0, 0, 0x100, 0x200, 0x400, 0x800]
    reads = []
    for index in range(60):
        chrom = "chr1" if index % 3 else "chr2"
        length = rng.randrange(20, 200)
        reads += mate_pair(
            header,
            "pair{}".format(index),
            chrom,
            rng.randrange(0, chrom_sizes[chrom] - length + 1),
            length,
            rng.choice(["forward", "reverse"]),
            flags=(rng.choice(extras), rng.choice(extras)),
            mapq=(rng.choice([0, 5, 20, 60]), rng.choice([0, 5, 20, 60])),
        )
    for index in range(10):
        reads.append(
            aligned_read(
                header,
                "single{}".format(index),
                "chr1",
                rng.randrange(0, 980),
                "20M",
                rng.choice([0, 0x10]),
            )
        )
    return write_bam(path, reads, header)


def write_bed(path, rows):
    """Write BED rows, gzipped when ``path`` says so, and return the path.

    A row is ``(chrom, start, stop)`` followed by any further fields,
    and every field it carries is written, so a six-column peak file
    and a ten-column one with summits come from the same builder as a
    three-column exclusion list. Rows need not agree on a width.

    Exclusion lists are conventionally gzipped and locus files
    conventionally are not, and both readers have to cope, so the
    suffix decides rather than a flag.
    """

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt") as handle:
        for row in rows:
            handle.write("\t".join(str(field) for field in row) + "\n")
    return path


def track_rows_frame(rows):
    """Return ``(chrom, pos, value)`` rows as an in-memory track, in the order given.

    The one place the suite turns rows into a track's three columns,
    at the dtypes the format declares, so a track written to disk and
    one handed over in memory are built from the same frame. Each field
    is converted, so a row may carry a numeric contig name or an
    integer value.
    """

    return polars.DataFrame(
        {
            "chrom": [str(row[0]) for row in rows],
            "pos": [int(row[1]) for row in rows],
            "value": [float(row[2]) for row in rows],
        },
        schema={"chrom": polars.Utf8, "pos": polars.Int64, "value": polars.Float64},
    )


def scattered_rows(chrom_sizes, seed):
    """Return ``(chrom, pos, value)`` rows over about a third of each contig.

    The positions are distinct, sorted by contig and position, and the
    values whole numbers from 1 to 4, so a window's total is exact in
    ``float32``. The same ``seed`` answers the same rows.
    """

    rng = random.Random(seed)
    positions = sorted(
        {
            (chrom, rng.randrange(0, size))
            for chrom, size in chrom_sizes.items()
            for _ in range(size // 3)
        }
    )
    return [(chrom, pos, float(rng.randint(1, 4))) for chrom, pos in positions]


def write_track(path, rows, *, parameters=None, signal="counts", scale=None):
    """Write ``(chrom, pos, value)`` rows as one track directory.

    The track equivalent of `write_bed`: a builder that takes the rows
    a test means and leaves the layout to the code under test. It goes
    through `quadrat.tables.TrackWriter` rather than spelling the
    directory, the per-contig filenames and the manifest itself, so a
    track the suite builds is the same artifact a pileup commits and a
    change to the format cannot leave the two disagreeing.

    Rows need not be sorted or grouped. The writer sorts a frame it was
    handed ungrouped, which is the one thing a hand-written row list
    reliably is.

    ``signal`` reaches the writer unchanged, so a track of coverage
    deltas is built the way a pileup commits one. So does ``scale``,
    except that a track of coverage deltas given none records ``1.0``,
    the scale a pileup at its default records.

    The writer is not imported until this is called: ``conftest``
    assigns ``QUADRAT_CACHE_DIR`` at its own import time and a
    module-level ``quadrat`` import here would land before it.
    """

    from quadrat.tables import TrackWriter

    if signal == "coverage_deltas" and scale is None:
        scale = 1.0
    with TrackWriter(
        str(path), parameters=parameters, signal=signal, scale=scale
    ) as writer:
        writer.write(track_rows_frame(rows))
    return str(path)


def write_bigwig(path, chrom_sizes, rows, *, missing=0.0):
    """Write ``(chrom, start, end, value)`` intervals as one bigWig, and return the path.

    The bigWig equivalent of `write_track`, written through figwig, the
    writer ``cherimoya pipeline`` converts alignments with, so a bigWig
    the suite builds is the artifact a caller arrives with. A row of
    three fields, ``(chrom, pos, value)``, is one base, so the rows a
    track is written from write the bigWig holding the same values.

    Every contig in ``chrom_sizes`` is named in the file's chromosome
    tree, whether or not a row is on it. Rows need not be sorted; they
    are put in the tree's order here, which the writer requires.

    ``missing`` reaches the writer, which leaves out an interval whose
    value equals it. At the default of zero an interval of zero, or of
    ``-0.0``, is not written; at NaN both are.
    """

    order = {chrom: index for index, chrom in enumerate(chrom_sizes)}
    spans = sorted(
        (
            (str(row[0]), int(row[1]), int(row[1]) + 1, float(row[2]))
            if len(row) == 3
            else (str(row[0]), int(row[1]), int(row[2]), float(row[3]))
            for row in rows
        ),
        key=lambda span: (order[span[0]], span[1]),
    )
    figwig.write_bigwig(
        str(path),
        dict(chrom_sizes),
        numpy.array([span[0] for span in spans], dtype=str),
        numpy.array([span[1] for span in spans], dtype=numpy.int64),
        numpy.array([span[3] for span in spans], dtype=numpy.float32),
        ends=numpy.array([span[2] for span in spans], dtype=numpy.int64),
        missing=missing,
    )
    return str(path)


def write_bigwigs(root, chrom_sizes, row_sets):
    """Write each of ``row_sets`` as a bigWig ``t<n>.bw`` under ``root``, and return their paths.

    The bigWig counterpart of the ``tracks`` a corpus carries: one file
    per channel, in channel order.
    """

    return [
        write_bigwig(os.path.join(str(root), "t{}.bw".format(index)), chrom_sizes, rows)
        for index, rows in enumerate(row_sets)
    ]


def interval_bases(rows):
    """Return ``(chrom, start, end, value)`` intervals as one ``(chrom, pos, value)`` row a base.

    What a bigWig written by `write_bigwig` from ``rows`` reads as,
    base by base, in the shape `write_track` takes, so a track and a
    bigWig holding the same values can be compared through every
    reader. A three-field row is already one base and passes through.
    Values are rounded to ``float32``, which is what a bigWig stores.
    """

    out = []
    for row in rows:
        if len(row) == 3:
            out.append((row[0], int(row[1]), float(numpy.float32(row[2]))))
            continue
        chrom, start, end, value = row
        out.extend(
            (chrom, pos, float(numpy.float32(value))) for pos in range(start, end)
        )
    return out


def write_bigwig_and_track(root, chrom_sizes, rows):
    """Write ``rows`` as a bigWig and as the counts track of the same values, and return both.

    The pair every comparison of the two kinds is made over: the bigWig
    from `write_bigwig` and the track from `interval_bases` of the same
    rows, ``s.bw`` and ``s.track.parquet`` under ``root``.
    """

    return (
        write_bigwig(os.path.join(str(root), "s.bw"), chrom_sizes, rows),
        write_track(os.path.join(str(root), "s.track.parquet"), interval_bases(rows)),
    )


def bigwig_layout(path):
    """Return where a bigWig's two trees are, and its chromosome tree's key size.

    A `dict` of offsets read from the header, which records the
    chromosome tree's at byte 8 and the data index's at byte 24:
    ``chrom_tree`` and ``index_tree``, the trees' own headers, 32 and 48
    bytes long; ``chroms`` and ``index``, their root nodes just past
    them; and ``key_size``, the chromosome tree's, from byte 8 of its
    header.
    """

    with open(path, "rb") as handle:
        header = handle.read(32)
        chrom_tree = int.from_bytes(header[8:16], "little")
        index_tree = int.from_bytes(header[24:32], "little")
        handle.seek(chrom_tree + 8)
        key_size = int.from_bytes(handle.read(4), "little")
    return {
        "chrom_tree": chrom_tree,
        "chroms": chrom_tree + 32,
        "index_tree": index_tree,
        "index": index_tree + 48,
        "key_size": key_size,
    }


def bigwig_root_is_leaf(path, tree):
    """Return whether the root node of one of a bigWig's trees is a leaf.

    ``tree`` is ``"chroms"`` or ``"index"``, as `bigwig_layout` names
    them. The first byte of a node says which it is.
    """

    with open(path, "rb") as handle:
        handle.seek(bigwig_layout(path)[tree])
        return handle.read(1) == b"\x01"


def cut_bigwig_before_index(path):
    """Cut a bigWig short where its data index begins, and return the path.

    The file keeps its header and chromosome tree and loses the index
    and everything after it.
    """

    index_tree = bigwig_layout(path)["index_tree"]
    with open(path, "rb") as handle:
        data = handle.read()
    with open(path, "wb") as handle:
        handle.write(data[:index_tree])
    return path


def loop_bigwig_tree(path, tree):
    """Rewrite one of a bigWig's trees so its root is an inner node whose one child is itself.

    ``tree`` is ``"chroms"`` or ``"index"``. The node written is no
    longer than the root it replaces, so nothing else in the file moves;
    a reader that does not remember the nodes it has walked never ends.
    Returns ``path``.
    """

    layout = bigwig_layout(path)
    if tree == "index":
        node = struct.pack("<BBHIIIIQ", 0, 0, 1, 0, 0, 0, 1, layout["index"])
    else:
        node = (
            struct.pack("<BBH", 0, 0, 1)
            + bytes(layout["key_size"])
            + struct.pack("<Q", layout["chroms"])
        )
    with open(path, "r+b") as handle:
        handle.seek(layout[tree])
        handle.write(node)
    return path


def nest_bigwig_chrom_tree(path):
    """Move a bigWig's chromosome-tree root to the end of the file, below a new inner root.

    The tree then has two levels, as a file naming more contigs than
    one node holds does, and names the same contigs. Returns ``path``.
    """

    layout = bigwig_layout(path)
    chroms, key_size = layout["chroms"], layout["key_size"]
    with open(path, "r+b") as handle:
        handle.seek(chroms)
        is_leaf, _, count = struct.unpack("<BBH", handle.read(4))
        leaf = struct.pack("<BBH", is_leaf, 0, count) + handle.read(
            count * (key_size + 8)
        )
        moved = handle.seek(0, os.SEEK_END)
        handle.write(leaf)
        handle.seek(chroms)
        handle.write(
            struct.pack("<BBH", 0, 0, 1)
            + leaf[4 : 4 + key_size]
            + struct.pack("<Q", moved)
        )
    return path


def span_bigwig_leaf(path):
    """Rewrite the first leaf item of a bigWig's data index so its block spans two contigs.

    The index's root must be a leaf, as it is for a small file. figwig
    refuses such a block. Returns ``path``.
    """

    index = bigwig_layout(path)["index"]
    with open(path, "r+b") as handle:
        handle.seek(index + 4)
        first = int.from_bytes(handle.read(4), "little")
        handle.seek(index + 4 + 8)
        handle.write((first + 1).to_bytes(4, "little"))
    return path


def swap_bigwig_leaves(path):
    """Swap the first two leaf items of a bigWig's data index, so its blocks are out of order.

    The index's root must be a leaf of at least two items, as it is for
    a small file holding data on two contigs. figwig refuses such an
    index. Returns ``path``.
    """

    index = bigwig_layout(path)["index"]
    with open(path, "r+b") as handle:
        handle.seek(index + 4)
        items = handle.read(64)
        handle.seek(index + 4)
        handle.write(items[32:] + items[:32])
    return path


def set_bigwig_leaf_field(path, offset, size, value):
    """Overwrite one field of a leaf item of a bigWig's data index, and return the path.

    ``offset`` is the field's byte offset from the first item's start:
    within an item of 32 bytes, first contig id 0, start 4, last contig
    id 8, end 12, block offset 16, block size 24, and the second item's
    fields 32 further. ``size`` is the field's width in bytes and
    ``value`` what it is set to. The index's root must be a leaf, as it
    is for a small file.
    """

    index = bigwig_layout(path)["index"]
    with open(path, "r+b") as handle:
        handle.seek(index + 4 + offset)
        handle.write(value.to_bytes(size, "little"))
    return path


def clear_bigwig_magic(path, tree):
    """Zero the magic number of one of a bigWig's trees, and return the path.

    ``tree`` is ``"chroms"`` or ``"index"``; the magic is the first four
    bytes of the tree's header, so a reader looking for the tree where
    the file's header says it is finds none.
    """

    layout = bigwig_layout(path)
    with open(path, "r+b") as handle:
        handle.seek(layout["chrom_tree" if tree == "chroms" else "index_tree"])
        handle.write(bytes(4))
    return path


def zero_bigwig_block(path):
    """Overwrite the first data block a bigWig's index points to with zeros, and return the path.

    The index is untouched, so the file opens as it did; the block no
    longer decompresses, so the first read of it fails. The index's
    root must be a leaf, as it is for a small file.
    """

    index = bigwig_layout(path)["index"]
    with open(path, "r+b") as handle:
        handle.seek(index + 4 + 16)
        offset = int.from_bytes(handle.read(8), "little")
        size = int.from_bytes(handle.read(8), "little")
        handle.seek(offset)
        handle.write(bytes(size))
    return path


def write_bigwigs_with_an_unreadable_block(root, chrom_sizes, count):
    """Write ``count`` one-base bigWigs ``t<n>.bw`` under ``root``, the second's block zeroed, and return them.

    ``count`` must be at least 2, so there is a second. Each holds a
    value at base 7 of ``chr1``; `zero_bigwig_block` leaves the second,
    ``t1.bw``, opening as it did and failing on the first read of that
    block.
    """

    bigwigs = write_bigwigs(
        root, chrom_sizes, [[("chr1", 7, 1.0)] for _ in range(count)]
    )
    zero_bigwig_block(bigwigs[1])
    return bigwigs


def move_bigwig_block_past_end(path):
    """Point the first leaf item of a bigWig's data index past the end of the file.

    The index's root must be a leaf, as it is for a small file. figwig
    refuses such a block. Returns ``path``.
    """

    index = bigwig_layout(path)["index"]
    with open(path, "r+b") as handle:
        size = handle.seek(0, os.SEEK_END)
        handle.seek(index + 4 + 16)
        handle.write(size.to_bytes(8, "little"))
    return path


def corrupt_bigwig_chrom_tree(path, key_size=None, value_size=None, count=None):
    """Rewrite a bigWig chromosome tree's key size, value size or root item count.

    Each given field replaces the one in the file and nothing else
    moves: the sizes are bytes 8 and 12 of the tree's header and the
    count bytes 2 and 3 of its root. Returns ``path``.
    """

    layout = bigwig_layout(path)
    with open(path, "r+b") as handle:
        for at, value, size in (
            (layout["chrom_tree"] + 8, key_size, 4),
            (layout["chrom_tree"] + 12, value_size, 4),
            (layout["chroms"] + 2, count, 2),
        ):
            if value is not None:
                handle.seek(at)
                handle.write(value.to_bytes(size, "little"))
    return path


def overlap_bigwig_index(path):
    """Give a bigWig a new data index of two leaves that overlap, each about 2 MB, and return the path.

    The index is appended to the file and the header pointed at it: an
    inner root whose two children start 4 bytes apart in a run of
    ``01 00 FF FF``, so each child reads as a leaf of 65,535 items and
    the two together hold about twice the file. Real nodes never
    overlap, so no real file holds more node bytes than it has.
    """

    with open(path, "r+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        region = end + 48 + 4 + 2 * 24
        handle.write(
            struct.pack("<IIQIIIIQII", 0x2468ACE0, 256, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack("<BBH", 0, 0, 2)
            + struct.pack("<IIIIQ", 0, 0, 0, 0, region)
            + struct.pack("<IIIIQ", 0, 0, 0, 0, region + 4)
            + b"\x01\x00\xff\xff" * (65535 * 8 + 2)
        )
        handle.seek(24)
        handle.write(end.to_bytes(8, "little"))
    return path


def relabel_track(path, **fields):
    """Rewrite the record beside a track so its ``fields`` replace or join its own.

    The one way the suite builds a track whose record says something
    `quadrat.tables.TrackWriter` refuses to write, e.g., a ``signal``
    no reader knows or a ``version`` its ``signal`` does not imply,
    over rows the writer did commit. Returns ``path``.
    """

    from quadrat.tables import manifest_path

    with open(manifest_path(str(path))) as handle:
        record = json.load(handle)
    record.update(fields)
    with open(manifest_path(str(path)), "w") as handle:
        json.dump(record, handle)
    return str(path)


def write_flat_track(path, rows):
    """Write ``(chrom, pos, value)`` rows as one single-file track.

    The other layout a track reader takes: one Parquet carrying every
    contig, rather than the directory and manifest `write_track`
    builds. A table this package did not write looks like this, which
    is why the readers accept it at all.

    Rows are written in the order given, unsorted and ungrouped. That
    is deliberate: the directory layout is sorted by construction and
    this one is not, so it is the shape that catches a reader assuming
    an order the layout does not promise.
    """

    track_rows_frame(rows).write_parquet(str(path))
    return str(path)


def empty_grouped(n_windows, n_channels=1):
    """Return grouped arrays over ``n_windows`` windows holding no row.

    The five values `quadrat.cache.group_track` returns, for a cache
    whose window count matters and whose signal does not.
    """

    return (
        numpy.zeros(n_windows + 1, dtype=numpy.int64),
        numpy.zeros(0, dtype=numpy.int32),
        numpy.zeros(0, dtype=numpy.float32),
        numpy.zeros(0, dtype=numpy.int16),
        n_channels,
    )


def intervals(chrom, start, stop, step, width):
    """Return ``(chrom, start, stop)`` rows every ``step`` bases over a range."""

    return [(chrom, pos, pos + width) for pos in range(start, stop, step)]


def grouped_reader(arrays):
    """Return a `tests.grouped.GroupedReader` over the five values `quadrat.cache.group_track` returns."""

    # Imported here, as the package is everywhere in this module, so the
    # conftest's import of it leaves the package unimported.
    from tests.grouped import GroupedReader

    return GroupedReader(*arrays)


def grouped(windows, tracks, bound_columns=("sig_start", "sig_end")):
    """Return a reader of ``tracks`` over ``windows`` as `quadrat.cache.group_track` groups them."""

    # Imported here, as in `grouped_reader`.
    from quadrat.cache import group_track

    return grouped_reader(group_track(windows, tracks, bound_columns))


def source_windows(windows, tracks, bound_columns=("sig_start", "sig_end")):
    """Return a `quadrat.dynamic.SourceWindows` over the sources of ``tracks`` and the windows of a window frame."""

    # Imported here, as in `grouped_reader`.
    from quadrat.dynamic import SourceWindows
    from quadrat.sources import as_source

    return SourceWindows(
        [as_source(track) for track in tracks],
        windows["chrom"].to_list(),
        windows[bound_columns[0]].to_numpy(),
        windows[bound_columns[1]].to_numpy(),
    )
