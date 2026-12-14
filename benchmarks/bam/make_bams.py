#!/usr/bin/env python
"""Write a deterministic synthetic BAM dataset for the BAM-loader benchmark.

Everything is drawn from fixed seeds, so the same command writes the same
bytes. The output directory holds:

reference.fa(.fai)   8 contigs of random bases, --genome-size bases in all
peaks.narrowPeak     peaks with a summit offset in the tenth column
negatives.bed        loci at least --clearance bases from every peak
dna/s{i}.bam(.bai)   paired-end 50 bp reads of log-normal fragments
                     (median 200 bp), enriched round the summits of a random
                     half of the peaks over a uniform background; serves the
                     five_prime, midpoint and span assays
rna/s{i}.bam(.bai)   single-end 75 bp stranded reads from synthetic
                     three-exon genes, a share of them spliced across an
                     intron (CIGAR aM nN bM); serves the spliced assay
dataset.json         the manifest a benchmark cell reads; see README.md

Records carry no sequence or qualities (SEQ and QUAL are ``*``): no
loader under test reads them, and leaving them out keeps the files small.

Usage:
    python make_bams.py /data/bam-synth --samples 16 --fragments 2000000
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy
import pysam

# Proportions of the limits harness's 300 Mb reference, scaled to --genome-size.
SHAPE = [50, 45, 40, 38, 35, 32, 30, 30]
MARGIN = 5_000
DNA_READ = 50
RNA_READ = 75

ASSAYS = {
    "five_prime": {
        "family": "dna",
        "aggregate": {"position": "five_prime", "unstranded": False},
    },
    "midpoint": {
        "family": "dna",
        "aggregate": {"position": "midpoint", "max_template_length": 1000},
    },
    "span": {"family": "dna", "aggregate": {"position": "span", "unstranded": True}},
    "spliced": {
        "family": "rna",
        "aggregate": {"position": "span", "spliced": True, "unstranded": False},
    },
}


def say(*a):
    print("[{}]".format(time.strftime("%H:%M:%S")), *a, flush=True)


def contigs(genome_size):
    total = sum(SHAPE)
    return [
        ("chr{}".format(i + 1), genome_size * s // total) for i, s in enumerate(SHAPE)
    ]


def write_reference(out, chroms):
    path = os.path.join(out, "reference.fa")
    if os.path.exists(path + ".fai"):
        return path
    rng = numpy.random.default_rng(0)
    bases = numpy.frombuffer(b"ACGT", dtype=numpy.uint8)
    with open(path + ".tmp", "wb") as f:
        for name, length in chroms:
            f.write(">{}\n".format(name).encode())
            seq = bases[rng.integers(0, 4, size=length, dtype=numpy.uint8)]
            lines = seq[: length - length % 60].reshape(-1, 60)
            newline = numpy.full((len(lines), 1), ord("\n"), dtype=numpy.uint8)
            f.write(numpy.concatenate([lines, newline], axis=1).tobytes())
            if length % 60:
                f.write(seq[length - length % 60 :].tobytes() + b"\n")
    os.replace(path + ".tmp", path)
    pysam.faidx(path)
    return path


def place(rng, chroms, n, avoid=None, clearance=0):
    """n loci spread over the contigs in proportion to their lengths."""
    lengths = numpy.array([length for _, length in chroms], dtype=numpy.int64)
    per = rng.multinomial(n, lengths / lengths.sum())
    rows = []
    for (name, length), k in zip(chroms, per):
        picked = []
        blocked = numpy.sort(avoid[name]) if avoid is not None else None
        while len(picked) < k:
            mids = rng.integers(MARGIN, length - MARGIN, size=2 * (k - len(picked)) + 16)
            if blocked is not None and len(blocked):
                i = numpy.searchsorted(blocked, mids)
                lo = blocked[numpy.clip(i - 1, 0, len(blocked) - 1)]
                hi = blocked[numpy.clip(i, 0, len(blocked) - 1)]
                near = numpy.minimum(numpy.abs(mids - lo), numpy.abs(mids - hi))
                mids = mids[near >= clearance]
            picked.extend(mids.tolist())
        rows.append((name, numpy.sort(numpy.array(picked[:k], dtype=numpy.int64))))
    return rows


def write_loci(out, chroms, n_peaks, n_negatives, clearance):
    peaks_path = os.path.join(out, "peaks.narrowPeak")
    neg_path = os.path.join(out, "negatives.bed")
    if os.path.exists(peaks_path) and os.path.exists(neg_path):
        return peaks_path, neg_path
    rng = numpy.random.default_rng(1)
    peaks = place(rng, chroms, n_peaks)
    with open(peaks_path, "w") as f:
        for name, mids in peaks:
            for i, mid in enumerate(mids.tolist()):
                half = int(rng.integers(100, 500))
                f.write(
                    "{}\t{}\t{}\tpeak_{}_{}\t100\t.\t5.0\t10.0\t8.0\t{}\n".format(
                        name, mid - half, mid + half, name, i, half
                    )
                )
    negatives = place(rng, chroms, n_negatives, avoid=dict(peaks), clearance=clearance)
    with open(neg_path, "w") as f:
        for name, mids in negatives:
            for mid in mids.tolist():
                f.write("{}\t{}\t{}\n".format(name, mid - 500, mid + 500))
    return peaks_path, neg_path


def summits(peaks_path):
    found = {}
    with open(peaks_path) as f:
        for line in f:
            c = line.split("\t")
            found.setdefault(c[0], []).append(int(c[1]) + int(c[9]))
    return {k: numpy.array(v, dtype=numpy.int64) for k, v in found.items()}


def header(chroms):
    lines = ["@HD\tVN:1.6\tSO:coordinate"]
    lines += ["@SQ\tSN:{}\tLN:{}".format(name, length) for name, length in chroms]
    return "\n".join(lines) + "\n"


def write_bam(path, chroms, records):
    """Write records, a dict of equal-length columns, sorted, as an indexed BAM.

    Columns: contig index, pos (0-based), flag, mapq, cigar (str), mate
    pos (0-based, -1 for none), tlen, name (int).
    """

    order = numpy.lexsort((records["pos"], records["contig"]))
    names = [name for name, _ in chroms]
    sam = path + ".sam"
    with open(sam, "w") as f:
        f.write(header(chroms))
        chunk = 200_000
        for lo in range(0, len(order), chunk):
            idx = order[lo : lo + chunk]
            rows = zip(
                records["name"][idx].tolist(),
                records["flag"][idx].tolist(),
                records["contig"][idx].tolist(),
                records["pos"][idx].tolist(),
                records["mapq"][idx].tolist(),
                [records["cigar"][i] for i in idx.tolist()],
                records["mpos"][idx].tolist(),
                records["tlen"][idx].tolist(),
            )
            f.write(
                "".join(
                    "r{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t*\t*\n".format(
                        n,
                        fl,
                        names[c],
                        p + 1,
                        q,
                        cg,
                        "=" if mp >= 0 else "*",
                        mp + 1 if mp >= 0 else 0,
                        t,
                    )
                    for n, fl, c, p, q, cg, mp, t in rows
                )
            )
    pysam.view("-b", "-o", path + ".tmp", sam, catch_stdout=False)
    os.remove(sam)
    os.replace(path + ".tmp", path)
    pysam.index(path)


def dna_records(seed, chroms, tops, fragments, peak_share):
    """Paired-end fragments, a share of them round active summits."""

    rng = numpy.random.default_rng(1000 + seed)
    lengths = numpy.array([length for _, length in chroms], dtype=numpy.int64)
    n_peak = int(fragments * peak_share)
    n_bg = fragments - n_peak

    # Peak fragments: centres round the summits of a random half of the peaks.
    contig_list, centre_list = [], []
    active = [
        (i, tops[name][rng.random(len(tops[name])) < 0.5])
        for i, (name, _) in enumerate(chroms)
    ]
    weights = numpy.array([len(a) for _, a in active], dtype=float)
    per = rng.multinomial(n_peak, weights / weights.sum())
    for (i, a), k in zip(active, per):
        pick = a[rng.integers(0, len(a), size=k)]
        contig_list.append(numpy.full(k, i, dtype=numpy.int64))
        centre_list.append(
            pick + numpy.round(rng.normal(0, 60, size=k)).astype(numpy.int64)
        )
    per = rng.multinomial(n_bg, lengths / lengths.sum())
    for i, k in enumerate(per):
        contig_list.append(numpy.full(k, i, dtype=numpy.int64))
        centre_list.append(rng.integers(0, lengths[i], size=k))
    contig = numpy.concatenate(contig_list)
    centre = numpy.concatenate(centre_list)

    flen = numpy.clip(
        numpy.round(rng.lognormal(numpy.log(200), 0.35, size=len(centre))), 60, 900
    ).astype(numpy.int64)
    fstart = centre - flen // 2
    fend = fstart + flen
    ok = (fstart >= 0) & (fend <= lengths[contig])
    contig, fstart, fend, flen = contig[ok], fstart[ok], fend[ok], flen[ok]
    n = len(fstart)

    # Mate 1 forward on a coin flip; the other mate is reverse at the far end.
    m1_forward = rng.random(n) < 0.5
    left = fstart
    right = fend - DNA_READ
    mapq = numpy.where(rng.random(n) < 0.05, rng.integers(0, 10, size=n), 60)
    # Flags: 99/147 (mate 1 forward) or 163/83 (mate 1 reverse).
    left_flag = numpy.where(m1_forward, 99, 163)
    right_flag = numpy.where(m1_forward, 147, 83)
    names = numpy.arange(n, dtype=numpy.int64)
    cig = "{}M".format(DNA_READ)
    return {
        "name": numpy.concatenate([names, names]),
        "flag": numpy.concatenate([left_flag, right_flag]),
        "contig": numpy.concatenate([contig, contig]),
        "pos": numpy.concatenate([left, right]),
        "mapq": numpy.concatenate([mapq, mapq]),
        "cigar": [cig] * (2 * n),
        "mpos": numpy.concatenate([right, left]),
        "tlen": numpy.concatenate([flen, -flen]),
    }


def rna_genes(chroms, tops, n_genes):
    """Three-exon genes, one on each of n_genes summits, the same in every sample."""

    rng = numpy.random.default_rng(7)
    genes = []
    for i, (name, length) in enumerate(chroms):
        s = tops[name]
        k = max(1, n_genes * len(s) // sum(len(v) for v in tops.values()))
        for summit in rng.choice(s, size=min(k, len(s)), replace=False):
            exons, at = [], int(summit) - 400
            for _ in range(3):
                width = int(rng.integers(150, 300))
                exons.append((at, at + width))
                at += width + int(rng.integers(300, 3000))
            if exons[0][0] > 0 and exons[-1][1] < length:
                genes.append((i, bool(rng.random() < 0.5), exons))
    return genes


def rna_records(seed, chroms, genes, reads, spliced_share):
    """Stranded single-end reads from the genes, some spliced, over a background."""

    rng = numpy.random.default_rng(2000 + seed)
    lengths = numpy.array([length for _, length in chroms], dtype=numpy.int64)
    expression = rng.lognormal(0, 1, size=len(genes))
    per = rng.multinomial(int(reads * 0.8), expression / expression.sum())
    contig, pos, flag, cigar = [], [], [], []
    for (ci, reverse, exons), k in zip(genes, per):
        if not k:
            continue
        strand_flag = 16 if reverse else 0
        spliced = rng.random(k) < spliced_share
        junction = rng.integers(0, len(exons) - 1, size=k)
        for j, (sp, at) in enumerate(zip(spliced.tolist(), junction.tolist())):
            a_end = exons[at][1]
            b_start = exons[at + 1][0]
            if sp:
                left = int(rng.integers(10, RNA_READ - 10))
                pos.append(a_end - left)
                cigar.append("{}M{}N{}M".format(left, b_start - a_end, RNA_READ - left))
            else:
                lo, hi = exons[at]
                pos.append(int(rng.integers(lo, max(lo + 1, hi - RNA_READ))))
                cigar.append("{}M".format(RNA_READ))
            contig.append(ci)
            flag.append(strand_flag)
    k = reads - len(pos)
    bg = rng.multinomial(k, lengths / lengths.sum())
    for i, kk in enumerate(bg):
        contig.extend([i] * kk)
        pos.extend(rng.integers(0, lengths[i] - RNA_READ, size=kk).tolist())
        flag.extend(numpy.where(rng.random(kk) < 0.5, 16, 0).tolist())
        cigar.extend(["{}M".format(RNA_READ)] * kk)
    n = len(pos)
    return {
        "name": numpy.arange(n, dtype=numpy.int64),
        "flag": numpy.asarray(flag, dtype=numpy.int64),
        "contig": numpy.asarray(contig, dtype=numpy.int64),
        "pos": numpy.asarray(pos, dtype=numpy.int64),
        "mapq": numpy.where(rng.random(n) < 0.05, 3, 60),
        "cigar": cigar,
        "mpos": numpy.full(n, -1, dtype=numpy.int64),
        "tlen": numpy.zeros(n, dtype=numpy.int64),
    }


def make_one(job):
    family, seed, path, chroms, peaks_path, args = job
    if os.path.exists(path + ".bai"):
        return path
    tops = summits(peaks_path)
    if family == "dna":
        records = dna_records(seed, chroms, tops, args["fragments"], args["peak_share"])
    else:
        genes = rna_genes(chroms, tops, args["genes"])
        records = rna_records(
            seed, chroms, genes, args["fragments"], args["spliced_share"]
        )
    write_bam(path, chroms, records)
    say("wrote", path, len(records["pos"]), "records")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("out")
    p.add_argument("--genome-size", type=int, default=100_000_000)
    p.add_argument("--samples", type=int, default=16, help="BAMs per family")
    p.add_argument(
        "--fragments",
        type=int,
        default=2_000_000,
        help="DNA fragments (RNA reads) per BAM",
    )
    p.add_argument("--peaks", type=int, default=20_000)
    p.add_argument("--negatives", type=int, default=20_000)
    p.add_argument("--clearance", type=int, default=5_000)
    p.add_argument("--peak-share", type=float, default=0.3)
    p.add_argument("--genes", type=int, default=2_000)
    p.add_argument("--spliced-share", type=float, default=0.4)
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    args = p.parse_args(argv)

    os.makedirs(os.path.join(args.out, "dna"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "rna"), exist_ok=True)
    chroms = contigs(args.genome_size)
    write_reference(args.out, chroms)
    peaks_path, _ = write_loci(
        args.out, chroms, args.peaks, args.negatives, args.clearance
    )
    say("reference and loci written")

    opts = {
        "fragments": args.fragments,
        "peak_share": args.peak_share,
        "genes": args.genes,
        "spliced_share": args.spliced_share,
    }
    jobs = []
    bams = {"dna": [], "rna": []}
    for family in ("dna", "rna"):
        for i in range(args.samples):
            rel = os.path.join(family, "s{:02d}.bam".format(i))
            bams[family].append(rel)
            jobs.append(
                (family, i, os.path.join(args.out, rel), chroms, peaks_path, opts)
            )
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(make_one, jobs))

    manifest = {
        "reference": "reference.fa",
        "peaks": "peaks.narrowPeak",
        "negatives": "negatives.bed",
        "chroms": [name for name, _ in chroms],
        "bams": bams,
        "assays": ASSAYS,
        "in_window": 2114,
        "out_window": 1000,
        "max_jitter": 128,
        "batch_size": 64,
        "generator": {"script": "make_bams.py", **vars(args)},
    }
    with open(os.path.join(args.out, "dataset.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    say("dataset.json written")


if __name__ == "__main__":
    main()
