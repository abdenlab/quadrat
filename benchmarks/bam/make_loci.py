#!/usr/bin/env python
"""Write peak-count variants of a make_bams.py dataset, over the same BAMs.

For each count N, writes ``loci/p{N}/peaks.narrowPeak`` and
``loci/p{N}/negatives.bed``, with N peaks and N negatives, and a manifest
``dataset-p{N}.json`` that names them and the dataset's BAMs unchanged.

- N at or below the dataset's peak count: an evenly spaced subset of its
  peaks and of its negatives, so every peak still has the reads make_bams.py
  enriched around it.
- N above it: every original peak plus new loci placed at random. The BAMs
  were not drawn around the new ones, so they hold background reads only.
  New negatives keep --clearance bases from every peak, a smaller clearance
  than make_bams.py's, because a dense set leaves too little genome
  otherwise.

Usage:
    python make_loci.py /data/bam-synth --counts 5000 10000 20000 40000
"""

import argparse
import json
import os

import numpy
from make_bams import place, say


def read_lines(path):
    with open(path) as f:
        return [line for line in f if line.strip()]


def subset(lines, n):
    idx = numpy.linspace(0, len(lines) - 1, n).round().astype(int)
    return [lines[i] for i in idx]


def mids(lines, chroms):
    by = {name: [] for name, _ in chroms}
    for line in lines:
        c = line.split("\t")
        by[c[0]].append((int(c[1]) + int(c[2])) // 2)
    return {k: numpy.array(v, dtype=numpy.int64) for k, v in by.items()}


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", help="a make_bams.py output directory")
    p.add_argument("--counts", type=int, nargs="+", required=True)
    p.add_argument("--clearance", type=int, default=1_000)
    args = p.parse_args(argv)

    with open(os.path.join(args.root, "dataset.json")) as f:
        base = json.load(f)
    with open(os.path.join(args.root, base["reference"] + ".fai")) as f:
        chroms = [(c[0], int(c[1])) for c in (line.split("\t") for line in f)]
    peaks = read_lines(os.path.join(args.root, base["peaks"]))
    negatives = read_lines(os.path.join(args.root, base["negatives"]))

    for n in args.counts:
        out = os.path.join("loci", "p{}".format(n))
        os.makedirs(os.path.join(args.root, out), exist_ok=True)
        if n <= len(peaks):
            p_lines = subset(peaks, n)
            n_lines = subset(negatives, min(n, len(negatives)))
        else:
            rng = numpy.random.default_rng(3)
            extra = n - len(peaks)
            p_lines = list(peaks)
            for name, ms in place(rng, chroms, extra):
                for i, mid in enumerate(ms.tolist()):
                    half = int(rng.integers(100, 500))
                    p_lines.append(
                        "{}\t{}\t{}\textra_{}_{}\t100\t.\t5.0\t10.0\t8.0\t{}\n".format(
                            name, mid - half, mid + half, name, i, half
                        )
                    )
            n_lines = list(negatives)
            avoid = mids(p_lines, chroms)
            for name, ms in place(
                rng, chroms, n - len(negatives), avoid=avoid, clearance=args.clearance
            ):
                n_lines.extend(
                    "{}\t{}\t{}\n".format(name, m - 500, m + 500) for m in ms.tolist()
                )
        for fname, lines in (("peaks.narrowPeak", p_lines), ("negatives.bed", n_lines)):
            with open(os.path.join(args.root, out, fname), "w") as f:
                f.writelines(lines)
        manifest = dict(base)
        manifest["peaks"] = os.path.join(out, "peaks.narrowPeak")
        manifest["negatives"] = os.path.join(out, "negatives.bed")
        manifest["loci"] = {
            "script": "make_loci.py",
            "peaks": len(p_lines),
            "negatives": len(n_lines),
        }
        with open(os.path.join(args.root, "dataset-p{}.json".format(n)), "w") as f:
            json.dump(manifest, f, indent=1)
        say("p{}: {} peaks, {} negatives".format(n, len(p_lines), len(n_lines)))


if __name__ == "__main__":
    main()
