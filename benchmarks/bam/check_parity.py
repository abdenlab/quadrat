#!/usr/bin/env python
"""Check that every source and cache choice draws the same batches, byte for byte.

For each assay, builds quadrat's loader over the first --channels BAMs as
each of --loaders (by default every pairing of a ``whole``, ``regions`` or
``regions[oxbow]`` source with a cache of ``on``, ``warm`` or ``off``, as
bam_reader.py names them). A loader whose reader cannot be made here, as
``regions[oxbow]`` without oxbow2, is skipped with the reason. Each is
built with one seed and fresh directories, and the first --batches
batches of two epochs, every tensor's bytes, are compared against the
first loader's. The second epoch is where an ``on`` cache serves from its
store the windows the first drew; the peaks it serves from the store from
the first epoch on, the totals having read them before it.
Exits non-zero on any difference, and where the first loader or every
other cannot be made here, leaving nothing to compare; run it before the
grid, which does not run it itself, so no grid is timed on loaders that
disagree.

With --reference bam (pysam) or polarsbio, also holds the pileup's window cache
against that reference reader draw for draw over epoch 0's plan, mirrored
draws included: counts exactly, coverage to float32 rounding.

Usage:
    python check_parity.py --data /data/bam-synth/dataset.json --work /work
"""

import argparse
import os
import shutil
import time

import numpy
from bam_reader import (
    assay_inputs,
    build_loader,
    load_dataset,
    missing_reader,
    reference_reader,
)
from loaders import CACHES, OXBOW_PAIRINGS, REFERENCES, loader_name

#: The loaders compared by default: both ways of piling the BAMs up, under
#: every cache choice, the default loader first, and the regions read
#: through oxbow2 under every cache choice.
PARITY_LOADERS = (
    ["pileup"]
    + [
        "{}+{}".format(source, cache)
        for source in ("whole", "regions")
        for cache in CACHES
        if (source, cache) != ("whole", "warm")
    ]
    + OXBOW_PAIRINGS
)


def stream(loader, batches, epochs=2):
    """The bytes of the first ``batches`` batches of each of ``epochs`` epochs."""

    out = []
    for _ in range(epochs):
        for n, batch in enumerate(loader):
            if n == batches:
                break
            out.append([t.contiguous().numpy().tobytes() for t in batch])
    return out


def check(ds, assay, channels, batches, work, loaders):
    streams = {}
    for name in loaders:
        root = os.path.join(work, "parity-{}-{}".format(assay, name))
        shutil.rmtree(root, ignore_errors=True)
        t0 = time.perf_counter()
        built_loader = build_loader(
            ds,
            assay,
            channels,
            num_workers=0,
            loader=name,
            cache_dir=os.path.join(root, "cache"),
            track_dir=os.path.join(root, "tracks"),
        )
        built = time.perf_counter() - t0
        t0 = time.perf_counter()
        streams[name] = stream(built_loader, batches)
        drawn = time.perf_counter() - t0
        print(
            "{:<11} {:<15} built in {:6.1f}s, {} batches drawn in {:6.1f}s, "
            "{} peaks, {} negatives".format(
                assay,
                name,
                built,
                len(streams[name]),
                drawn,
                built_loader.dataset.n_peaks,
                built_loader.dataset.n_negatives,
            ),
            flush=True,
        )
        shutil.rmtree(root, ignore_errors=True)
    want = streams[loaders[0]]
    for name in loaders[1:]:
        got = streams[name]
        if len(got) != len(want):
            raise SystemExit(
                "{}: {} drew {} batches, {} {}".format(
                    assay, name, len(got), loaders[0], len(want)
                )
            )
        for n, (a, b) in enumerate(zip(want, got)):
            if a != b:
                raise SystemExit(
                    "{}: {} batch {} differs from {}'s".format(
                        assay, name, n, loaders[0]
                    )
                )
    print(
        "{:<11} ok  {} batches over 2 epochs, byte-identical in all {} loaders".format(
            assay, len(want), len(loaders)
        ),
        flush=True,
    )


def check_reference(ds, assay, channels, draws, work, kind):
    """Hold the pileup's window cache against a reference reader, draw for draw."""

    root = os.path.join(work, "parity-" + assay)
    shutil.rmtree(root, ignore_errors=True)
    t0 = time.perf_counter()
    loader = build_loader(
        ds,
        assay,
        channels,
        num_workers=0,
        loader="pileup",
        cache_dir=os.path.join(root, "cache"),
        track_dir=os.path.join(root, "tracks"),
    )
    built = time.perf_counter() - t0
    dataset = loader.dataset
    cache = dataset.signal_cache
    bams, aggregate = assay_inputs(ds, assay, channels)
    # sig_start and in_start differ by the same amount on every row; see
    # quadrat.loci.load_windows.
    shift = ds["in_window"] // 2 - ds["out_window"] // 2
    chroms = [dataset._chrom_names[c] for c in dataset._chrom_codes]
    reader = kind(bams, aggregate, chroms, dataset._in_starts + shift)
    if reader.n_channels != cache.n_channels or reader.n_windows != cache.n_windows:
        raise SystemExit(
            "{}: shape differs: reader {}x{}, cache {}x{}".format(
                assay,
                reader.n_channels,
                reader.n_windows,
                cache.n_channels,
                cache.n_windows,
            )
        )

    plan = dataset.sampler.plan(0)
    n_peaks = dataset.n_peaks
    out = dataset.out_window
    exact = aggregate.position != "span"
    worst, compared, mirrored, nonzero = 0.0, 0, 0, 0
    for slot in range(min(draws, len(plan))):
        d = plan[slot]
        row = d.index if d.is_peak else n_peaks + d.index
        perm = dataset._signal_scatter if d.reverse_complement else None
        want = cache.window(
            row, d.jitter, out, reverse_complement=d.reverse_complement, perm=perm
        ).numpy()
        got = reader.window(
            row, d.jitter, out, reverse_complement=d.reverse_complement, perm=perm
        ).numpy()
        compared += 1
        mirrored += bool(d.reverse_complement)
        nonzero += bool(want.any())
        if exact:
            if not numpy.array_equal(want, got):
                bad = numpy.argwhere(want != got)[:5].tolist()
                raise SystemExit(
                    "{}: draw {} (row {}, jitter {}, rc {}) differs at {}".format(
                        assay, slot, row, d.jitter, d.reverse_complement, bad
                    )
                )
        else:
            worst = max(worst, float(numpy.abs(want - got).max()))
            if not numpy.allclose(want, got, rtol=1e-6, atol=1e-5):
                bad = numpy.argwhere(~numpy.isclose(want, got, rtol=1e-6, atol=1e-5))[
                    :5
                ].tolist()
                raise SystemExit(
                    "{}: draw {} (row {}, jitter {}, rc {}) differs at {}".format(
                        assay, slot, row, d.jitter, d.reverse_complement, bad
                    )
                )
    print(
        "{:<11} ok  {} draws ({} mirrored, {} with signal), {} channels, worst |diff| {:.2g}, "
        "pileup loader built in {:.1f}s".format(
            assay, compared, mirrored, nonzero, reader.n_channels, worst, built
        ),
        flush=True,
    )
    shutil.rmtree(root, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", required=True, help="dataset.json")
    p.add_argument("--work", required=True, help="scratch for tracks, caches, stores")
    p.add_argument("--assays", nargs="*", default=None)
    p.add_argument("--channels", type=int, default=2)
    p.add_argument("--batches", type=int, default=40, help="per epoch")
    p.add_argument(
        "--loaders",
        nargs="+",
        type=loader_name,
        default=PARITY_LOADERS,
        help="the loaders compared, each against the first; default: %(default)s",
    )
    p.add_argument("--reference", choices=["none", *REFERENCES], default="none")
    p.add_argument("--draws", type=int, default=2000, help="per reference check")
    args = p.parse_args(argv)
    ds = load_dataset(args.data)
    loaders = []
    for name in args.loaders:
        missing = missing_reader(name)
        if missing is None:
            loaders.append(name)
        else:
            print("{:<15} skipped: {}".format(name, missing), flush=True)
    if loaders[:1] != args.loaders[:1] or len(loaders) < min(2, len(args.loaders)):
        p.exit(
            1,
            "nothing to compare: the first loader, {}, and another named "
            "beside it must be readable here\n".format(args.loaders[0]),
        )
    args.loaders = loaders
    for assay in args.assays or list(ds["assays"]):
        check(ds, assay, args.channels, args.batches, args.work, args.loaders)
        if args.reference != "none":
            kind = reference_reader(args.reference)
            check_reference(ds, assay, args.channels, args.draws, args.work, kind)


if __name__ == "__main__":
    main()
