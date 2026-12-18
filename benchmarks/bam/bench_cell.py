#!/usr/bin/env python
"""Run one benchmark cell, measured, inside a resource-capped container.

A cell is one loader (a source and a cache choice, as bam_reader.py names
them: pileup, dynamic_cached, dynamic, or any <source>+<cache>; or a
reference reader: bam or polarsbio), one assay, one channel count and one
phase.

--phase setup   (pileup loader only) builds quadrat's loader from the BAMs
                with an empty track directory and cache, and reads its first
                batch: the cost of getting from BAMs to training.
--phase drain   builds the loader (for the pileup loader, over the tracks and
                the stores the setup cell left in --work) and drains it: enough warm-up
                batches for every worker to hand over its first fetch (at
                least --warmup), then --seconds or --batches, whichever ends
                first,
                going round epochs if one ends.
--phase epochs  builds the loader from nothing (fresh directories under
                --work), then draws one whole epoch, timed, and then draws
                for --seconds more: setup, first-epoch and steady-state
                samples/s in one cell, the comparison the loaders are
                weighed on. An ``on`` cache fills its store in the first
                epoch and serves from it after; a ``warm`` one fills it in
                the setup.

The pileup loader's setup cell names its track directory, under --work,
only so its drain cells can reuse what it piled up. Piling up into the
default track directory, or into a scratch one, is the same work.

The report goes to --out as JSON, rewritten as the run goes, so a run the
OOM killer ends leaves its last measurements.
"""

import argparse
import gc
import os
import shutil
import time

from bam_reader import build_bam_loader, build_loader, load_dataset, missing_reader
from loaders import REFERENCES, loader_name
from measure import Recorder

import quadrat.cache
import quadrat.loader


class StepTimer:
    """Time a loader build's setup steps by wrapping what the loader calls.

    `quadrat.loader.build_training_loader` calls the first three through its
    own module namespace, and ``warm()`` calls the store's ``fill``, so
    replacing them there times each call without changing it:

    pileup   ``_prepared``: each source prepared, which for a ``whole`` source
             is DataFusion piling every BAM up into tracks
    select   ``readable_windows`` and ``_drawn_windows``: which loci become
             windows, the readers' construction, and the per-peak totals the
             outlier test reads, which also fill the stores with those windows
    cache    `quadrat.cache.WindowSignalCache.fill`, as a ``warm`` cache's
             ``warm()`` calls it: the stores filled with every other kept
             window
    """

    NAMES = {
        (quadrat.loader, "_prepared"): "pileup",
        (quadrat.loader, "readable_windows"): "select",
        (quadrat.loader, "_drawn_windows"): "select",
        (quadrat.cache.WindowSignalCache, "fill"): "cache",
    }

    def __init__(self):
        self.seconds = {}

    def __enter__(self):
        self._saved = {}
        for (owner, name), step in self.NAMES.items():
            original = self._saved[owner, name] = getattr(owner, name)
            setattr(owner, name, self._timed(original, step))
        return self

    def __exit__(self, *exc):
        for (owner, name), original in self._saved.items():
            setattr(owner, name, original)

    def steps(self, total):
        s = self.seconds
        out = {
            "pileup": s.get("pileup", 0.0),
            "select": s.get("select", 0.0),
            "cache": s.get("cache", 0.0),
        }
        out["other"] = max(0.0, total - sum(out.values()))
        return {k: round(v, 3) for k, v in out.items()}

    def _timed(self, fn, step):
        def timed(*args, **kwargs):
            t = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self.seconds[step] = (
                    self.seconds.get(step, 0.0) + time.perf_counter() - t
                )

        return timed


def tree_bytes(path):
    return sum(
        os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
    )


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--loader", type=loader_name, required=True)
    p.add_argument("--phase", choices=["setup", "drain", "epochs"], required=True)
    p.add_argument("--assay", required=True)
    p.add_argument("--channels", type=int, required=True)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--batches", type=int, default=0, help="0: no cap but --seconds")
    p.add_argument(
        "--warmup", type=int, default=2, help="at least this many warm-up batches"
    )
    p.add_argument("--data", default="/data/dataset.json")
    p.add_argument("--work", default="/work")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.phase == "setup" and args.loader != "pileup":
        p.error("only the pileup loader has a setup phase")

    ds = load_dataset(args.data)
    report = {
        "args": vars(args),
        "run": os.path.splitext(os.path.basename(args.out))[0],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
    }
    rec = Recorder(args.out, report)
    tracks = os.path.join(args.work, "tracks")
    cache = os.path.join(args.work, "cache")
    if args.phase == "epochs":
        # From nothing, as the docstring states, whatever --work holds.
        for path in (tracks, cache):
            shutil.rmtree(path, ignore_errors=True)
    workers = 0 if args.phase == "setup" else args.workers
    missing = missing_reader(args.loader)
    if missing is not None:
        # A loader whose reader cannot be made here, as regions[oxbow]
        # without oxbow2, is recorded as skipped rather than failed.
        report.update(status="skipped", skipped=missing)
        rec.save()
        return
    try:
        t0 = time.perf_counter()
        timer = StepTimer()
        with rec.phase("build"), timer:
            if args.loader in REFERENCES:
                loader = build_bam_loader(
                    ds,
                    args.assay,
                    args.channels,
                    workers,
                    reader=args.loader,
                )
            else:
                loader = build_loader(
                    ds,
                    args.assay,
                    args.channels,
                    workers,
                    loader=args.loader,
                    cache_dir=cache,
                    track_dir=tracks,
                    verbose=True,
                )
        report["build_s"] = round(time.perf_counter() - t0, 3)
        report["build_steps_s"] = timer.steps(report["build_s"])
        report["n_channels"] = loader.dataset.signal_cache.n_channels
        report["n_windows"] = loader.dataset.signal_cache.n_windows
        report["epoch_samples"] = len(loader.dataset)
        report["fetch_size"] = loader.loader.batch_size
        report["track_bytes"] = tree_bytes(tracks)
        report["cache_bytes"] = tree_bytes(cache)
        gc.collect()

        if args.phase == "epochs":
            # One whole epoch, timed from its first pull, then a steady drain
            # that may cross into later epochs.
            n = s = 0
            with rec.phase("first_epoch"):
                start = time.perf_counter()
                for batch in loader:
                    if n == 0:
                        report["first_batch_s"] = round(time.perf_counter() - t0, 3)
                        report["shapes"] = [list(t.shape) for t in batch]
                    n += 1
                    s += len(batch[0])
                wall = time.perf_counter() - start
            report.update(
                first_epoch_batches=n,
                first_epoch_s=round(wall, 3),
                first_epoch_samples_per_s=round(s / wall, 1) if wall else None,
                cache_bytes_after_first_epoch=tree_bytes(cache),
            )
            rec.save()
            n = s = 0
            with rec.phase("drain"):
                start = time.perf_counter()
                while time.perf_counter() - start < args.seconds:
                    for batch in loader:
                        n += 1
                        s += len(batch[0])
                        if time.perf_counter() - start >= args.seconds:
                            break
                wall = time.perf_counter() - start
            report.update(
                batches=n,
                samples=s,
                drain_s=round(wall, 3),
                samples_per_s=round(s / wall, 1) if wall else None,
            )
            report["status"] = "ok"
            return

        it = iter(loader)

        def next_batch():
            nonlocal it
            try:
                return next(it)
            except StopIteration:
                it = iter(loader)
                return next(it)

        # Every worker's first fetch, so the drain starts from a steady state.
        per_fetch = max(1, report["fetch_size"] // ds["batch_size"])
        warmup = (
            1 if args.phase == "setup" else max(args.warmup, workers * per_fetch + 1)
        )
        report["warmup_batches"] = warmup
        with rec.phase("warmup"):
            for i in range(warmup):
                batch = next_batch()
                if i == 0:
                    report["first_batch_s"] = round(time.perf_counter() - t0, 3)
                    report["shapes"] = [list(t.shape) for t in batch]
        rec.save()

        if args.phase == "drain":
            n = s = 0
            with rec.phase("drain"):
                start = time.perf_counter()
                while (
                    not args.batches or n < args.batches
                ) and time.perf_counter() - start < args.seconds:
                    batch = next_batch()
                    n += 1
                    s += len(batch[0])
                wall = time.perf_counter() - start
            report.update(
                batches=n,
                samples=s,
                drain_s=round(wall, 3),
                samples_per_s=round(s / wall, 1) if wall else None,
            )
        report["status"] = "ok"
    finally:
        rec.save()


if __name__ == "__main__":
    main()
