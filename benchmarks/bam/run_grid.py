#!/usr/bin/env python3
"""Run bench_cell.py across the BAM-loader grid, one container at a time.

Runs on the host. A *series* is one assay, channel count and vCPU count.
It runs in this order:

1. The pileup loader's setup cell, which piles the BAMs up into a fresh
   work directory.
2. Its drain cells, one per worker count.
3. The ``dynamic`` loader's drain cells, and the reference loaders'
   (``bam`` and ``polarsbio``), which read every draw from the BAMs.
4. Removing the work directory.

The ``modes`` and ``sources`` grids run instead one ``epochs`` cell per
loader and worker count, each from a fresh work directory: setup,
first-epoch and steady-state samples/s, and peak memory, for each loader on
the same grid. A loader is a source and a cache choice, as bam_reader.py
names them: the ``modes`` grids run the three named ones, and the
``sources`` grids every pairing of a ``whole`` or ``regions`` source with
a cache of ``on``, ``warm`` or ``off``. ``--loaders`` runs any others on
either, ``bigwig+on`` among them where the manifest lists bigWigs.

Each cell is `docker run --cpuset-cpus 0-(v-1) --cpus v --memory M
--memory-swap M` (no swap). The cpuset matters: quadrat sizes DataFusion
and its builds to the CPUs in its affinity, which a bare --cpus quota
leaves at the whole VM. After a cell exits, its container is inspected for
the exit code and an OOM kill, and both go into the cell's JSON as
``outcome``. A cell whose JSON already has an outcome is skipped, so an
interrupted grid resumes where it stopped.

Usage:
    python3 run_grid.py smoke
    python3 run_grid.py full
    python3 run_grid.py full --only spliced --dry-run
    python3 run_grid.py modes-smoke --memory 8g
    python3 run_grid.py modes --memory 8g
    python3 run_grid.py sources-smoke --memory 8g
    python3 run_grid.py sources --memory 8g --loaders bigwig+on bigwig+off
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

from loaders import LOADERS, PAIRINGS, REFERENCES, loader_name

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGE = "quadrat-bambench"
ASSAYS = ["five_prime", "midpoint", "span", "spliced"]
LOADERS = list(LOADERS)
REFERENCES = list(REFERENCES)
GRIDS = {
    "smoke": dict(
        assays=["five_prime", "spliced"], channels=[1, 4], vcpus=[1, 4], workers=[0, 2]
    ),
    "full": dict(
        assays=ASSAYS,
        channels=[1, 2, 4, 8, 16],
        vcpus=[1, 2, 4, 8],
        workers=[0, 1, 2, 4, 8],
    ),
    # Setup against peak count: make_loci.py's variants over the same BAMs,
    # pileup setup cells only (no workers, so no drains).
    "peaks": dict(
        assays=["five_prime", "span"],
        channels=[4],
        vcpus=[4],
        workers=[],
        peaks=[5000, 10000, 20000, 40000],
    ),
    # The three named loaders on one grid: one epochs cell per loader.
    "modes-smoke": dict(
        assays=["five_prime", "spliced"],
        channels=[2],
        vcpus=[2],
        workers=[2],
        epochs=True,
    ),
    "modes": dict(
        assays=ASSAYS,
        channels=[1, 4, 16],
        vcpus=[4],
        workers=[0, 4],
        epochs=True,
    ),
    # Every pairing of a source and a cache on one grid, likewise.
    "sources-smoke": dict(
        assays=["five_prime", "spliced"],
        channels=[2],
        vcpus=[2],
        workers=[2],
        epochs=True,
        loaders=PAIRINGS,
    ),
    "sources": dict(
        assays=ASSAYS,
        channels=[1, 4, 16],
        vcpus=[4],
        workers=[0, 4],
        epochs=True,
        loaders=PAIRINGS,
    ),
}


def series(grid):
    g = GRIDS[grid]
    for peaks in g.get("peaks", [None]):
        for assay in g["assays"]:
            for channels in g["channels"]:
                for vcpus in g["vcpus"]:
                    yield assay, channels, vcpus, g["workers"], peaks


def cell_name(loader, phase, label, workers=None):
    name = "{}-{}-{}".format(loader, phase, label)
    return name if workers is None else name + "-w{}".format(workers)


def docker(args, *cmd, **kw):
    return subprocess.run(["docker", *cmd], **kw)


def run_cell(args, name, vcpus, work, cell_args, dataset):
    out_dir = os.path.join(args.out, args.grid)
    os.makedirs(out_dir, exist_ok=True)
    report = os.path.join(out_dir, name + ".json")
    if os.path.exists(report) and not args.force:
        with open(report) as f:
            data = json.load(f)
        if "outcome" in data:
            return data
    # Docker allows no ``+``, ``[`` or ``]`` in a container's name, and a
    # loader's may have them.
    container = "qbam-" + re.sub(r"[+\[\]]", "-", name)
    cmd = [
        "run",
        "--name",
        container,
        "--cpuset-cpus",
        "0-{}".format(vcpus - 1),
        "--cpus",
        str(vcpus),
        "--memory",
        args.memory,
        "--memory-swap",
        args.memory,
        "--shm-size",
        args.shm,
        "-v",
        "{}:/harness:ro".format(HERE),
        "-v",
        "{}:/data:ro".format(args.data),
        "-v",
        "{}:/work".format(args.work),
        "-v",
        "{}:/out".format(out_dir),
        args.image,
        "python",
        "/harness/bench_cell.py",
        "--data",
        "/data/{}".format(dataset),
        "--work",
        "/work/" + work,
        "--seconds",
        str(args.seconds),
        "--out",
        "/out/{}.json".format(name),
    ] + cell_args
    print("[{}] {}".format(time.strftime("%H:%M:%S"), name), flush=True)
    if args.dry_run:
        print("  docker " + " ".join(cmd))
        return {"outcome": {"ok": True}}
    docker(args, "rm", "-f", container, capture_output=True)
    t0 = time.time()
    with open(os.path.join(out_dir, name + ".log"), "w") as log:
        docker(args, *cmd, stdout=log, stderr=subprocess.STDOUT)
    state = json.loads(
        docker(
            args,
            "inspect",
            "-f",
            "{{json .State}}",
            container,
            capture_output=True,
            text=True,
        ).stdout
        or "{}"
    )
    docker(args, "rm", "-f", container, capture_output=True)
    try:
        with open(report) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {"run": name, "status": "no report"}
    code = state.get("ExitCode")
    data["outcome"] = {
        "exit": code,
        "oom_killed": bool(state.get("OOMKilled")),
        "ok": code == 0 and data.get("status") in ("ok", "skipped"),
        "skipped": data.get("status") == "skipped",
        "wall_s": round(time.time() - t0, 1),
    }
    with open(report, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    o = data["outcome"]
    print(
        "  -> {} exit={} oom={} {} {}".format(
            ("skipped" if o["skipped"] else "ok") if o["ok"] else "FAILED",
            code,
            o["oom_killed"],
            "{} samples/s".format(data.get("samples_per_s"))
            if data.get("samples_per_s")
            else "",
            "first batch {}s".format(data.get("first_batch_s"))
            if data.get("first_batch_s")
            else "",
        ),
        flush=True,
    )
    return data


def clear_work(args, work):
    if not args.dry_run:
        docker(
            args,
            "run",
            "--rm",
            "-v",
            "{}:/work".format(args.work),
            args.image,
            "rm",
            "-rf",
            "/work/" + work,
            capture_output=True,
        )


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("grid", choices=sorted(GRIDS))
    p.add_argument("--image", default=IMAGE)
    p.add_argument(
        "--only", default=None, help="run only series whose label contains this"
    )
    p.add_argument(
        "--loaders",
        nargs="*",
        default=None,
        type=loader_name,
        help="default: the grid's own on a modes or sources grid, every named "
        "loader and reference otherwise (only pileup, dynamic and the "
        "references have drain cells)",
    )
    # Named volumes, on the Docker VM's own disk: a bind mount from macOS goes
    # through virtiofs, which would distort the file reads being measured.
    p.add_argument(
        "--data", default="qbam-data", help="volume holding make_bams.py's output"
    )
    p.add_argument(
        "--dataset",
        default="bam-synth/dataset.json",
        help="manifest, relative to the data volume",
    )
    p.add_argument(
        "--work",
        default="qbam-work",
        help="volume for a whole source's tracks, and the window cache's stores",
    )
    p.add_argument("--memory", default="32g")
    p.add_argument(
        "--shm", default="4g", help="/dev/shm, which worker fetches pass through"
    )
    p.add_argument("--seconds", type=float, default=20.0, help="drain length")
    p.add_argument("--out", default=os.path.join(HERE, "out"))
    p.add_argument(
        "--force", action="store_true", help="rerun cells that have an outcome"
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.loaders is None:
        args.loaders = GRIDS[args.grid].get(
            "loaders",
            LOADERS if GRIDS[args.grid].get("epochs") else LOADERS + REFERENCES,
        )

    for assay, channels, vcpus, workers, peaks in series(args.grid):
        label = "{}-n{:02d}-c{}".format(assay, channels, vcpus)
        dataset = args.dataset
        if peaks is not None:
            label += "-p{}".format(peaks)
            # dataset.json -> dataset-p{N}.json beside it, as make_loci.py names it
            dataset = os.path.join(
                os.path.dirname(args.dataset), "dataset-p{}.json".format(peaks)
            )
        if args.only and args.only not in label:
            continue
        print("== " + label, flush=True)
        common = ["--assay", assay, "--channels", str(channels)]
        if GRIDS[args.grid].get("epochs"):
            for loader in args.loaders:
                for w in workers:
                    work = "{}-{}-w{}".format(label, loader, w)
                    clear_work(args, work)
                    run_cell(
                        args,
                        cell_name(loader, "epochs", label, w),
                        vcpus,
                        work,
                        ["--loader", loader, "--phase", "epochs", "--workers", str(w)]
                        + common,
                        dataset,
                    )
                    clear_work(args, work)
            continue
        if "pileup" in args.loaders:
            setup = run_cell(
                args,
                cell_name("pileup", "setup", label),
                vcpus,
                label,
                ["--loader", "pileup", "--phase", "setup"] + common,
                dataset,
            )
            if setup.get("outcome", {}).get("ok"):
                for w in workers:
                    run_cell(
                        args,
                        cell_name("pileup", "drain", label, w),
                        vcpus,
                        label,
                        ["--loader", "pileup", "--phase", "drain", "--workers", str(w)]
                        + common,
                        dataset,
                    )
            else:
                print("  setup failed; skipping the pileup loader's drains", flush=True)
        for kind in ("dynamic",) + tuple(REFERENCES):
            if kind not in args.loaders or not workers:
                continue
            for w in workers:
                run_cell(
                    args,
                    cell_name(kind, "drain", label, w),
                    vcpus,
                    label,
                    ["--loader", kind, "--phase", "drain", "--workers", str(w)] + common,
                    dataset,
                )
        clear_work(args, label)
    print("GRID_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
