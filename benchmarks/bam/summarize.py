#!/usr/bin/env python3
"""Tabulate a grid's cell reports: one CSV, and Markdown tables per assay.

Usage:
    python3 summarize.py out/full            # writes out/full/summary.csv and summary.md
"""

import csv
import glob
import json
import os
import re
import sys

FIELDS = [
    "loader",
    "phase",
    "assay",
    "channels",
    "vcpus",
    "workers",
    "peaks",
    "n_windows",
    "epoch_samples",
    "ok",
    "oom_killed",
    "n_channels",
    "samples_per_s",
    "first_epoch_samples_per_s",
    "first_batch_s",
    "build_s",
    "pileup_s",
    "select_s",
    "cache_s",
    "other_s",
    "build_peak_anon_gib",
    "build_peak_pss_gib",
    "drain_peak_anon_gib",
    "drain_peak_pss_gib",
    "first_epoch_peak_pss_gib",
    "drain_avg_cores",
    "drain_throttled_s",
    "track_mb",
    "cache_mb",
    "wall_s",
]


LOADER_NAMES = {
    "pileup": "Pre-pileup",
    "dynamic_cached": "Dynamic, cached",
    "dynamic": "Dynamic",
    "bam": "Per-window (pysam)",
    "polarsbio": "Per-window (polars-bio)",
}

STEP_COLS = [
    ("n_windows", "windows"),
    ("pileup_s", "pileup s"),
    ("select_s", "select s"),
    ("cache_s", "cache build s"),
    ("other_s", "other s"),
    ("first_batch_s", "to first batch s"),
    ("cache_mb", "cache MB"),
    ("build_peak_anon_gib", "peak anon GiB"),
]


MODE_COLS = [
    ("build_s", "setup s"),
    ("first_epoch_samples_per_s", "first-epoch samples/s"),
    ("samples_per_s", "steady samples/s"),
    ("build_peak_pss_gib", "setup peak PSS GiB"),
    ("first_epoch_peak_pss_gib", "first-epoch peak PSS GiB"),
    ("drain_peak_pss_gib", "steady peak PSS GiB"),
    ("track_mb", "tracks MB"),
    ("cache_mb", "cache MB"),
]


LABELS = {"channels": "BAMs", "vcpus": "vCPU", "workers": "workers"}


def gib(phase, key):
    v = phase.get(key) if phase else None
    return None if v is None else round(v / 1024, 3)


def row(d):
    a = d.get("args", {})
    ph = d.get("phases", {})
    o = d.get("outcome", {})
    vcpus = d.get("cpus")  # the container's CPU affinity, which run_grid.py sets
    steps = d.get("build_steps_s") or {}
    found = re.search(r"dataset-p(\d+)\.json$", a.get("data", ""))
    return {
        "peaks": int(found.group(1)) if found else None,
        "n_windows": d.get("n_windows"),
        "epoch_samples": d.get("epoch_samples"),
        "pileup_s": steps.get("pileup"),
        "select_s": steps.get("select"),
        "cache_s": steps.get("cache"),
        "other_s": steps.get("other"),
        "loader": a.get("loader"),
        "phase": a.get("phase"),
        "assay": a.get("assay"),
        "channels": a.get("channels"),
        "vcpus": vcpus,
        "workers": a.get("workers") if a.get("phase") != "setup" else None,
        "ok": o.get("ok"),
        "oom_killed": o.get("oom_killed"),
        "n_channels": d.get("n_channels"),
        "samples_per_s": d.get("samples_per_s"),
        "first_epoch_samples_per_s": d.get("first_epoch_samples_per_s"),
        "first_batch_s": d.get("first_batch_s"),
        "build_s": d.get("build_s"),
        "build_peak_anon_gib": gib(ph.get("build"), "peak_anon_mib"),
        "build_peak_pss_gib": gib(ph.get("build"), "peak_pss_mib"),
        "drain_peak_anon_gib": gib(ph.get("drain"), "peak_anon_mib"),
        "drain_peak_pss_gib": gib(ph.get("drain"), "peak_pss_mib"),
        "first_epoch_peak_pss_gib": gib(ph.get("first_epoch"), "peak_pss_mib"),
        "drain_avg_cores": (ph.get("drain") or {}).get("avg_cores"),
        "drain_throttled_s": (ph.get("drain") or {}).get("throttled_s"),
        "track_mb": round(d["track_bytes"] / 1e6, 1) if d.get("track_bytes") else None,
        "cache_mb": round(d["cache_bytes"] / 1e6, 1) if d.get("cache_bytes") else None,
        "wall_s": o.get("wall_s"),
    }


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return "{:,.0f}".format(v) if v >= 100 else "{:.2f}".format(v)
    return str(v)


def table(rows, line, cols, value, title):
    lines = [
        "",
        "**{}**".format(title),
        "",
        "| {} | ".format(LABELS[line[0]])
        + " | ".join("{} {}".format(c, LABELS[cols[0]]) for c in cols[1])
        + " |",
        "|---" * (len(cols[1]) + 1) + "|",
    ]
    for r in line[1]:
        cells = []
        for c in cols[1]:
            hit = [x for x in rows if x[line[0]] == r and x[cols[0]] == c]
            if not hit:
                cells.append("")
            elif not hit[0]["ok"]:
                cells.append("OOM" if hit[0]["oom_killed"] else "failed")
            else:
                cells.append(fmt(hit[0][value]))
        lines.append("| {} | ".format(r) + " | ".join(cells) + " |")
    return lines


def steps_table(rows, by):
    """One row per setup cell: where its seconds went, step by step."""

    keys = ["assay", "channels", "vcpus"] + ([by] if by else [])
    head = (
        ["assay", "BAMs", "vCPU"] + (["peaks"] if by else []) + [h for _, h in STEP_COLS]
    )
    out = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    for r in sorted(rows, key=lambda r: tuple(r[k] for k in keys)):
        cells = [str(r[k]) for k in keys]
        if not r["ok"]:
            cells += ["OOM" if r["oom_killed"] else "failed"] + [""] * (
                len(STEP_COLS) - 1
            )
        else:
            cells += [fmt(r[k]) for k, _ in STEP_COLS]
        out.append("| " + " | ".join(cells) + " |")
    return out


def modes_table(rows):
    """One row per epochs cell: the loaders, each a source and a cache choice, side by side."""

    keys = ["assay", "channels", "vcpus", "workers", "loader"]
    head = ["assay", "channels", "vCPU", "workers", "loader"] + [h for _, h in MODE_COLS]
    out = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    order = {name: i for i, name in enumerate(LOADER_NAMES)}
    for r in sorted(
        rows,
        key=lambda r: tuple(order.get(r[k], 9) if k == "loader" else r[k] for k in keys),
    ):
        cells = [str(r[k]) for k in keys]
        if not r["ok"]:
            cells += ["OOM" if r["oom_killed"] else "failed"] + [""] * (
                len(MODE_COLS) - 1
            )
        else:
            cells += [fmt(r[k]) for k, _ in MODE_COLS]
        out.append("| " + " | ".join(cells) + " |")
    return out


def main(argv=None):
    root = (argv or sys.argv[1:])[0]
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "*.json"))):
        with open(f) as fh:
            d = json.load(fh)
        if "outcome" in d:
            rows.append(row(d))
    with open(os.path.join(root, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    md = ["# BAM loader benchmark: {}".format(os.path.basename(os.path.normpath(root)))]

    def val(k):
        return sorted({r[k] for r in rows if r[k] is not None})

    n_cells = len(rows)
    swept = [r for r in rows if r["peaks"] is not None]
    rows = [r for r in rows if r["peaks"] is None]
    if swept:
        md += ["", "## Setup by peak count (pileup loader)", ""]
        md += steps_table(swept, "peaks")
    modes = [r for r in rows if r["phase"] == "epochs"]
    if modes:
        md += ["", "## Sources and cache choices", ""]
        md += modes_table(modes)
    setups = [r for r in rows if r["phase"] == "setup"]
    if setups:
        md += ["", "## Setup by step (pileup loader)", ""]
        md += steps_table(setups, None)

    for assay in val("assay"):
        a = [r for r in rows if r["assay"] == assay]
        md += ["", "## {}".format(assay)]
        setup = [r for r in a if r["phase"] == "setup"]
        if setup:
            md += table(
                setup,
                ("channels", val("channels")),
                ("vcpus", val("vcpus")),
                "first_batch_s",
                "Pileup loader setup: BAMs to first batch, seconds (rows: BAMs)",
            )
            md += table(
                setup,
                ("channels", val("channels")),
                ("vcpus", val("vcpus")),
                "build_peak_anon_gib",
                "Pileup loader setup: peak anonymous memory, GiB",
            )
        for loader in LOADER_NAMES:
            d = [r for r in a if r["loader"] == loader and r["phase"] == "drain"]
            for v in val("vcpus"):
                dv = [r for r in d if r["vcpus"] == v]
                if dv:
                    md += table(
                        dv,
                        ("channels", val("channels")),
                        ("workers", val("workers")),
                        "samples_per_s",
                        "{} loader, {} vCPU: samples/s (rows: BAMs)".format(
                            LOADER_NAMES[loader], v
                        ),
                    )
            if d:
                md += table(
                    [r for r in d if r["vcpus"] == max(val("vcpus"))],
                    ("channels", val("channels")),
                    ("workers", val("workers")),
                    "drain_peak_pss_gib",
                    "{} loader, {} vCPU: drain peak PSS, GiB".format(
                        LOADER_NAMES[loader],
                        max(val("vcpus")),
                    ),
                )
    with open(os.path.join(root, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("{} cells -> {}".format(n_cells, os.path.join(root, "summary.{csv,md}")))


if __name__ == "__main__":
    main()
