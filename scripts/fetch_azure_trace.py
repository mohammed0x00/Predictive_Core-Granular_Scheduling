#!/usr/bin/env python3
"""Reproducible extraction pipeline for the bundled Azure Functions 2019
trace sample used by src/azure_trace.py (data/azure_functions_2019_sample_*.csv).

This script downloads the REAL, full public dataset from Microsoft's Azure
Public Dataset project and re-derives the same (or, with different
parameters, a different) sample. It is provided so the bundled sample is
fully reproducible and so the sample can be extended (more functions, a
different day, a different time window, all 46,412 functions instead of a
tractable subset) -- see --help.

Usage:
    python scripts/fetch_azure_trace.py                  # reproduce the bundled sample
    python scripts/fetch_azure_trace.py --num-functions 20 --window-len 60

Source: https://github.com/Azure/AzurePublicDataset (CC-BY 4.0). If you use
this data, cite Shahrad et al., "Serverless in the Wild", USENIX ATC 2020.

Network note: the dataset's own documentation (AzureFunctionsDataset2019.md)
links to an azurepublicdatasettraces.blob.core.windows.net URL. As of this
writing that specific archive is ALSO mirrored on GitHub Releases (see
RELEASE_URL below), which is what this script uses; if that mirror is ever
removed, download the .tar.xz from the blob storage link in
AzureFunctionsDataset2019.md instead and pass --archive-path.
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

RELEASE_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-functions-2019/azurefunctions_dataset2019_azurefunctions-dataset2019.tar.xz"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def download_archive(dest: Path) -> Path:
    if dest.exists():
        print(f"Using cached archive at {dest}")
        return dest
    print(f"Downloading {RELEASE_URL} ...")
    urllib.request.urlretrieve(RELEASE_URL, dest)
    print(f"Downloaded {dest.stat().st_size / 1e6:.1f} MB")
    return dest


def extract_day(archive_path: Path, day: int, workdir: Path) -> tuple[Path, Path]:
    workdir.mkdir(parents=True, exist_ok=True)
    inv_name = f"invocations_per_function_md.anon.d{day:02d}.csv"
    dur_name = f"function_durations_percentiles.anon.d{day:02d}.csv"
    with tarfile.open(archive_path, mode="r:xz") as tar:
        for member_name in (inv_name, dur_name):
            member = tar.getmember(member_name)
            tar.extract(member, path=workdir, filter="data")
    return workdir / inv_name, workdir / dur_name


def select_functions(inv_path: Path, num_functions: int, rank_lo: int, rank_hi: int, seed: int):
    rows = []
    with open(inv_path, newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        for row in reader:
            counts = [int(x) if x else 0 for x in row[4:] if x != ""]
            rows.append((sum(counts), row[0], row[1], row[2], row[3], counts))
    rows.sort(key=lambda item: -item[0])
    candidates = rows[rank_lo:rank_hi]

    by_trigger = defaultdict(list)
    for total, owner, app, func, trigger, counts in candidates:
        by_trigger[trigger].append((total, owner, app, func, trigger, counts))
    # Deterministic order (not dict insertion order, which depends on which
    # trigger happens to appear first in the ranked candidate slice).
    trigger_order = sorted(by_trigger.keys())

    # Round-robin across trigger types, alternating between a higher-rate and
    # a lower-rate function within each type (quartile positions), until
    # num_functions is reached -- gives a mix of trigger types and rates
    # without depending on dict/hash ordering.
    selection = []
    quartile_cursor = defaultdict(int)  # 0 -> upper-quartile pick, 1 -> lower-quartile pick
    while len(selection) < num_functions:
        progressed = False
        for trigger in trigger_order:
            if len(selection) >= num_functions:
                break
            items = by_trigger[trigger]
            if not items:
                continue
            slot = quartile_cursor[trigger]
            idx = len(items) // 4 if slot == 0 else min(3 * len(items) // 4, len(items) - 1)
            if idx >= len(items):
                continue
            selection.append(items[idx])
            quartile_cursor[trigger] += 1
            progressed = True
        if not progressed:
            break
    return selection[:num_functions]


def write_sample(selection, dur_path: Path, window_start: int, window_len: int, out_dir: Path) -> None:
    keys = {(owner, app, func) for _, owner, app, func, _, _ in selection}
    dur_by_key = {}
    with open(dur_path, newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["HashOwner"], row["HashApp"], row["HashFunction"])
            if key in keys:
                dur_by_key[key] = row

    out_dir.mkdir(parents=True, exist_ok=True)
    inv_out = out_dir / "azure_functions_2019_sample_invocations.csv"
    dur_out = out_dir / "azure_functions_2019_sample_durations.csv"

    with open(inv_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["function_id", "trigger", "hash_owner", "hash_app", "hash_function"]
            + [f"min_{i}" for i in range(window_len)]
        )
        for idx, (total, owner, app, func, trigger, counts) in enumerate(selection):
            fid = f"azure-fn-{idx:02d}-{trigger}"
            window = counts[window_start : window_start + window_len]
            writer.writerow([fid, trigger, owner[:16], app[:16], func[:16]] + window)

    with open(dur_out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["function_id", "trigger", "average_ms", "count", "minimum_ms", "maximum_ms",
             "p0_ms", "p1_ms", "p25_ms", "p50_ms", "p75_ms", "p99_ms", "p100_ms"]
        )
        for idx, (total, owner, app, func, trigger, counts) in enumerate(selection):
            fid = f"azure-fn-{idx:02d}-{trigger}"
            d = dur_by_key.get((owner, app, func))
            if d is None:
                continue
            writer.writerow(
                [fid, trigger, d["Average"], d["Count"], d["Minimum"], d["Maximum"],
                 d["percentile_Average_0"], d["percentile_Average_1"], d["percentile_Average_25"],
                 d["percentile_Average_50"], d["percentile_Average_75"], d["percentile_Average_99"],
                 d["percentile_Average_100"]]
            )
    print(f"Wrote {inv_out} and {dur_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-path", type=Path, default=DATA_DIR / "_raw" / "azurefunctions-dataset2019.tar.xz")
    parser.add_argument("--day", type=int, default=1, help="Trace day, 1-14.")
    parser.add_argument("--num-functions", type=int, default=8)
    parser.add_argument("--rank-lo", type=int, default=40, help="Skip the busiest RANK_LO functions (mega-scale, not comparable to a small simulated cluster).")
    parser.add_argument("--rank-hi", type=int, default=400)
    parser.add_argument("--window-start", type=int, default=800, help="First minute (0-1439) of the extracted window.")
    parser.add_argument("--window-len", type=int, default=90, help="Window length in minutes.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    args.archive_path.parent.mkdir(parents=True, exist_ok=True)
    archive = download_archive(args.archive_path)
    inv_path, dur_path = extract_day(archive, args.day, args.archive_path.parent / "extracted")
    selection = select_functions(inv_path, args.num_functions, args.rank_lo, args.rank_hi, args.seed)
    print(f"Selected {len(selection)} functions:")
    for total, owner, app, func, trigger, counts in selection:
        print(f"  trigger={trigger:14s} daily_total={total:8d} daily_mean_rate={total/86400:6.2f} req/s")
    write_sample(selection, dur_path, args.window_start, args.window_len, args.out_dir)


if __name__ == "__main__":
    main()
