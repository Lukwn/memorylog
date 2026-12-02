"""Measure CPU and memory of a running memorylog daemon.

Usage: uv run python scripts/measure_idle.py [--seconds 600] [--pid PID]
Prints a Markdown table row for the README.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import psutil


def find_daemon() -> psutil.Process | None:
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or []).lower()
        if "memorylog" in cmd and "daemon" in cmd and "measure_idle" not in cmd:
            return proc
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--pid", type=int, default=None)
    args = ap.parse_args()

    proc = psutil.Process(args.pid) if args.pid else find_daemon()
    if proc is None:
        print("No encuentro el proceso del daemon; usa --pid.", file=sys.stderr)
        return 1

    proc.cpu_percent(None)
    cpu: list[float] = []
    rss: list[int] = []
    uss: list[int] = []
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        time.sleep(1)
        cpu.append(proc.cpu_percent(None))  # % of one core
        mem = proc.memory_full_info()
        rss.append(mem.rss)
        uss.append(mem.uss)

    cores = psutil.cpu_count() or 1
    mb = 1024 * 1024
    print(f"PID {proc.pid}, {len(cpu)} muestras de 1 s, {cores} CPUs lógicas")
    print(
        "| CPU media (1 núcleo) | CPU p95 | CPU máx | CPU media (total equipo)"
        " | RSS medio | USS medio |"
    )
    print("|---|---|---|---|---|---|")
    p95 = statistics.quantiles(cpu, n=20)[-1] if len(cpu) >= 20 else max(cpu)
    print(
        f"| {statistics.mean(cpu):.2f} % | {p95:.1f} % | {max(cpu):.1f} % "
        f"| {statistics.mean(cpu) / cores:.3f} % "
        f"| {statistics.mean(rss) / mb:.0f} MB | {statistics.mean(uss) / mb:.0f} MB |"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
