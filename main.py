"""
JSSP — Ant Colony Optimization runner.
Usage:
    python main.py ta01.txt
    python main.py ta01.txt ta31.txt
"""

import sys
import os
import time
import colorsys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from jssp_parser import parse_instance
from aco_jssp import JSSPSolver, ACO

# Best-known solutions for Taillard benchmarks
BEST_KNOWN = {
    "ta01": 1231, "ta02": 1244, "ta03": 1218, "ta04": 1175, "ta05": 1224,
    "ta06": 1238, "ta07": 1227, "ta08": 1217, "ta09": 1274, "ta10": 1241,
    "ta11": 1357, "ta12": 1367, "ta13": 1342, "ta14": 1345, "ta15": 1339,
    "ta16": 1360, "ta17": 1462, "ta18": 1396, "ta19": 1332, "ta20": 1348,
    "ta21": 1642, "ta22": 1600, "ta23": 1557, "ta24": 1644, "ta25": 1595,
    "ta26": 1643, "ta27": 1680, "ta28": 1603, "ta29": 1625, "ta30": 1584,
    "ta31": 1764, "ta32": 1774, "ta33": 1778, "ta34": 1828, "ta35": 2007,
    "ta36": 1819, "ta37": 1771, "ta38": 1673, "ta39": 1795, "ta40": 1669,
}

RESULTS_DIR = "results"
N_RUNS = 10
N_ANTS = 20
N_ITERS = 1000


def instance_name(filepath):
    return os.path.splitext(os.path.basename(filepath))[0]


def distinct_colors(n):
    colors = []
    for i in range(n):
        h = i / n
        s = 0.65 + 0.25 * (i % 2)
        v = 0.85 + 0.15 * ((i // 2) % 2)
        colors.append(colorsys.hsv_to_rgb(h, s, v))
    return colors


# ------------------------------------------------------------------
# Gantt chart
# ------------------------------------------------------------------

def plot_gantt(schedule, n_jobs, n_machines, name, makespan, out_dir):
    fig, ax = plt.subplots(figsize=(max(14, makespan / 80), max(6, n_machines * 0.5)))
    colors = distinct_colors(n_jobs)

    for (j, k), (start, end, m) in schedule.items():
        dur = end - start
        ax.barh(m, dur, left=start, height=0.7,
                color=colors[j], edgecolor="black", linewidth=0.3)
        if dur > makespan * 0.018:
            ax.text(start + dur / 2, m, str(j),
                    ha="center", va="center", fontsize=5.5, fontweight="bold")

    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Machine", fontsize=11)
    ax.set_yticks(range(n_machines))
    ax.set_yticklabels([f"M{m}" for m in range(n_machines)])
    ax.set_title(f"Gantt — {name}  (ACO, makespan = {makespan})", fontsize=13)
    ax.set_xlim(0, makespan * 1.02)
    ax.invert_yaxis()

    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[j]) for j in range(n_jobs)]
    ncol = min(n_jobs, 10)
    ax.legend(handles, [f"J{j}" for j in range(n_jobs)],
              loc="upper right", ncol=ncol, fontsize=6, framealpha=0.85)

    plt.tight_layout()
    path = os.path.join(out_dir, f"gantt_{name}.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


# ------------------------------------------------------------------
# Convergence plot
# ------------------------------------------------------------------

def plot_convergence(all_conv, name, bks, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))

    max_len = max(len(c) for c in all_conv)
    padded = np.array([c + [c[-1]] * (max_len - len(c)) for c in all_conv])

    for i, conv in enumerate(all_conv):
        ax.plot(conv, alpha=0.25, linewidth=0.7, color="steelblue")

    avg = padded.mean(axis=0)
    ax.plot(avg, color="red", linewidth=2, label="Average")

    if bks is not None:
        ax.axhline(y=bks, color="green", linestyle="--", linewidth=1.2,
                   label=f"BKS = {bks}")

    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Best Makespan", fontsize=11)
    ax.set_title(f"Convergence — {name}  (ACO)", fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(out_dir, f"convergence_{name}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ------------------------------------------------------------------
# Experiment runner
# ------------------------------------------------------------------

def run_instance(filepath):
    name = instance_name(filepath)
    bks = BEST_KNOWN.get(name)
    n_jobs, n_machines, jobs = parse_instance(filepath)
    solver = JSSPSolver(n_jobs, n_machines, jobs)

    print(f"\n{'=' * 62}")
    print(f"  Instance : {name}  ({n_jobs} jobs x {n_machines} machines)")
    if bks:
        print(f"  BKS      : {bks}")
    print(f"{'=' * 62}")

    n_iters = N_ITERS
    all_ms = []
    all_conv = []
    best_ms = float("inf")
    best_sched = None

    t0 = time.perf_counter()

    for run in range(N_RUNS):
        seed = run * 42 + 7
        aco = ACO(solver, n_ants=N_ANTS, n_iterations=n_iters,
                  alpha=1.0, beta=2.0, rho=0.1, q0=0.9,
                  use_local_search=True, seed=seed)
        ms, sched, conv = aco.solve(verbose=False)
        all_ms.append(ms)
        all_conv.append(conv)
        if ms < best_ms:
            best_ms = ms
            best_sched = sched
        print(f"    Run {run + 1:2d}/{N_RUNS}  makespan = {ms}")

    elapsed = time.perf_counter() - t0

    # ---- statistics ----
    arr = np.array(all_ms, dtype=float)
    stats = {
        "Best": int(arr.min()),
        "Worst": int(arr.max()),
        "Average": float(arr.mean()),
        "Std Dev": float(arr.std()),
        "Gap %": ((arr.min() - bks) / bks * 100) if bks else None,
    }

    print(f"\n  {'─' * 30}")
    print(f"  {'Statistic':<12} {'Value':>12}")
    print(f"  {'─' * 30}")
    for k, v in stats.items():
        if v is None:
            print(f"  {k:<12} {'N/A':>12}")
        elif isinstance(v, int):
            print(f"  {k:<12} {v:>12d}")
        else:
            print(f"  {k:<12} {v:>12.2f}")
    print(f"  {'─' * 30}")
    print(f"  Total time : {elapsed:.1f}s  ({elapsed / N_RUNS:.1f}s / run)")

    # ---- charts ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    gp = plot_gantt(best_sched, n_jobs, n_machines, name, best_ms, RESULTS_DIR)
    cp = plot_convergence(all_conv, name, bks, RESULTS_DIR)
    print(f"  Gantt      : {gp}")
    print(f"  Convergence: {cp}")

    return stats


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <instance.txt> [instance2.txt ...]")
        sys.exit(1)

    for fp in sys.argv[1:]:
        if not os.path.isfile(fp):
            print(f"File not found: {fp}")
            continue
        run_instance(fp)


if __name__ == "__main__":
    main()
