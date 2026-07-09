"""Run the baseline and fairdecode schedulers on one shared workload.

Both policies see the identical request trace on an identical server. The only
difference is which waiting request enters a freed decode slot. The script
prints a comparison table, writes docs/metrics.json, and renders the before and
after comparison chart to docs/before_after.png.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fairdecode import (
    generate_workload, ServingSimulator, FIFOPolicy, DRRPolicy, summarize,
)
from fairdecode.workload import default_tenants

MAX_BATCH = 8            # concurrent decode slots
STEP_TIME_MS = 10.0      # ms per decode iteration (one token per active seq)
OBS_MS = 60_000.0        # observation window
SEED = 7
DRR_QUANTUM = 64.0       # base deficit credited per DRR sweep visit


def run_once(policy, tenants):
    reqs = generate_workload(tenants, OBS_MS, seed=SEED)
    sim = ServingSimulator(reqs, MAX_BATCH, STEP_TIME_MS, policy, max_time=OBS_MS)
    sim.run()
    return summarize(sim, tenants, OBS_MS)


def print_table(before, after, tenants):
    cap = MAX_BATCH / (STEP_TIME_MS / 1000.0)
    print("\nServer: {} decode slots, {:.0f} ms/token, capacity {:.0f} tok/s"
          .format(MAX_BATCH, STEP_TIME_MS, cap))
    print("Observation window: {:.0f} s, persistently saturated".format(OBS_MS / 1000))
    print("=" * 74)
    print("{:<26}{:>14}{:>14}{:>16}".format(
        "metric", "baseline", "fairdecode", "change"))
    print("-" * 74)
    print("{:<26}{:>14.3f}{:>14.3f}{:>16}".format(
        "fairness index (Jain)", before["fairness_index"],
        after["fairness_index"],
        "{:+.3f}".format(after["fairness_index"] - before["fairness_index"])))
    print("{:<26}{:>14.1f}{:>14.1f}{:>16}".format(
        "throughput tok/s", before["throughput_tok_per_s"],
        after["throughput_tok_per_s"],
        "{:+.1f}%".format((after["throughput_tok_per_s"] - before["throughput_tok_per_s"])
                          / before["throughput_tok_per_s"] * 100)))
    print("-" * 74)
    for t in tenants:
        b = before["tenants"][t.name]
        a = after["tenants"][t.name]
        print("tenant: {} ({})".format(t.name, t.label))
        print("    slot-time share   {:>10.3f}{:>14.3f}     target {:.3f}".format(
            b["slot_time_share"], a["slot_time_share"], b["target_share"]))
        print("    p95 queue wait ms {:>10.1f}{:>14.1f}     {:+.1f}%".format(
            b["p95_wait_ms"], a["p95_wait_ms"],
            (a["p95_wait_ms"] - b["p95_wait_ms"]) / b["p95_wait_ms"] * 100
            if b["p95_wait_ms"] else 0.0))
        print("    admitted / arrived{:>8d} /{:>4d}{:>10d} /{:>4d}".format(
            b["admitted"], b["arrived"], a["admitted"], a["arrived"]))
    print("=" * 74)


def make_chart(before, after, tenants, path):
    names = [t.name for t in tenants]
    target = before["tenants"][names[0]]["target_share"]
    color_b = "#b0b7c3"
    color_a = "#2f6fb0"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: interactive tail latency (headline).
    ax = axes[0]
    ib = before["tenants"]["interactive"]["p95_wait_ms"]
    ia = after["tenants"]["interactive"]["p95_wait_ms"]
    bars = ax.bar(["baseline\n(FIFO)", "fairdecode\n(DRR)"], [ib, ia],
                  color=[color_b, color_a])
    ax.set_ylabel("interactive p95 queue wait (ms)")
    ax.set_title("Interactive tail latency")
    for bar, v in zip(bars, [ib, ia]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(ib, ia) * 0.02,
                "{:.0f} ms".format(v), ha="center", fontsize=11)
    ax.text(0.5, 0.9, "{:.1f}x lower".format(ib / ia if ia else 0),
            transform=ax.transAxes, ha="center", fontsize=12, color=color_a)

    # Panel 2: slot-time share per tenant.
    ax = axes[1]
    x = np.arange(len(names))
    w = 0.38
    sb = [before["tenants"][n]["slot_time_share"] for n in names]
    sa = [after["tenants"][n]["slot_time_share"] for n in names]
    ax.bar(x - w / 2, sb, w, label="baseline (FIFO)", color=color_b)
    ax.bar(x + w / 2, sa, w, label="fairdecode (DRR)", color=color_a)
    ax.axhline(target, color="#c04040", linestyle="--", linewidth=1.2,
               label="equal share (1/{})".format(len(names)))
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("share of decode slot time")
    ax.set_title("Slot-time share per tenant")
    ax.legend(fontsize=8)

    # Panel 3: fairness index.
    ax = axes[2]
    fb = before["fairness_index"]
    fa = after["fairness_index"]
    bars = ax.bar(["baseline", "fairdecode"], [fb, fa], color=[color_b, color_a])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Jain fairness index (1.0 = perfectly fair)")
    ax.set_title("Fairness across tenants")
    for bar, v in zip(bars, [fb, fa]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, "{:.3f}".format(v),
                ha="center", fontsize=11)

    fig.suptitle(
        "fairdecode: weighted-fair decode scheduling for multi-tenant LLM serving",
        fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)
    print("wrote", path)


def main():
    tenants = default_tenants()
    before = run_once(FIFOPolicy(), tenants)
    weights = {t.name: t.weight for t in tenants}
    after = run_once(DRRPolicy(weights, DRR_QUANTUM), tenants)

    print_table(before, after, tenants)

    os.makedirs("docs", exist_ok=True)
    with open("docs/metrics.json", "w") as f:
        json.dump({"baseline": before, "fairdecode": after,
                   "config": {"max_batch": MAX_BATCH,
                              "step_time_ms": STEP_TIME_MS,
                              "obs_ms": OBS_MS,
                              "seed": SEED,
                              "drr_quantum": DRR_QUANTUM}}, f, indent=2)
    print("wrote docs/metrics.json")

    make_chart(before, after, tenants, "docs/before_after.png")


if __name__ == "__main__":
    main()
