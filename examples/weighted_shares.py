"""Show that DRR splits decode slot time in proportion to tenant weights.

Two tenants with identical, permanently backlogged workloads but weights 3 and
1 should receive roughly a 3:1 split of decode slot time. FIFO ignores weight
entirely and splits by offered load. Run:

    python examples/weighted_shares.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fairdecode import (
    Tenant, generate_workload, ServingSimulator, FIFOPolicy, DRRPolicy, summarize,
)

OBS_MS = 40_000.0


def run(policy, tenants):
    reqs = generate_workload(tenants, OBS_MS, seed=3)
    sim = ServingSimulator(reqs, max_batch=6, step_time=10.0, policy=policy,
                           max_time=OBS_MS)
    sim.run()
    return summarize(sim, tenants, OBS_MS)


def main():
    tenants = [
        Tenant("gold", weight=3.0, arrival_rate=6.0, out_mean=120, out_std=20,
               label="premium tier, weight 3"),
        Tenant("bronze", weight=1.0, arrival_rate=6.0, out_mean=120, out_std=20,
               label="basic tier, weight 1"),
    ]
    weights = {t.name: t.weight for t in tenants}

    fifo = run(FIFOPolicy(), tenants)
    drr = run(DRRPolicy(weights, quantum=64.0), tenants)

    print("Two backlogged tenants, identical workloads, weights gold:bronze = 3:1")
    print("Ideal weighted split of slot time: gold 0.750, bronze 0.250\n")
    print("{:<10}{:>14}{:>14}".format("tenant", "FIFO share", "DRR share"))
    for name in ("gold", "bronze"):
        print("{:<10}{:>14.3f}{:>14.3f}".format(
            name, fifo["tenants"][name]["slot_time_share"],
            drr["tenants"][name]["slot_time_share"]))
    ratio = (drr["tenants"]["gold"]["slot_time_share"]
             / drr["tenants"]["bronze"]["slot_time_share"])
    print("\nDRR gold:bronze ratio = {:.2f} (target 3.00)".format(ratio))


if __name__ == "__main__":
    main()
