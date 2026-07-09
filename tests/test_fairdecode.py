"""Sanity tests for the simulator, DRR fairness, and metrics.

Run with: python -m pytest -q
"""

from fairdecode import (
    Tenant, generate_workload, ServingSimulator, FIFOPolicy, DRRPolicy, summarize,
)
from fairdecode.metrics import jain_index


def _two_backlogged(weights):
    return [
        Tenant("a", weight=weights[0], arrival_rate=6.0, out_mean=100, out_std=0,
               label="a"),
        Tenant("b", weight=weights[1], arrival_rate=6.0, out_mean=100, out_std=0,
               label="b"),
    ]


def test_jain_index_bounds():
    assert abs(jain_index([1, 1, 1]) - 1.0) < 1e-9
    assert abs(jain_index([1, 0, 0]) - 1.0 / 3) < 1e-9


def test_throughput_conserved():
    # A work-conserving policy keeps the slots busy: both policies should reach
    # essentially the same total slot-time throughput under saturation.
    tenants = _two_backlogged((1.0, 1.0))
    w = {t.name: t.weight for t in tenants}

    reqs = generate_workload(tenants, 20_000.0, seed=1)
    sim_a = ServingSimulator(reqs, 6, 10.0, FIFOPolicy(), 20_000.0)
    sim_a.run()
    a = summarize(sim_a, tenants, 20_000.0)

    reqs2 = generate_workload(tenants, 20_000.0, seed=1)
    sim_b = ServingSimulator(reqs2, 6, 10.0, DRRPolicy(w, 64.0), 20_000.0)
    sim_b.run()
    b = summarize(sim_b, tenants, 20_000.0)

    assert a["throughput_tok_per_s"] > 0
    assert abs(a["throughput_tok_per_s"] - b["throughput_tok_per_s"]) < 20.0


def test_drr_beats_fifo_on_fairness():
    # Equal weights, but tenant a offers far more work than tenant b. DRR should
    # be at least as fair as FIFO on slot-time share.
    tenants = [
        Tenant("a", weight=1.0, arrival_rate=6.0, out_mean=300, out_std=0, label="a"),
        Tenant("b", weight=1.0, arrival_rate=6.0, out_mean=40, out_std=0, label="b"),
    ]
    w = {t.name: t.weight for t in tenants}

    reqs = generate_workload(tenants, 30_000.0, seed=2)
    sim_f = ServingSimulator(reqs, 6, 10.0, FIFOPolicy(), 30_000.0)
    sim_f.run()
    f = summarize(sim_f, tenants, 30_000.0)

    reqs2 = generate_workload(tenants, 30_000.0, seed=2)
    sim_d = ServingSimulator(reqs2, 6, 10.0, DRRPolicy(w, 64.0), 30_000.0)
    sim_d.run()
    d = summarize(sim_d, tenants, 30_000.0)

    assert d["fairness_index"] >= f["fairness_index"]


def test_drr_honors_weights():
    # 3:1 weighting on identical backlogged workloads yields ~3:1 slot time.
    tenants = _two_backlogged((3.0, 1.0))
    w = {t.name: t.weight for t in tenants}
    reqs = generate_workload(tenants, 40_000.0, seed=5)
    sim = ServingSimulator(reqs, 6, 10.0, DRRPolicy(w, 64.0), 40_000.0)
    sim.run()
    s = summarize(sim, tenants, 40_000.0)
    ratio = s["tenants"]["a"]["slot_time_share"] / s["tenants"]["b"]["slot_time_share"]
    assert 2.4 < ratio < 3.6
