"""Fairness and latency metrics over a fixed observation window.

The server is persistently saturated, so metrics are computed over the
observation window ``[0, obs_end]`` rather than a full drain. Slot-time share
measures decode iterations actually executed in the window. Queueing latency is
the time a request waits before it is admitted to a slot; requests that arrived
within the window but were never admitted are counted with a censored wait of
``obs_end - arrival_time``, a lower bound on how long they were starved. This
keeps a starved tenant's tail honest without letting an undrained backlog blow
the numbers up to non-steady-state values.
"""

from collections import defaultdict
import numpy as np


def jain_index(values):
    """Jain fairness index over nonnegative values. 1.0 is perfectly equal."""
    v = np.asarray(values, dtype=float)
    if v.sum() == 0:
        return 1.0
    return float(v.sum() ** 2 / (len(v) * np.sum(v ** 2)))


def percentile(values, p):
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def _waits(sim, tenant, obs_end):
    """Queueing latency per request of a tenant, with censoring."""
    out = []
    for r in sim.all_requests:
        if r.tenant != tenant or r.arrival_time > obs_end:
            continue
        if r.admit_time >= 0:
            out.append(r.admit_time - r.arrival_time)
        else:
            out.append(obs_end - r.arrival_time)   # censored lower bound
    return out


def summarize(sim, tenants, obs_end):
    weights = {t.name: t.weight for t in tenants}
    total_steps = sum(sim.slot_steps.values()) or 1
    total_weight = sum(weights.values())

    norm_shares = []
    per_tenant = {}
    for t in tenants:
        steps = sim.slot_steps.get(t.name, 0)
        share = steps / total_steps
        norm_shares.append(share / t.weight)

        waits = _waits(sim, t.name, obs_end)
        admitted = sum(1 for r in sim.all_requests
                       if r.tenant == t.name and r.admit_time >= 0)
        arrived = sum(1 for r in sim.all_requests
                      if r.tenant == t.name and r.arrival_time <= obs_end)
        completed = sum(1 for r in sim.completed if r.tenant == t.name)
        per_tenant[t.name] = {
            "label": t.label,
            "weight": t.weight,
            "arrived": arrived,
            "admitted": admitted,
            "completed": completed,
            "starved": arrived - admitted,
            "slot_time_share": round(share, 4),
            "target_share": round(t.weight / total_weight, 4),
            "p50_wait_ms": round(percentile(waits, 50), 1),
            "p95_wait_ms": round(percentile(waits, 95), 1),
            "p99_wait_ms": round(percentile(waits, 99), 1),
        }

    return {
        "policy": sim.policy.name,
        "fairness_index": round(jain_index(norm_shares), 4),
        "throughput_tok_per_s": round(total_steps / (obs_end / 1000.0), 1),
        "obs_end_ms": obs_end,
        "mean_queue_len": round(float(np.mean(sim.queue_len_samples)), 1)
        if sim.queue_len_samples else 0.0,
        "tenants": per_tenant,
    }
