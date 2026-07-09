"""Synthetic multi-tenant serving workload.

Each tenant issues requests as a Poisson arrival process. A request occupies
one decode slot for ``output_len`` decode iterations (continuous batching, one
token per active sequence per iteration). Prefill is folded into the first few
decode steps and is not modeled separately, since decode dominates slot time
for the generation-heavy workloads this project targets.
"""

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Request:
    req_id: int
    tenant: str
    arrival_time: float          # ms
    output_len: int              # decode iterations of slot occupancy
    admit_time: float = -1.0     # ms, set when admitted to a slot
    finish_time: float = -1.0    # ms, set when the last token is produced

    @property
    def wait_time(self):
        return self.admit_time - self.arrival_time

    @property
    def latency(self):
        return self.finish_time - self.arrival_time


@dataclass
class Tenant:
    name: str
    weight: float                # fair share weight
    arrival_rate: float          # requests per second
    out_mean: float              # mean output length (tokens)
    out_std: float               # output length std
    out_min: int = 4             # clamp floor
    label: str = ""              # human readable role


def generate_workload(tenants, horizon_ms, seed=0):
    """Generate a list of Requests sorted by arrival time.

    ``horizon_ms`` bounds the arrival window. Output lengths are drawn from a
    clamped normal distribution per tenant.
    """
    rng = np.random.default_rng(seed)
    reqs = []
    rid = 0
    for t in tenants:
        # Poisson arrivals: inter-arrival times are exponential.
        mean_gap_ms = 1000.0 / t.arrival_rate
        clock = 0.0
        while True:
            clock += rng.exponential(mean_gap_ms)
            if clock > horizon_ms:
                break
            out = int(round(rng.normal(t.out_mean, t.out_std)))
            out = max(t.out_min, out)
            reqs.append(Request(req_id=rid, tenant=t.name,
                                arrival_time=clock, output_len=out))
            rid += 1
    reqs.sort(key=lambda r: r.arrival_time)
    # Reassign ids in arrival order for readable traces.
    for i, r in enumerate(reqs):
        r.req_id = i
    return reqs


def default_tenants():
    """Three tenants sharing one server with equal fair-share weights.

    ``heavy`` floods the queue with long generations. ``interactive`` issues
    short, latency-sensitive requests. ``medium`` sits in between. All three
    carry weight 1.0, so a fair scheduler should grant each one third of the
    decode slot time regardless of how hard ``heavy`` pushes.
    """
    return [
        Tenant("heavy", weight=1.0, arrival_rate=2.2, out_mean=340, out_std=60,
               label="batch tenant, long generations"),
        Tenant("medium", weight=1.0, arrival_rate=3.0, out_mean=110, out_std=25,
               label="mixed tenant, medium generations"),
        Tenant("interactive", weight=1.0, arrival_rate=4.0, out_mean=24, out_std=6,
               label="interactive tenant, short latency-sensitive replies"),
    ]
