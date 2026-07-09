"""Admission policies for freed decode slots.

FIFOPolicy is the baseline continuous-batching behavior: whichever request has
waited longest (earliest arrival) takes the next free slot. Under a flood of
long generations from one tenant, that tenant monopolizes the slots and starves
everyone else.

DRRPolicy applies Deficit Round Robin, a weighted-fair queuing discipline from
packet networking, to decode-slot admission. Each tenant accrues a deficit
proportional to its weight; a request is admitted only once its tenant has
accrued enough deficit to cover the request's slot-time cost (its output
length). Over time this splits decode slot time across tenants in proportion to
their weights, independent of how aggressively any one tenant submits.
"""


class FIFOPolicy:
    name = "fifo"

    def fill(self, sim):
        while sim.free_slots() > 0:
            t = sim.earliest_arrival_tenant()
            if t is None:
                break
            sim.admit(sim.queues[t].popleft())


class DRRPolicy:
    name = "drr"

    def __init__(self, weights, quantum):
        # quantum is the base deficit credited per round visit, scaled by weight.
        self.weights = dict(weights)
        self.quantum = float(quantum)
        self.order = list(weights.keys())
        self.deficit = {t: 0.0 for t in self.order}
        self.ptr = 0
        self._credited = False   # has the current pointer tenant been credited?

    def _select(self, sim):
        n = len(self.order)
        # Standard Deficit Round Robin. The pointer sweeps tenants in a fixed
        # order. On the first landing of a visit a tenant is credited
        # weight*quantum; it then drains as many head requests as its deficit
        # covers (staying under the pointer) before the pointer advances,
        # carrying any leftover deficit. Because every tenant is credited once
        # per sweep, long-run admitted slot time is proportional to weight.
        guard = 0
        while guard < 1_000_000:
            guard += 1
            t = self.order[self.ptr]
            q = sim.queues[t]
            if q:
                if not self._credited:
                    self.deficit[t] += self.weights[t] * self.quantum
                    self._credited = True
                if self.deficit[t] >= q[0].output_len:
                    self.deficit[t] -= q[0].output_len
                    return q.popleft()          # stay on t, keep _credited
            # Head too expensive or queue empty: advance, carry deficit.
            self.ptr = (self.ptr + 1) % n
            self._credited = False
        return None

    def fill(self, sim):
        while sim.free_slots() > 0:
            if not any(sim.queues[t] for t in self.order):
                break
            req = self._select(sim)
            if req is None:
                break
            sim.admit(req)
