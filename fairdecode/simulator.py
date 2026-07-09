"""Discrete-event continuous-batching serving simulator.

The server holds ``max_batch`` decode slots. Time advances in fixed decode
iterations of ``step_time`` ms; every active sequence emits one token per
iteration (lockstep continuous batching). When a sequence finishes, its slot
frees and the admission policy fills it from the waiting queue. The choice of
which waiting request enters a freed slot is the only thing that differs
between the baseline and fairdecode, which is exactly where fairness is won or
lost.
"""

from collections import defaultdict, deque


class ServingSimulator:
    def __init__(self, requests, max_batch, step_time, policy, max_time=None):
        self.all_requests = list(requests)     # full trace, for metrics
        self.pending = list(requests)          # future arrivals, sorted
        self.pending_idx = 0
        self.max_batch = max_batch
        self.step_time = step_time
        self.policy = policy
        # Observation window. The server is persistently saturated, so we
        # measure a fixed window rather than draining the full backlog: over an
        # infinite drain every request eventually completes and slot-time share
        # collapses to the offered-load ratio for any work-conserving policy,
        # which would hide the scheduling difference entirely.
        self.max_time = float("inf") if max_time is None else max_time

        self.time = 0.0
        self.active = []                        # list of [request, remaining]
        self.queues = defaultdict(deque)        # tenant -> FIFO of Requests
        self.completed = []
        self.slot_steps = defaultdict(int)      # tenant -> decode steps served
        self.queue_len_samples = []

    # -- admission helpers used by policies -------------------------------
    def free_slots(self):
        return self.max_batch - len(self.active)

    def admit(self, req):
        req.admit_time = self.time
        self.active.append([req, req.output_len])

    def earliest_arrival_tenant(self):
        """Tenant whose queue head has the earliest arrival (for FIFO)."""
        best_t, best_a = None, None
        for t, q in self.queues.items():
            if q and (best_a is None or q[0].arrival_time < best_a):
                best_t, best_a = t, q[0].arrival_time
        return best_t

    # -- main loop --------------------------------------------------------
    def _ingest_arrivals(self):
        while (self.pending_idx < len(self.pending)
               and self.pending[self.pending_idx].arrival_time <= self.time):
            r = self.pending[self.pending_idx]
            self.queues[r.tenant].append(r)
            self.pending_idx += 1

    def _has_work(self):
        if self.active:
            return True
        if any(self.queues.values()):
            return True
        return self.pending_idx < len(self.pending)

    def run(self):
        while self._has_work() and self.time < self.max_time:
            self._ingest_arrivals()
            self.policy.fill(self)

            if not self.active:
                # Idle server: jump to the next arrival instead of spinning.
                if self.pending_idx < len(self.pending):
                    self.time = min(self.pending[self.pending_idx].arrival_time,
                                    self.max_time)
                    continue
                break

            # Advance one decode iteration.
            queued = sum(len(q) for q in self.queues.values())
            self.queue_len_samples.append(queued)
            self.time += self.step_time
            still = []
            for seq in self.active:
                req, remaining = seq
                remaining -= 1
                self.slot_steps[req.tenant] += 1
                if remaining <= 0:
                    req.finish_time = self.time
                    self.completed.append(req)
                else:
                    seq[1] = remaining
                    still.append(seq)
            self.active = still
        return self.completed
