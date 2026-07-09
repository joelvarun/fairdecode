# fairdecode

Weighted-fair decode scheduling for multi-tenant LLM serving. A discrete-event simulator that shows how Deficit Round Robin, a classic packet-scheduling discipline, stops one tenant's long generations from starving everyone else sharing the same inference server.

## Problem

A single LLM inference server is usually shared across many tenants: different customers, teams, or request classes. Continuous batching keeps a fixed number of decode slots busy, and the standard admission rule is first come, first served: when a slot frees, the request that has waited longest takes it.

That rule is blind to how much work each request represents. A tenant that submits long generations (hundreds of decode steps each) holds its slots far longer than a tenant sending short, interactive replies. Under load, the long-generation tenant ends up occupying most of the slot time, and the interactive tenant's short requests pile up behind a wall of in-flight long ones. The result is head-of-line blocking at the granularity of decode slots: the tenant that behaves worst gets the most service, and latency-sensitive traffic suffers the worst tail.

Packet-switched networks solved this decades ago with weighted fair queuing. The same idea applies cleanly to decode-slot admission, but production servers rarely implement it, and the effect is easy to underestimate without a concrete measurement.

## What it does

fairdecode is a small, dependency-light simulator that models a continuous-batching LLM server with a fixed number of decode slots. It runs the identical multi-tenant request trace under two admission policies and measures the difference:

- **baseline (FIFO):** the earliest-arriving waiting request takes the next free slot. This is standard continuous-batching behavior.
- **fairdecode (DRR):** Deficit Round Robin. Each tenant accrues a deficit proportional to its weight; a request is admitted only once its tenant has enough deficit to cover the request's slot-time cost, which is its output length. Over time this splits decode slot time across tenants in proportion to their weights, independent of how aggressively any single tenant submits.

The simulator reports slot-time share per tenant, a Jain fairness index over the weighted shares, per-tenant p95 queueing latency, and total throughput, then renders a before and after comparison chart.

## Why it is interesting

The novelty is the transfer: Deficit Round Robin is a well-understood router scheduling algorithm, and applying it to LLM decode-slot admission with the request's output length as the packet size gives a clean, work-conserving fairness guarantee at essentially zero throughput cost. The cost model is exactly right for continuous batching, where a request's burden on the server is the number of decode iterations it occupies a slot, not its arrival count. The simulator makes the effect measurable: it isolates the scheduling decision as the only variable and shows that fairness and interactive tail latency both improve while aggregate throughput is unchanged.

It also makes the tradeoff explicit and honest. The tenant that was monopolizing the server does get slower under fairdecode, which is the entire point: its excess service was coming out of everyone else's latency.

## Architecture

FigJam board: https://www.figma.com/board/Lmhxf43eTuL5EKlNf6r65w

The diagram shows the flow from the per-tenant Poisson workload generator, through the shared request trace and per-tenant queues, into the admission policy (FIFO baseline or DRR), then the continuous-batching serving simulator, and finally the metrics and chart outputs.

```mermaid
graph TD
  A["Per-tenant Poisson workload"] --> B["Shared request trace"]
  B --> C["Per-tenant FIFO queues"]
  C --> D{"Admission policy"}
  D -->|baseline| E["FIFO: earliest arrival wins the slot"]
  D -->|fairdecode| F["DRR: weighted deficit, cost = output length"]
  E --> G["Continuous-batching serving simulator"]
  F --> G
  G --> H["Slot-time share, Jain index, p95 queue wait"]
  H --> I["docs/before_after.png"]
```

## Results

![Before vs After](docs/before_after.png)

The workload is three tenants with equal fair-share weight sharing one server of eight decode slots (800 tokens per second of capacity), driven into persistent saturation over a 60 second observation window:

- `heavy`: a batch tenant issuing long generations (mean 340 tokens), the aggressor.
- `medium`: a mixed tenant (mean 110 tokens).
- `interactive`: short, latency-sensitive replies (mean 24 tokens).

The metric on the left panel is the interactive tenant's p95 queueing latency: how long its requests wait before reaching a decode slot. Under the FIFO baseline the interactive tenant is buried behind the heavy tenant's long generations and its p95 wait is 12825 ms. Under fairdecode it is 800 ms, a 16x reduction, because DRR admits the interactive tenant's cheap requests promptly instead of letting the heavy tenant's expensive ones monopolize the slots.

The middle panel shows why: the heavy tenant's share of decode slot time falls from 0.651 to 0.536, pushed back toward the equal 0.333 line, while the medium and interactive tenants recover the slots they were denied. The right panel summarizes this as the Jain fairness index over weighted slot-time shares, which rises from 0.671 to 0.796.

Throughput is unchanged at 793 tokens per second in both cases: fairness here is free. The one cost is that the heavy tenant's own p95 wait rises from 13280 ms to 18792 ms, which is the aggressor being correctly held to its fair share. All numbers are produced by running `run_demo.py`; nothing is hand-entered. The full breakdown is written to `docs/metrics.json`.

## How to run it

```
pip install -r requirements.txt

# Reproduce the metrics and regenerate docs/before_after.png and docs/metrics.json
python run_demo.py

# Show that DRR splits slot time in proportion to tenant weights (3:1 test)
python examples/weighted_shares.py

# Run the test suite
python -m pytest -q
```

## Example output

From `python run_demo.py`:

```
Server: 8 decode slots, 10 ms/token, capacity 800 tok/s
Observation window: 60 s, persistently saturated
==========================================================================
metric                          baseline    fairdecode          change
--------------------------------------------------------------------------
fairness index (Jain)              0.671         0.796          +0.125
throughput tok/s                   793.0         793.0           +0.0%
--------------------------------------------------------------------------
tenant: heavy (batch tenant, long generations)
    slot-time share        0.651         0.536     target 0.333
    p95 queue wait ms    13280.1       18791.9     +41.5%
    admitted / arrived      96 / 134        79 / 134
tenant: medium (mixed tenant, medium generations)
    slot-time share        0.253         0.342     target 0.333
    p95 queue wait ms    13568.5        2298.3     -83.1%
    admitted / arrived     112 / 165       155 / 165
tenant: interactive (interactive tenant, short latency-sensitive replies)
    slot-time share        0.096         0.122     target 0.333
    p95 queue wait ms    12824.7         800.1     -93.8%
    admitted / arrived     192 / 247       246 / 247
==========================================================================
```

From `python examples/weighted_shares.py`, two identical backlogged tenants weighted 3 to 1:

```
tenant        FIFO share     DRR share
gold               0.470         0.748
bronze             0.530         0.252

DRR gold:bronze ratio = 2.97 (target 3.00)
```

FIFO ignores weight and splits by offered load; DRR recovers the intended 3 to 1 split of decode slot time.
