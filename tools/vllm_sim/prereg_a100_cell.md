# Pre-registration: one A100 cell through vLLM's simulator with ServeCast's timing provider

Written on 2026-12-02, before the first run of `a100_cell.py`.

## The cell

The paper's A100-SXM4-40GB campaign for Llama-3-8B on the Azure conversation trace, at 121 clients with a mean think
time of 1 s. The rule that chose it was fixed before any simulation. It is the highest load whose measurement is
certified and lies below the jump in TTFT, which starts at 162 clients, when the KV cache saturates.

| metric | measured | ServeCast, cost law c62ebe75 | ServeCast's error |
|---|---|---|---|
| throughput | 6.756 req/s | 6.732 req/s | −0.3 % |
| mean TTFT | 346.3 ms (± 16.1) | 385.8 ms | +11.4 % |
| mean TPOT | 74.77 ms (± 0.92) | 74.21 ms | −0.8 % |

ServeCast's numbers come from `servecast.model.predict.predict_point` with the default components, the campaign's
engine (9,965 KV blocks of 16 tokens, a budget of 2,048 tokens, 512 sequences), the shipped workload law, seed 0 and
the paper's stop targets.

## The run

vLLM runs at the head of pull request 61506, in simulated execution on the virtual clock, with
`servecast.vllm.TimingProvider` and the calibration `a100_sxm_40gb/c62ebe75`. The engine is the campaign's, with
9,965 KV blocks of 16 tokens, a context of 4,096 tokens, a budget of 2,048 tokens, 512 sequences and prefix caching
off. The clients are those of ServeCast's measurement client (`servecast.profile.closed_loop`), with request lengths
drawn from the shipped Azure conversation pool in its seeded order, think times exponential with a mean of 1 s from
each client's own stream, seed 0, and every client starting at once. The run stops by the measurement's estimator
rule with the paper's targets, and its numbers come from the measurement's own summary (`measurement.point`).

## The pass mark

For each of throughput, mean TTFT and mean TPOT, the simulator's absolute error against the measurement may exceed
ServeCast's own by at most 5 points.

| metric | the simulator's absolute error must be at most |
|---|---|
| throughput | 5.3 % |
| mean TTFT | 16.4 % |
| mean TPOT | 5.8 % |

A run whose estimator does not certify its precision gets no verdict.
