# vLLM's linear provider on the paper's A100 cells

Written on 2026-12-02, before the first run.

## Question

How close does the simulator's own `linear` timing provider come to the measurements on the 108 A100 cells when it
is fitted to each target LLM's profile? It is the baseline a vLLM user has without ServeCast.

## What changes from prereg_a100_all.md

Only the timing provider. Each LLM is timed by `linear` with the four arguments `fit_linear.py` fits to that LLM's
A100 probe, written to `results/linear_args_a100.json` and committed before the run. The engine arguments, the
32-token KV blocks at the same token capacity, the request streams, the estimator with its checkpoints, and the
30-minute wall cap are those of the plug-in run.

## The fit

The probe is the one the paper fitted its cost law to on each LLM (`data/profiling/a100_sxm_40gb/d9cbf1d3`, 976
cells per LLM and 844 for DeepSeek-LLM-7B), measured at 1200 MHz, which is also the clock of the GPU calibration the
plug-in uses. A probe cell gives the provider's three counts directly (prefill tokens, decoding requests, and their
KV length after the step) along with its mean measured step time. The fit is least squares on the relative errors,
with the paper's weight for each probe class and non-negative coefficients.

The comparison is not symmetric. The linear provider is fitted on the target LLM's own measurements, while the
plug-in uses only the GPU calibration and never sees them.

## Running

Two containers run at the same time, each on three LLMs. Under the virtual clock the results do not depend on how
fast the host runs, except through the wall cap. A cell the cap stops is reported as not converged, as in the plug-in
run.

## Output

`results/linear_a100_all.jsonl`, one line per cell, and a third row in `table4_a100.py`.
