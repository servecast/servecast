# Pre-registration: every A100 cell through vLLM's simulator with ServeCast's timing provider

Written on 2026-12-02, before the first run of `a100_all.py`, after the single cell of `prereg_a100_cell.md` passed.

## The cells

All 108 A100-SXM4-40GB cells of the paper: 6 LLMs, 3 traces and 6 loads, in 18 campaigns. The 105 cells whose
measurement is certified enter the rule; the other 3 are run and reported only.

## The run

Each cell runs the way `a100_cell.py` runs its cell, with amendment 1 of `prereg_a100_cell.md`. The engine takes the KV capacity
of the campaign's prediction record in 32-token blocks (the fewest that hold it), that record's token budget and
sequence limit, a context of 4,096 tokens and prefix caching off. vLLM reads the two Meta LLMs' config.json from
public copies (`unsloth/Llama-3.2-3B`, `NousResearch/Meta-Llama-3-8B`); the run checks that every config.json has the
numbers of ServeCast's registry before a campaign starts. One engine serves a campaign's six loads. A cell that runs
longer than 30 minutes of wall time stops at its next completion and is not converged.

## ServeCast's own predictions

`servecast_a100.py` computes them with the default components (cost law c62ebe75) and each campaign's prediction
settings, and its output, `results/servecast_a100_c62ebe75.jsonl`, is committed with this file, before the run.

## The rule

A cell is scored when its measurement is certified and both the simulator and ServeCast converged on it. For each of
throughput, mean TTFT and mean TPOT, the simulator's mean absolute percentage error over the scored cells may exceed
ServeCast's on the same cells by at most 5 points. `compare_a100.py` applies the rule, and also reports how many
cells meet it one by one, and the errors of the paper's own predictions and of Vidur on the same cells, for
reference only.

The verdict waits until all 105 certified cells are scored. If a certified cell cannot be scored, the researcher
decides what happens to it before any verdict.

## Amendment 1, 2026-12-02, decided by the researcher after 8 of the 108 cells had run

The reference changes from ServeCast's own predictions to the paper's, which come from cost law 2026-10 calibrated
on each LLM and are recorded in each campaign (`predicted`). ServeCast's own predictions run cost law c62ebe75
through its population model, which the researcher judges a poor baseline for this law. The rule keeps its form. For
each metric, the simulator's mean absolute percentage error over the scored cells may exceed the paper's on the same
cells by at most 5 points. A cell is scored when its measurement is certified and the simulator converged. The
comparison with ServeCast's own predictions is still reported.
