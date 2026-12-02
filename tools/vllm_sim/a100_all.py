"""Every A100 cell of the paper through vLLM's simulator with ServeCast's timing provider, each served and summarized
as ServeCast's measurement client serves and summarizes a GPU (as a100_cell.py does for one cell, with amendment 1's
32-token KV blocks). prereg_a100_all.md holds the protocol and the rule, written before the first run.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/servecast/src \\
        -e TRITON_CACHE_DIR=/triton -v "$TRITON_CACHE:/triton" -v "$PWD:/servecast:ro" -v "$OUT:/out" \\
        -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 \\
        servecast-vllm-sim:pr61506-a772dcc-amd64 /servecast/tools/vllm_sim/a100_all.py /out/a100_all.jsonl

With --linear ARGS the simulator's own `linear` provider times the steps instead, with each LLM's arguments from the
file fit_linear.py writes (prereg_linear_a100.md); nothing else changes. --llm NAME, repeatable, runs only those LLMs,
so that two containers can share the cells.

One JSON line per cell, written when the cell ends; a cell already in the file is skipped, so a stopped run resumes.
One engine serves each campaign's six loads. A cell whose run exceeds WALL_CAP_S of wall time stops at its next
completion and is reported as not converged.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import closed_loop as sim  # tools/vllm_sim/closed_loop.py, next to this script
from transformers import AutoConfig
from vllm.v1.worker.simulated.offline import make_engine

from servecast import vllm as SV
from servecast.core import estimator as estimators
from servecast.core import pool as pools
from servecast.core import versions as V
from servecast.model import geometry
from servecast.paper import data as D
from servecast.profile import closed_loop as CL
from servecast.profile import measurement as M

GPU, SEED, CPU_BLOCK, CONTEXT = "a100_sxm_40gb", 0, 32, 4096
WALL_CAP_S = 1800.0
#: where vLLM reads each LLM's config.json: public copies of Meta's gated repositories, checked against ServeCast's
#: registry before a campaign starts
REPO = {"meta-llama/Llama-3.2-3B": "unsloth/Llama-3.2-3B", "meta-llama/Meta-Llama-3-8B": "NousResearch/Meta-Llama-3-8B"}


def serve_cell(engine: Any, campaign: dict[str, Any], cell: dict[str, Any], blocks: int) -> dict[str, Any]:
    """One load point, served until the measurement's estimator rule stops it (or the wall cap), and summarized by
    the measurement's own code."""
    pr, n, z = campaign["prediction"], int(cell["concurrency"]), float(cell["think_time_s"])
    doc = pools.shipped_trace(campaign["trace"])
    fits = [(p, g) for p, g in zip(doc["input_tokens"], doc["output_tokens"], strict=True) if p + g <= CONTEXT]
    lengths = CL.lengths([p for p, _ in fits], [g for _, g in fits], SEED)
    thinks = [CL.think_times(SEED, slot, z) for slot in range(n)]
    est = estimators.get(str(V.resolve(None)["estimator"]))
    series = estimators.series_targets(pr["targets"])
    n_ceiling = CL.UNBOUNDED_CEILING
    ladder = [int(c) for c in est.checkpoints(min(est.first_checkpoint(), n_ceiling), n_ceiling,
                                              float(pr["checkpoint_ratio"]))]
    records: list[dict[str, Any]] = []
    state: dict[str, Any] = {"done": 0, "next": 0, "last": None, "capped": False}
    wall0 = time.perf_counter()

    def on_submit(rec: sim.Record) -> None:
        records.append(CL.record(rec.rid, rec.client, rec.prompt_tokens, rec.requested_tokens, rec.think_s,
                                 rec.arrival, None, None, 0))

    def assess_at(c: int, elapsed: float) -> bool:
        res = est.assess(records, c, n, series, n_ceiling=n_ceiling, elapsed_s=elapsed, seconds_budget=None)
        state["last"] = res
        return bool(res["decision"]["stop"])

    def on_complete(rec: sim.Record) -> bool:
        first = rec.token_times[0] if rec.token_times else None
        records[rec.rid] = CL.record(rec.rid, rec.client, rec.prompt_tokens, rec.requested_tokens, rec.think_s,
                                     rec.arrival, first, rec.finish, rec.output_tokens)
        state["done"] += 1
        while state["next"] < len(ladder) and state["done"] >= ladder[state["next"]] + 1:
            c = ladder[state["next"]]
            state["next"] += 1
            if assess_at(c, rec.finish):
                return True
        if time.perf_counter() - wall0 > WALL_CAP_S:
            state["capped"] = True
            assess_at(state["done"] - 1, rec.finish)
            return True
        return state["next"] >= len(ladder)

    served = sim.run_closed_loop(engine, n, lambda: next(lengths), lambda c: next(thinks[c]),
                                 on_complete=on_complete, on_submit=on_submit)
    last = state["last"]
    out: dict[str, Any] = {"llm": campaign["llm"], "trace": campaign["trace"], "concurrency": n,
                           "wall_s": time.perf_counter() - wall0, "capped": state["capped"]}
    if last is None:
        return out | {"converged": False, "why": "stopped before the first checkpoint"}
    decision = last["decision"]
    end = max(r.finish for r in served if r.finish is not None)
    result = {"records": records, "assessment": last, "t0": 0.0, "wall_s": end,
              "converged": bool(decision["converged"]) and not state["capped"],
              "stopped_because": "wall cap" if state["capped"] else (decision["why"] or "n_ceiling")}
    point = M.point(result, n, z * 1e3, est, clock_mhz=None, kv_blocks=blocks, kv_blocks_computed=None)
    s = point["summary"]
    return out | {"throughput_rps": s["request_throughput_rps"], "mean_ttft_ms": s["mean_ttft_ms"],
                  "mean_tpot_ms": s["mean_tpot_ms"], "converged": point["converged"], "why": point["stop_reason"],
                  "requests_served": point["diagnostics"]["requests_served"], "simulated_s": end}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path, help="the JSON-lines file of results, appended to")
    ap.add_argument("--linear", type=Path, help="time with vLLM's linear provider, each LLM's arguments from this file")
    ap.add_argument("--llm", action="append", help="run only this LLM (repeatable)")
    a = ap.parse_args(argv)
    out: Path = a.out
    fitted = json.loads(a.linear.read_text(encoding="utf-8")) if a.linear else None
    done = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["llm"], r["trace"], r["concurrency"]))
    campaigns = sorted((c for c in D.campaigns() if c["gpu"] == GPU), key=lambda c: (c["llm"], c["trace"]))
    if a.llm:
        unknown = set(a.llm) - {c["llm"] for c in campaigns}
        if unknown:
            raise SystemExit(f"no A100 campaign for {sorted(unknown)}")
        campaigns = [c for c in campaigns if c["llm"] in a.llm]
    for campaign in campaigns:
        todo = [x for x in campaign["cells"] if (campaign["llm"], campaign["trace"], x["concurrency"]) not in done]
        if not todo:
            continue
        llm, pr = campaign["llm"], campaign["prediction"]
        repo = REPO.get(llm, llm)
        spec = SV.llm_of(SimpleNamespace(model=repo, hf_config=AutoConfig.from_pretrained(repo)))
        if dataclasses.replace(spec, name=llm) != geometry.KNOWN[llm]:
            raise SystemExit(f"{repo}'s config.json does not have the numbers of ServeCast's {llm}")
        blocks = -(-int(pr["kv_blocks"]) * int(pr["block_size"]) // CPU_BLOCK)
        if fitted is None:
            timing = {"timing": "servecast.vllm.TimingProvider",
                      "timing_args": {"calibration": SV.DEFAULT_CALIBRATION}}
        else:
            timing = {"timing": "linear", "timing_args": fitted[llm]["timing_args"]}
        # no step log: about 18 KB a step, a gigabyte a cell, and the pricing of every step was checked already
        no_log = {"simulate_forward": True, "clock": "virtual", **timing}
        args = sim.engine_args(Path("/dev/null"), simulation_config=no_log, model=repo,
                               num_gpu_blocks_override=blocks, block_size=CPU_BLOCK, max_model_len=CONTEXT,
                               kv_cache_memory_bytes=blocks * CPU_BLOCK * spec.kv_bytes_per_token,
                               max_num_seqs=int(pr["max_sequences"]),
                               max_num_batched_tokens=int(pr["max_batched_tokens"]))
        started = time.perf_counter()
        engine = make_engine(args)
        print(f"== {llm} {campaign['trace']}: engine started in {time.perf_counter() - started:.0f} s, "
              f"{blocks} blocks of {CPU_BLOCK}, timing {timing['timing']}", flush=True)
        try:
            for cell in todo:
                row = serve_cell(engine, campaign, cell, blocks) | {"timing": timing["timing"]}
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                m = cell.get("measured") or {}  # a cell the paper never measured has no record
                nan = float("nan")
                print(f"cell {llm} {campaign['trace']} N={row['concurrency']}: converged {row['converged']}, "
                      f"X {row.get('throughput_rps', nan):.3f} (meas {m.get('throughput_rps', nan):.3f}), "
                      f"TTFT {row.get('mean_ttft_ms', nan):.1f} ms (meas {m.get('mean_ttft_s', nan) * 1e3:.1f}), "
                      f"TPOT {row.get('mean_tpot_ms', nan):.2f} ms (meas {m.get('mean_tpot_s', nan) * 1e3:.2f}), "
                      f"wall {row['wall_s']:.0f} s", flush=True)
        finally:
            engine.engine_core.shutdown()
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
