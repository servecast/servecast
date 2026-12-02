"""One A100 cell of the paper through vLLM's simulator with ServeCast's timing provider, served and summarized as
ServeCast's measurement client serves and summarizes a GPU. prereg_a100_cell.md, next to this script, holds the cell,
the numbers to compare with and the pass mark, all written before the first run.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -e PYTHONUNBUFFERED=1 -e PYTHONPATH=/servecast/src \\
        -e TRITON_CACHE_DIR=/triton -v "$TRITON_CACHE:/triton" -v "$PWD:/servecast:ro" -v "$OUT:/out" \\
        -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 \\
        servecast-vllm-sim:pr61506-a772dcc-amd64 /servecast/tools/vllm_sim/a100_cell.py /out/cell.json

Exit status: 0 within the pass mark, 1 outside it, 2 no verdict because the estimator did not certify the run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import closed_loop as sim  # tools/vllm_sim/closed_loop.py, next to this script
from vllm.v1.worker.simulated.offline import make_engine

from servecast.core import estimator as estimators
from servecast.core import pool as pools
from servecast.core import versions as V
from servecast.paper import data as D
from servecast.profile import closed_loop as CL
from servecast.profile import measurement as M

LLM, TRACE, GPU, CLIENTS, SEED = "meta-llama/Meta-Llama-3-8B", "azure-conversation", "a100_sxm_40gb", 121, 0
KV_BYTES_PER_TOKEN = 131_072  # Llama-3-8B in bf16: 2 x 32 layers x 8 KV heads x 128 x 2 bytes
#: in simulated execution vLLM's CPU platform takes only KV blocks of a multiple of 32 tokens (amendment 1)
CPU_BLOCK = 32
#: written before the first run (prereg_a100_cell.md): ServeCast's own prediction for the cell, and the largest
#: absolute error the simulator may have, ServeCast's own plus 5 points
SERVECAST = {"throughput": 6.7324, "TTFT": 385.78, "TPOT": 74.21}
LIMIT_PCT = {"throughput": 5.3, "TTFT": 16.4, "TPOT": 5.8}


def main(out: Path) -> int:
    campaign = next(c for c in D.campaigns() if (c["gpu"], c["llm"], c["trace"]) == (GPU, LLM, TRACE))
    cell = next(x for x in campaign["cells"] if x["concurrency"] == CLIENTS)
    pr, eng = campaign["prediction"], campaign["engine"]
    doc = pools.shipped_trace(TRACE)
    fits = [(p, g) for p, g in zip(doc["input_tokens"], doc["output_tokens"], strict=True)
            if p + g <= eng["max_model_len"]]
    lengths = CL.lengths([p for p, _ in fits], [g for _, g in fits], SEED)
    thinks = [CL.think_times(SEED, slot, cell["think_time_s"]) for slot in range(CLIENTS)]

    est = estimators.get(str(V.resolve(None)["estimator"]))
    series = estimators.series_targets(pr["targets"])
    n_ceiling = CL.UNBOUNDED_CEILING
    ladder = [int(c) for c in est.checkpoints(min(est.first_checkpoint(), n_ceiling), n_ceiling,
                                              float(pr["checkpoint_ratio"]))]
    records: list[dict[str, Any]] = []
    state: dict[str, Any] = {"done": 0, "next": 0, "last": None}
    wall0 = time.perf_counter()

    def on_submit(rec: sim.Record) -> None:
        records.append(CL.record(rec.rid, rec.client, rec.prompt_tokens, rec.requested_tokens, rec.think_s,
                                 rec.arrival, None, None, 0))

    def on_complete(rec: sim.Record) -> bool:
        first = rec.token_times[0] if rec.token_times else None
        records[rec.rid] = CL.record(rec.rid, rec.client, rec.prompt_tokens, rec.requested_tokens, rec.think_s,
                                     rec.arrival, first, rec.finish, rec.output_tokens)
        state["done"] += 1
        while state["next"] < len(ladder) and state["done"] >= ladder[state["next"]] + 1:
            res = est.assess(records, ladder[state["next"]], CLIENTS, series, n_ceiling=n_ceiling,
                             elapsed_s=rec.finish, seconds_budget=None)
            state["last"], state["next"] = res, state["next"] + 1
            d = res["decision"]
            wall = time.perf_counter() - wall0
            print(f"checkpoint {res['n_at']:6d}: simulated {rec.finish:8.1f} s, wall {wall:7.1f} s, worst "
                  f"{d['worst']} {d['worst_rel_hw']:.3f}, stop {bool(d['stop'])}", flush=True)
            if d["stop"]:
                return True
        return state["next"] >= len(ladder)

    tokens = int(eng["num_gpu_blocks"]) * int(eng["block_size"])  # the campaign's KV capacity
    blocks = -(-tokens // CPU_BLOCK)  # the fewest 32-token blocks that hold it
    args = sim.engine_args(Path("/tmp/a100_cell_steps.jsonl"), num_gpu_blocks_override=blocks, block_size=CPU_BLOCK,
                           kv_cache_memory_bytes=blocks * CPU_BLOCK * KV_BYTES_PER_TOKEN)
    started = time.perf_counter()
    engine = make_engine(args)
    print(f"engine started in {time.perf_counter() - started:.1f} s", flush=True)
    try:
        served = sim.run_closed_loop(engine, CLIENTS, lambda: next(lengths), lambda c: next(thinks[c]),
                                     on_complete=on_complete, on_submit=on_submit)
    finally:
        engine.engine_core.shutdown()
    last = state["last"]
    if last is None:
        print("the run stopped before its first checkpoint")
        return 2
    decision = last["decision"]
    end = max(r.finish for r in served if r.finish is not None)
    result = {"records": records, "assessment": last, "t0": 0.0, "wall_s": end,
              "converged": bool(decision["converged"]), "stopped_because": decision["why"] or "n_ceiling"}
    point = M.point(result, CLIENTS, cell["think_time_s"] * 1e3, est, clock_mhz=None, kv_blocks=blocks,
                    kv_blocks_computed=None)
    s, m = point["summary"], cell["measured"]
    simulated = {"throughput": s["request_throughput_rps"], "TTFT": s["mean_ttft_ms"], "TPOT": s["mean_tpot_ms"]}
    measured = {"throughput": m["throughput_rps"], "TTFT": m["mean_ttft_s"] * 1e3, "TPOT": m["mean_tpot_s"] * 1e3}
    rows, inside = [], True
    print(f"{'metric':10s} {'measured':>10s} {'ServeCast':>10s} {'its err':>8s} {'simulator':>10s} {'its err':>8s}"
          f" {'limit':>6s}")
    for k in ("throughput", "TTFT", "TPOT"):
        err_s = 100 * (SERVECAST[k] - measured[k]) / measured[k]
        err_v = 100 * (simulated[k] - measured[k]) / measured[k]
        ok = abs(err_v) <= LIMIT_PCT[k]
        inside &= ok
        rows.append({"metric": k, "measured": measured[k], "servecast": SERVECAST[k], "simulated": simulated[k],
                     "servecast_err_pct": err_s, "simulated_err_pct": err_v, "limit_pct": LIMIT_PCT[k], "within": ok})
        print(f"{k:10s} {measured[k]:10.3f} {SERVECAST[k]:10.3f} {err_s:+7.1f}% {simulated[k]:10.3f} {err_v:+7.1f}%"
              f" {LIMIT_PCT[k]:5.1f}%" + ("" if ok else "  OUTSIDE"))
    print(f"converged {point['converged']} ({point['stop_reason']}), {point['diagnostics']['requests_served']} "
          f"requests served, simulated {end:.1f} s, wall {time.perf_counter() - wall0:.0f} s")
    out.write_text(json.dumps({"point": point, "comparison": rows}, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    if not point["converged"]:
        print("NO VERDICT: the estimator did not certify the run")
        return 2
    print("WITHIN the pass mark" if inside else "OUTSIDE the pass mark")
    return 0 if inside else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
