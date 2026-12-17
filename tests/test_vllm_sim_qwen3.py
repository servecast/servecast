"""tools/vllm_sim/qwen3_8b_a100: the linear fit and the scorer, on small synthetic data."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "tools" / "vllm_sim" / "qwen3_8b_a100"
TRUTH = {"fixed_us": 900.0, "prefill_us_per_token": 50.0, "decode_us_per_req": 80.0, "decode_us_per_kv_token": 0.07}


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"qwen3_8b_a100_{name}", FOLDER / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(prefill: int, decodes: list[tuple[int, int]], device_us: float) -> dict[str, Any]:
    """A step log record: a prefill chunk of `prefill` tokens and decodes of (computed, scheduled) tokens."""
    requests = [{"num_scheduled_tokens": prefill, "num_computed_tokens": 0, "is_prefill": True}] if prefill else []
    requests += [{"num_scheduled_tokens": s, "num_computed_tokens": c, "is_prefill": False} for c, s in decodes]
    return {"step": {"requests": requests, "num_prefill_tokens": prefill, "num_decode_reqs": len(decodes)},
            "cost": {"device_s": device_us * 1e-6}}


def test_the_features_are_counted_as_vllms_linear_provider_counts_them() -> None:
    fl = load("fit_linear")
    # K is each decoding request's computed plus scheduled tokens; the prefill chunk is P and adds nothing to K
    assert fl.features(record(256, [(10, 1), (20, 1)], 1.0)["step"]) == (1.0, 256.0, 2.0, 32.0)


def test_the_fit_recovers_the_coefficients_a_log_was_priced_with(tmp_path: Path,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    fl = load("fit_linear")
    recs = []
    for i in range(1, 80):
        prefill, decodes = (i % 5) * 256, [(100 + 37 * j + i, 1) for j in range(i % 9)]
        if prefill or decodes:
            x = fl.features(record(prefill, decodes, 1.0)["step"])
            recs.append(record(prefill, decodes, sum(TRUTH[n] * v for n, v in zip(fl.NAMES, x, strict=True))))
    recs.append({"step": {"requests": [], "num_prefill_tokens": 0, "num_decode_reqs": 0}, "cost": {"device_s": 0.0}})
    path = tmp_path / "steps.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)

    assert fl.main([str(path)]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["timing"] == "linear"
    assert config["timing_args"]["host_us"] == 0.0
    for name, value in TRUTH.items():
        assert config["timing_args"][name] == pytest.approx(value, rel=1e-9)


def write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_each_run_is_scored_against_the_mean_of_the_real_runs(tmp_path: Path) -> None:
    sc = load("score")
    keys = [k for k, _ in sc.METRICS]
    base = {"mean_ttft_ms": 100.0, "median_ttft_ms": 90.0, "p99_ttft_ms": 300.0, "mean_tpot_ms": 20.0,
            "request_throughput": 2.0}
    for load_name, rate in (("0.3", 1.5), ("1.0", 5.0)):
        for i, scale in enumerate((0.9, 1.0, 1.1)):
            write(tmp_path / "sweep" / f"BENCH--load-{load_name}" / f"run={i}.json",
                  {k: base[k] * scale for k in keys} | {"request_rate": rate, "completed": 400, "failed": 0})
        at = Path(f"BENCH--load-{load_name}") / f"request_rate={rate}" / "summary.json"
        write(tmp_path / "sim-servecast" / at,
              {k: base[k] * 1.1 for k in keys} | {"completed": 400, "failed": 0, "frontend_latency_ms": 9.775})
        write(tmp_path / "sim-replay-no-frontend" / at, base | {"median_ttft_ms": 80.0, "completed": 400, "failed": 0})

    score = sc.Score(tmp_path)
    assert score.cells("ServeCast (no recording)", "mean_ttft_ms") == ["+10.0", "+10.0", "10.0"]
    assert score.cells("linear (fitted to the recording)", "mean_ttft_ms") == ["-", "-", "-"]
    lines = score.text()
    assert ("frontend latency by the pull request's rule, real minus replay median TTFT at load 0.3: "
            "90.000 - 80.000 = 10.000 ms") in lines
    assert "linear (fitted to the recording): not run yet, no summaries in sim-linear" in lines
    md = score.markdown()
    assert "| Mean TTFT, ServeCast (no recording) | +10.0 | +10.0 | 10.0 |" in md
    assert not any(line.startswith("| Median TTFT") for line in md)


def test_a_missing_directory_is_refused(tmp_path: Path) -> None:
    assert load("score").main([str(tmp_path / "rerun")]) == 2


def test_runs_without_a_sweep_of_their_own_are_scored_against_the_committed_one(tmp_path: Path) -> None:
    sc = load("score")
    score = sc.Score(tmp_path)
    assert score.real_dir == sc.RESULTS / "sweep"
    assert len(score.loads) == 6
    assert score.rule() is not None and score.rule().endswith("= 9.775 ms")
