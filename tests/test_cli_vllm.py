"""`servecast vllm reproduce`: the A100 experiment rerun in vLLM's simulator. vLLM is replaced by tests/fake_vllm.py
and the recording by a small step log served from a file, so everything but vLLM itself runs as a user runs it."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shlex
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from servecast import vllm_experiment as E
from servecast.cli.app import app

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "tools" / "vllm_sim" / "qwen3_8b_a100"
TRUTH = {"fixed_us": 900.0, "prefill_us_per_token": 50.0, "decode_us_per_req": 80.0, "decode_us_per_kv_token": 0.07}


def record(prefill: int, decodes: list[tuple[int, int]], device_us: float) -> dict[str, Any]:
    """A step log record: a prefill chunk of `prefill` tokens and decodes of (computed, scheduled) tokens."""
    requests = [{"num_scheduled_tokens": prefill, "num_computed_tokens": 0, "is_prefill": True}] if prefill else []
    requests += [{"num_scheduled_tokens": s, "num_computed_tokens": c, "is_prefill": False} for c, s in decodes]
    return {"step": {"requests": requests, "num_prefill_tokens": prefill, "num_decode_reqs": len(decodes)},
            "cost": {"device_s": device_us * 1e-6}}


def step_log(path: Path) -> Path:
    """A gzipped step log priced with TRUTH, and a step that schedules nothing."""
    recs = []
    for i in range(1, 80):
        prefill, decodes = (i % 5) * 256, [(100 + 37 * j + i, 1) for j in range(i % 9)]
        if prefill or decodes:
            x = E.features(record(prefill, decodes, 1.0)["step"])
            recs.append(record(prefill, decodes, sum(TRUTH[n] * v for n, v in zip(E.NAMES, x, strict=True))))
    recs.append({"step": {"requests": [], "num_prefill_tokens": 0, "num_decode_reqs": 0}, "cost": {"device_s": 0.0}})
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    return path


def test_the_features_are_counted_as_vllms_linear_provider_counts_them() -> None:
    # K is each decoding request's computed plus scheduled tokens; the prefill chunk is P and adds nothing to K
    assert E.features(record(256, [(10, 1), (20, 1)], 1.0)["step"]) == (1.0, 256.0, 2.0, 32.0)


def test_the_fit_recovers_the_coefficients_a_log_was_priced_with(tmp_path: Path) -> None:
    fit = E.fit_linear(step_log(tmp_path / "steps.jsonl.gz"))
    assert fit.steps == 78 and fit.median_abs_error_pct == pytest.approx(0.0, abs=1e-9)
    config = json.loads(fit.config())
    assert config["timing"] == "linear" and config["timing_args"]["host_us"] == 0.0
    for name, value in TRUTH.items():
        assert config["timing_args"][name] == pytest.approx(value, rel=1e-9)


def test_the_shipped_sweep_is_the_experiments_record() -> None:
    """The package's copy of the real sweep and its loads is the one tools/vllm_sim/qwen3_8b_a100 keeps."""
    runs = E.real(E.DATA / "sweep")
    assert sorted(runs) == sorted(E.loads()) and len(E.loads()) == 6
    rates = {p["_benchmark_name"]: p["request_rate"] for p in json.loads((E.DATA / E.RATES).read_text())}
    for name, each in runs.items():
        assert len(each) == 3 and {r["request_rate"] for r in each} == {rates[name]}
    for path in sorted(E.DATA.rglob("*.json")):
        twin = RECORD / "results" / "locked1200" / path.relative_to(E.DATA)
        assert twin.read_bytes() == path.read_bytes(), path
    assert (RECORD / "recording.sha256").read_text().split() == [E.RECORDING.sha256, E.RECORDING.name]
    assert json.loads((RECORD / "linear.json").read_text())["timing"] == "linear"


def test_each_command_line_is_the_command_it_runs() -> None:
    for arm in E.ARMS:
        line = E.shell_line(arm)
        if arm.config is None:
            assert line.endswith('--simulation-config "$(cat linear.json)"')
            line = line.replace('"$(cat linear.json)"', "'{}'")
        assert shlex.split(line) == E.argv(arm, "{}")


def vllm_on_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """tests/fake_vllm.py as `vllm`, first on PATH; returns the file its calls go to."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "vllm"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{ROOT / "tests" / "fake_vllm.py"}" "$@"\n')
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_VLLM_CALLS", str(calls))
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    return calls


def served_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bytes | None = None) -> E.Recording:
    """A small step log in place of the release's, at a file:// address."""
    source = step_log(tmp_path / "served.jsonl.gz")
    body = source.read_bytes()
    if data is not None:
        source.write_bytes(data)
    recording = E.Recording(name=E.RECORDING.name, url=source.as_uri(), size=len(body),
                            sha256=hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(E, "RECORDING", recording)
    return recording


def reproduce(*args: str) -> Any:
    return CliRunner().invoke(app, ["vllm", "reproduce", *args])


def calls(path: Path) -> list[list[str]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_a_run_downloads_checks_fits_simulates_and_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    called = vllm_on_path(tmp_path, monkeypatch)
    served_recording(tmp_path, monkeypatch)
    out = tmp_path / "out"
    result = reproduce("--output-dir", str(out))
    assert result.exit_code == 0, result.output
    assert [c[c.index("-e") + 1] for c in calls(called)] == ["sim-servecast", "sim-linear", "sim-replay"]
    assert (out / E.RATES).read_bytes() == (E.DATA / E.RATES).read_bytes()
    linear = json.loads((out / E.LINEAR).read_text())
    assert linear["timing_args"]["fixed_us"] == pytest.approx(TRUTH["fixed_us"], rel=1e-9)
    assert calls(called)[1][-1] == (out / E.LINEAR).read_text().strip()   # linear runs with the fit
    assert "SHA-256 checked" in result.output and "fitted to 78 steps" in result.output
    rows = [line.split() for line in result.output.splitlines() if line.startswith("  ServeCast (no recording)")]
    assert rows == [["ServeCast", "(no", "recording)", *["+2.0"] * 6, "2.0"]] * 5
    assert "not run" not in result.output


def test_a_second_run_simulates_nothing_again_and_prints_markdown(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    called = vllm_on_path(tmp_path, monkeypatch)
    served_recording(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert reproduce("--output-dir", str(out)).exit_code == 0
    result = reproduce("--output-dir", str(out), "--markdown")
    assert result.exit_code == 0, result.output
    assert len(calls(called)) == 3
    assert "| Mean TPOT, linear (fitted to the recording) | -3.0 | -3.0 | -3.0 | -3.0 | -3.0 | -3.0 | 3.0 |" in (
        result.output.splitlines())


def test_an_arm_that_stopped_halfway_resumes_with_vllms_resume(tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    called = vllm_on_path(tmp_path, monkeypatch)
    served_recording(tmp_path, monkeypatch)
    out = tmp_path / "out"
    monkeypatch.setenv("FAKE_VLLM_FAIL", "sim-linear")
    failed = reproduce("--output-dir", str(out))
    assert failed.exit_code == 1 and "the simulated engine failed" in failed.output
    assert "vLLM's simulation of linear (fitted to the recording) failed" in failed.output
    monkeypatch.delenv("FAKE_VLLM_FAIL")
    (out / "runs" / "sim-linear" / "BENCH--load-0.3").mkdir(parents=True)  # what vLLM leaves when it stops
    result = reproduce("--output-dir", str(out))
    assert result.exit_code == 0, result.output
    names = [(c[c.index("-e") + 1], "--resume" in c) for c in calls(called)]
    assert names == [("sim-servecast", False), ("sim-linear", False), ("sim-linear", True), ("sim-replay", False)]


def test_a_directory_with_other_files_is_refused_and_left_as_it_was(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    vllm_on_path(tmp_path, monkeypatch)
    served_recording(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    result = reproduce("--output-dir", str(out))
    assert result.exit_code == 3 and "notes.txt" in result.output
    assert [p.name for p in out.iterdir()] == ["notes.txt"]


def test_without_vllm_it_says_what_to_install_and_writes_nothing(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    out = tmp_path / "out"
    result = reproduce("--output-dir", str(out))
    assert result.exit_code == 3 and "pull request 61506" in result.output
    assert not out.exists()


def test_a_recording_that_is_not_the_releases_is_refused_and_removed(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    vllm_on_path(tmp_path, monkeypatch)
    served_recording(tmp_path, monkeypatch, data=b"not the step log")
    out = tmp_path / "out"
    result = reproduce("--output-dir", str(out))
    assert result.exit_code == 1 and "not the release's" in result.output
    assert sorted(p.name for p in out.iterdir()) == [E.RATES]


def test_the_dry_run_prints_the_three_commands_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = reproduce("--output-dir", str(out), "--dry-run")
    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert [line.strip() for line in lines if line.startswith("   vllm ")] == [E.shell_line(a) for a in E.ARMS]
    assert E.RECORDING.url in result.output and E.RECORDING.sha256 in result.output
    assert not out.exists()


def write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_each_run_is_scored_against_the_mean_of_the_real_runs(tmp_path: Path) -> None:
    keys = [k for k, _ in E.METRICS]
    base = {"mean_ttft_ms": 100.0, "median_ttft_ms": 90.0, "p99_ttft_ms": 300.0, "mean_tpot_ms": 20.0,
            "request_throughput": 2.0}
    for load, rate in (("0.3", 1.5), ("1.0", 5.0)):
        for i, scale in enumerate((0.9, 1.0, 1.1)):
            write(tmp_path / "sweep" / f"BENCH--load-{load}" / f"run={i}.json",
                  {k: base[k] * scale for k in keys} | {"request_rate": rate, "completed": 400, "failed": 0})
        at = Path(f"BENCH--load-{load}") / f"request_rate={rate}" / "summary.json"
        write(tmp_path / "runs" / "sim-servecast" / at,
              [{k: base[k] * 1.1 for k in keys} | {"completed": 400, "failed": 0, "frontend_latency_ms": 9.775}])
        write(tmp_path / "nofe" / at, base | {"median_ttft_ms": 80.0, "completed": 400, "failed": 0})

    score = E.Score(tmp_path / "runs", "runs", real_dir=tmp_path / "sweep", no_frontend=tmp_path / "nofe")
    assert score.cells("ServeCast (no recording)", "mean_ttft_ms") == ["+10.0", "+10.0", "10.0"]
    assert score.cells("linear (fitted to the recording)", "mean_ttft_ms") == ["-", "-", "-"]
    lines = score.text()
    assert ("frontend latency by the pull request's rule, real minus replay median TTFT at load 0.3: "
            "90.000 - 80.000 = 10.000 ms") in lines
    assert "linear (fitted to the recording): not run, no summaries in sim-linear" in lines
    md = score.markdown()
    assert "| Mean TTFT, ServeCast (no recording) | +10.0 | +10.0 | 10.0 |" in md
    assert not any(line.startswith("| Median TTFT") for line in md)


def test_the_shipped_replay_gives_the_frontend_latency_the_runs_use() -> None:
    rule = E.Score(Path("runs"), "runs").rule()
    assert rule is not None and rule.endswith(f"= {E.FRONTEND_LATENCY_MS:.3f} ms")
