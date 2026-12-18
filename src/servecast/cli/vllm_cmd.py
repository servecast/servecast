"""`servecast vllm reproduce`: the A100 experiment rerun in vLLM's simulator (servecast.vllm_experiment)."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import NoReturn

import typer

from servecast import vllm_experiment as E

#: the read timeout of the recording's download, in seconds
TIMEOUT_S = 60
#: the lines of vLLM's log shown when a simulation fails
TAIL = 20


def _fail(status: int, message: str) -> NoReturn:
    typer.echo(f"servecast vllm reproduce: {message}", err=True)
    raise typer.Exit(status)


def _say(message: str) -> None:
    """Progress, on stderr, so that the table alone goes to stdout."""
    typer.echo(message, err=True)


def _ours() -> set[str]:
    """The names this command writes in its output directory, and their partial downloads."""
    names = {E.RATES, E.LINEAR, E.RUNS, E.RECORDING.name, E.RECORDING.log}
    return names | {f"{n}.part" for n in names}


def _took(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def plan(out: Path) -> list[str]:
    """What the command does, with the vLLM commands it runs, for --dry-run."""
    r = E.RECORDING
    return [
        f"servecast vllm reproduce would, in {out}:",
        "1. download the step log recorded during the real sweep, check it and unpack it",
        f"   {r.url}",
        f"   {r.size:,} bytes, SHA-256 {r.sha256}",
        f"2. write {E.RATES}, the real sweep's six loads, and {E.LINEAR}, vLLM's linear provider fitted to the "
        "step log",
        "3. run vLLM's simulator three times",
        *(f"   {E.shell_line(arm)}" for arm in E.ARMS),
        "4. score each run against the real sweep, which ships with ServeCast",
    ]


def _check_dir(out: Path) -> None:
    """Refuse a directory that holds files this command does not write, or a rates.json that is not the experiment's."""
    if out.exists() and not out.is_dir():
        _fail(3, f"{out} is a file; give --output-dir a directory")
    if not out.is_dir():
        return
    foreign = sorted(p.name for p in out.iterdir() if p.name not in _ours())
    if foreign:
        _fail(3, f"{out} holds files this command does not write ({', '.join(foreign[:3])}); give --output-dir an "
                 "empty or new directory")
    rates = out / E.RATES
    if rates.is_file() and rates.read_bytes() != (E.DATA / E.RATES).read_bytes():
        _fail(3, f"{rates} is not the experiment's; remove it or give --output-dir another directory")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _download(recording: E.Recording, dest: Path) -> None:
    """The recording, into dest, checked by its size and SHA-256 before it takes its name."""
    part = dest.with_name(dest.name + ".part")
    h, size = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(recording.url, timeout=TIMEOUT_S) as response, part.open("wb") as f:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
                size += len(chunk)
    except OSError as error:
        part.unlink(missing_ok=True)
        _fail(1, f"could not download {recording.url}: {error}")
    if size != recording.size or h.hexdigest() != recording.sha256:
        part.unlink(missing_ok=True)
        _fail(1, f"{recording.url} gave {size:,} bytes with SHA-256 {h.hexdigest()}, not the release's "
                 f"{recording.size:,} bytes with SHA-256 {recording.sha256}")
    part.replace(dest)


def _recording(out: Path) -> Path:
    """The plain step log in the output directory, downloaded, checked and unpacked unless it is there already."""
    r = E.RECORDING
    gz, log = out / r.name, out / r.log
    if not gz.is_file() or _sha256(gz) != r.sha256:
        _say(f"recording: downloading {r.url}")
        _download(r, gz)
    _say(f"recording: {r.name}, {r.size:,} bytes, SHA-256 checked")
    if not log.is_file():
        part = log.with_name(log.name + ".part")
        with gzip.open(gz) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        part.replace(log)
    return log


def _linear(out: Path, log: Path) -> None:
    fit = E.fit_linear(log)
    (out / E.LINEAR).write_text(fit.config() + "\n", encoding="utf-8")
    _say(f"linear: fitted to {fit.steps:,} steps of the recording; in sample, median |error| "
         f"{fit.median_abs_error_pct:.1f} %")


def _simulate(out: Path, arm: E.Arm) -> None:
    """One arm through `vllm bench sweep simulate`, resumed where an earlier run stopped, vLLM's output in a log."""
    runs = out / E.RUNS
    done = runs / arm.name
    if E.complete(done):
        _say(f"{arm.label}: simulated already, in {done}")
        return
    runs.mkdir(exist_ok=True)
    linear = (out / E.LINEAR).read_text(encoding="utf-8").strip()
    argv = [*E.argv(arm, linear), *(["--resume"] if done.exists() else [])]
    log = runs / f"{arm.name}.log"
    _say(f"{arm.label}: simulating, vLLM's output in {log}")
    start = time.monotonic()
    with log.open("a", encoding="utf-8") as f:
        status = subprocess.run(argv, cwd=out, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
    if status != 0 or not E.complete(done):
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-TAIL:]
        _fail(1, f"vLLM's simulation of {arm.label} failed (exit status {status}); the end of {log}:\n"
                 + "\n".join(tail))
    _say(f"{arm.label}: done in {_took(time.monotonic() - start)}")


def reproduce(out: Path, markdown: bool, dry_run: bool) -> None:
    if dry_run:
        typer.echo("\n".join(plan(out)))
        return
    _check_dir(out)
    if shutil.which("vllm") is None:
        _fail(3, "vLLM's `vllm` command is not on PATH: this command needs vLLM from pull request 61506 in the same "
                 'environment, installed as the guide "vLLM timing provider" shows')
    out.mkdir(parents=True, exist_ok=True)
    if not (out / E.RATES).is_file():
        shutil.copyfile(E.DATA / E.RATES, out / E.RATES)
    _linear(out, _recording(out))
    for arm in E.ARMS:
        _simulate(out, arm)
    score = E.Score(out / E.RUNS, str(out / E.RUNS))
    typer.echo("\n".join(score.markdown() if markdown else score.text()))
