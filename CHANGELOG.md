# Changelog

Each release of ServeCast has a section here, the newest first. The PyPI page and the GitHub release show the newest
section. A component's name, such as `c62ebe75`, never changes meaning from one release to the next, so a manifest
that sets `versions:` selects the same components in a later release. `servecast list components` explains each
component.

## 0.3.0 (2026-12-18)

- `servecast vllm reproduce` reruns ServeCast's A100 experiment in vLLM's simulator and scores it the way vLLM pull
  request 61506 scores a timing model. The package ships the real sweep, Qwen3-8B on an A100-SXM4-40GB at six loads.
  The command downloads the step log recorded during that sweep, fits vLLM's `linear` provider to it, runs
  `vllm bench sweep simulate` with ServeCast, with `linear` and with `replay`, and prints each against the real runs.

## 0.2.0 (2026-12-16)

- `servecast.vllm.TimingProvider` prices each step of vLLM's simulated execution (vLLM pull request 61506), for
  example in `vllm bench sweep simulate ... --simulation-config '{"timing": "servecast.vllm.TimingProvider"}'`.
- A new cost law, `a99bb98f`, titled `staircase`, prices each matrix multiplication in the tiles and waves the GPU
  runs it in. Its A100-SXM4-40GB calibration ships with the data it was fitted on, and `servecast calibrate` refits
  it. It is the plug-in's default; `servecast predict` keeps `c62ebe75`.

## 0.1.0 (2026-11-30)

The first release, published with the paper, [arXiv:2611.37708](https://arxiv.org/abs/2611.37708).

- `servecast predict` predicts how vLLM 0.25.1 serves a dense LLM on one GPU under a closed workload: the mean and the
  95th percentile of TTFT and TPOT, and the throughput, each with its 95 % interval.
- `servecast profile calibration` measures a GPU of yours and `servecast calibrate` fits a cost law to it.
  `servecast profile serving` measures a manifest with vLLM, and `servecast compare` scores a prediction against
  that measurement.
- 19 calibrations ship with the package, each with the profiling data it was fitted on. One is for the
  A100-SXM4-40GB with the per-GPU cost law `c62ebe75`. The other 18 are the paper's, with the cost law `d9cbf1d3`,
  for six LLMs on each of the A100-SXM4-40GB, the H100 SXM and the RTX 3090 Ti.
- `servecast replicate` reruns the paper's experiments and rebuilds its tables from the shipped data.
- ServeCast runs on Python 3.11 to 3.14. Profiling needs Linux, an NVIDIA GPU and the `profile` extra, which installs
  vLLM 0.25.1.
