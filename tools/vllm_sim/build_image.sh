#!/usr/bin/env bash
# Build vLLM's CPU image at the head of pull request 61506 (simulated execution, `--simulate-forward`).
#
#     tools/vllm_sim/build_image.sh <vllm clone>             # linux/amd64: the image that runs the simulator
#     ARCH=arm64 tools/vllm_sim/build_image.sh <vllm clone>  # linux/arm64: builds, but cannot simulate
#
# The simulator runs only on vLLM's Model Runner V2, which needs Triton, and on CPU vLLM installs Triton's CPU backend
# for x86-64 only (requirements/cpu.txt), so an arm64 image refuses `simulate_forward`. On an arm64 host the amd64
# image is built and run under x86 emulation, with vLLM's cross-compilation flag VLLM_CPU_X86=true, because the build
# cannot read x86 features from /proc/cpuinfo there.
# The clone must be at PR_COMMIT with a clean tree. The image is built with vLLM's own docker/Dockerfile.cpu, one stage
# at a time, so that no two compiles share the Docker VM's memory (8 GB on the reference Mac); each stage reuses the
# cache of the stages before it. MAX_JOBS caps vLLM's own compile, oneDNN included; the Arm Compute Library inside it
# uses every core. With 4 jobs, one of oneDNN's reorder files ran out of the 8 GB, hence 2.
# Nothing is pushed: the image stays in the local Docker store under IMAGE.
set -euo pipefail

PR_COMMIT="a772dcc2fc59a838d5ec3f3f56b9588aa0929d98"
ARCH="${ARCH:-amd64}"
MAX_JOBS="${MAX_JOBS:-2}"
case "$ARCH" in
    amd64) isa=(--build-arg VLLM_CPU_X86=true) ;;
    arm64) isa=() ;;
    *) echo "ARCH must be amd64 or arm64, not $ARCH" >&2; exit 2 ;;
esac
IMAGE="servecast-vllm-sim:pr61506-a772dcc-$ARCH"

clone="${1:?usage: build_image.sh <vllm clone>}"
head="$(git -C "$clone" rev-parse HEAD)"
if [[ "$head" != "$PR_COMMIT" ]]; then
    echo "the clone is at $head, not at the pull request's head $PR_COMMIT" >&2
    exit 2
fi
if [[ -n "$(git -C "$clone" status --porcelain)" ]]; then
    echo "the clone has local changes" >&2
    exit 2
fi

for target in binutils-build rust-build base-arch vllm-openai; do
    tag=()
    [[ "$target" == vllm-openai ]] && tag=(-t "$IMAGE")
    echo "== $(date -u +%FT%TZ) stage $target"
    docker build --builder desktop-linux --platform "linux/$ARCH" --progress plain \
        -f "$clone/docker/Dockerfile.cpu" --target "$target" --build-arg max_jobs="$MAX_JOBS" \
        ${isa[@]+"${isa[@]}"} ${tag[@]+"${tag[@]}"} "$clone"
done
echo "== $(date -u +%FT%TZ) built $IMAGE"
docker image inspect "$IMAGE" --format '{{.Id}} {{.Architecture}} {{.Size}}'
