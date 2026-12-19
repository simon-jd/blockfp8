#!/usr/bin/env bash
# Real checkpoint, two pinned builds, identical activations and shard order.
set -euo pipefail
model=$(realpath "${1:?Qwen3-8B-FP8 snapshot directory required}")
out=$(realpath -m "${2:-build/replay}")
mkdir -p "$out"
repo=$PWD
export OMP_NUM_THREADS=2 VLLM_PLUGINS='' HF_HUB_OFFLINE=1
git submodule update --init --depth 1
tmp=$(mktemp -d)
cleanup() {
    for arm in before after; do
        if [[ -L "$tmp/$arm/third_party/cutlass/include" ]]; then
            unlink "$tmp/$arm/third_party/cutlass/include"
        fi
        if [[ -d "$tmp/$arm" ]]; then git worktree remove "$tmp/$arm"; fi
    done
    rmdir "$tmp"
}
trap cleanup EXIT
git worktree add -q --detach "$tmp/before" 7ea6e03dd1fac34c47ddfe29b14b8df733f53bcf
git worktree add -q --detach "$tmp/after" d7154f4bb056ac1d1a38c46c8cb86bf8d5eb0d37
for arm in before after; do
    (
        cd "$tmp/$arm"
        mkdir -p third_party/cutlass
        ln -s "$repo/third_party/cutlass/include" third_party/cutlass/include
        cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python)"
        cmake --build build --target blockfp8_C -j2
    )
done
for seed in {17..22}; do
    order=(before after)
    if ((seed % 2 == 0)); then order=(after before); fi
    for arm in "${order[@]}"; do
        ( cd "$tmp/$arm" && python bench/shard_replay.py "$model" "$out/$arm$seed.json" --seed "$seed" )
    done
done
for arm in before after; do
    ( cd "$tmp/$arm" && python bench/shard_replay.py "$model" "$out/${arm}prof.json" --profile )
done
python bench/compare_latency.py "$out"
