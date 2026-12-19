# Rank-local block-FP8 prefill projections

On one RTX 4090, retiling narrow output matrices improved throughput
**56.5% across seven equally weighted prefill sizes** using the first 16
layers of Qwen3-8B-FP8. The benchmark runs the complete `blockfp8.linear`
operation for one half of a QKV projection. It excludes inter-GPU
communication, attention, serving overhead and other layers.

- Control `7ea6e03dd1fac34c47ddfe29b14b8df733f53bcf`
- Candidate `d7154f4bb056ac1d1a38c46c8cb86bf8d5eb0d37`

| Mixed M, N=3072 and K=4096 | Control | Candidate | Change |
| --- | ---: | ---: | ---: |
| Synchronized p50, µs | 77.462 | 57.583 | −25.7% |
| Synchronized p95, µs | 139.241 | 101.363 | −27.2% |
| Synchronized p99, µs | 150.222 | 145.963 | −2.8% |
| Synchronized p99.9, µs | 249.767 | 210.074 | −15.9% |
| CUDA event p50, µs | 69.856 | 48.128 | −31.1% |
| CUDA event p95, µs | 130.688 | 92.160 | −29.5% |
| CUDA event p99, µs | 137.280 | 120.832 | −12.0% |
| CUDA event p99.9, µs | 161.536 | 161.504 | ~0% |
| Sustained layer calls/s | 14,279 ± 263 | 22,350 ± 674 | +56.5% |
| Peak torch allocation, bytes | 319,340,544 | 319,340,544 | 0% |

| M | Calls/s before | Calls/s after | Wall p99 before → after, µs |
| ---: | ---: | ---: | ---: |
| 96 | 17,038 | 41,347 | 90.8 → 101.1 |
| 128 | 16,517 | 40,122 | 97.9 → 102.8 |
| 192 | 16,411 | 27,736 | 94.3 → 105.6 |
| 256 | 16,637 | 27,456 | 99.7 → 94.2 |
| 384 | 15,884 | 19,216 | 131.6 → 116.7 |
| 512 | 15,385 | 18,204 | 94.6 → 129.0 |
| 768 | 8,217 | 11,878 | 160.7 → 203.6 |

The throughput gain came with worse synchronized p99 at five sizes.
The largest regressions were at M=512 and 768. For latency-sensitive
deployments these cells need separate service-level measurements.
The full-width N=6144 control kept its existing plan and moved from
13,966 ± 71 to 13,947 ± 34 calls/s. Timing ran on a shared desktop with
background CPU activity, exclusive benchmark access to the GPU and
unlocked clocks.

## Why the grid mattered

An unlisted width fell through to 128×128 tiles. At M=128 and N=3072 the
kernel launched 24 thread blocks for 128 SMs. Even perfect placement could
cover only 18.75% of SMs in that grid. In a separate CUPTI profile, GEMM
used 60.45 µs of 63.29 µs of device work (95.5%). Quantization used 2.84 µs.

The new fallback selects 64×64 tiles when a row uses at most one quarter
of the SMs, the original grid fits in two waves, and K spans at least eight
scale groups. This creates 96 independent blocks at M=128, covering at most
75% of SMs in a wave. The profiled GEMM time fell to 21.18 µs. No split-K
workspace or change in FP32 accumulation order was necessary. Smaller tiles
trade more rereads and scheduling work for parallelism. Existing tuned plans
and fused quantization keep their original dispatch.

## Workload and checks

Each seed alternated shard 0 or 1 from Q, K and V separately. Checkpoint
FP8 weights and matching block scales were concatenated in QKV order.
BF16 scales were widened exactly to the FP32 kernel contract. Activations
were freshly seeded BF16 tensors. The 16 rotating shard weights occupy
192 MiB, above the device L2 capacity. Each measured call includes activation
quantization, block-scaled matrix multiplication and BF16 output.

Each size warmed up for 48 calls, timed 256 synchronized calls, measured
512 additional calls with a single final synchronization for throughput,
then cooled down for 32 calls. Profiles separately sampled 32 invocations.
Six paired seeds (17–22) alternated AB/BA. The mixed result uses nearest
ranks over 10,752 synchronized observations and the mean ± sample standard
deviation of six equal-call throughput rates. All six pairs improved at
every shard size. A two-sided sign test on the six mixed rates gives
p=0.03125 assuming independent pairs. Profile and latency samples are
[available here](results/shards/).

All 84 matched combinations of seed, shape and shard width returned
identical SHA-256 digests of BF16 outputs across the 16 layers. The
GPU regression suite directly compares output bits with the old unsplit
configuration, including irregular tails and nearby widths. All 325 tests
passed with plugin metadata and the checksummed WikiText-2 test split
installed. The archived end-to-end vLLM measurements are from earlier
revisions.

## Reproduce

Use a full clone, sm_89, CUTLASS `2c85f497547eb441f0fe80bfb0fb2e6f9add1719`,
CPython 3.12.15, torch 2.13.0+cu130, NVCC 13.2.86, GCC 15.2, Release,
`-lineinfo --expt-relaxed-constexpr`. The host used Linux
7.0.0-48-generic x86_64 (glibc 2.43), i9-13900K, 123.2 GiB, RTX 4090
24 GB and driver 595.112.07. Set MODEL to the local Hugging Face snapshot
directory for Qwen/Qwen3-8B-FP8 at the revision below.

```bash
MODEL="$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B-FP8/snapshots/220b46e3b2180893580a4454f21f22d3ebb187d3"
flock /var/tmp/rtx4090.lock taskset -c 14,15 bash bench/compare_shards.sh "$MODEL" build/replay
python bench/compare_latency.py results/shards
```

The comparison builds the extension in each temporary checkout. For tests,
use the normal project build in the main checkout and run `python -m pytest -q`.
