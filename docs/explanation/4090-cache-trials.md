---
status: stable
---

# What 98 MiB buys on one RTX 4090

> **Status: stable** — measured on 2026-12-18. These results apply to
> the two builds, checkpoints and workloads below.

The same 49B pack finished a 28,672-token request with f8_e4m3.
With q8_0 the server ran out of memory at that length. Neither cache
passed the retrieval threshold. On a separate 4B model, native
TurboQuant allocated more tokens than FP8. Both missed the latency
target with two requests. **Neither trial demonstrated better answers.**

One local RTX 4090 (Ada, 128 SMs, driver 620.85.02) reported 24,564 MiB,
83 MiB in use and 24,049 MiB free before loading. The desktop stayed
running. Device peaks below include other allocations and come from
200 ms samples, which can miss brief spikes. Each arm ran alone. Follow
[ADR-0027](../adr/0027-instrument-frame-matching.md) and keep these
instruments separate from each other and from the September runs.

## Same 49B weights, two llama.cpp caches

[Protocol](https://github.com/Alberto-Codes/vramfit/issues/625#issuecomment-7862479233)
and [replay commands and client](https://github.com/Alberto-Codes/vramfit/issues/625#issuecomment-7862689353).

- [Nemotron Super 49B v1.5](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1_5/tree/420ba7d28211abf116b8b103ab700d92619daf98),
  [published GGUF](https://huggingface.co/Alberto-Codes/Llama-3_3-Nemotron-Super-49B-v1_5-fit24gib-GGUF/tree/6a3ff19f9e871493749c7514c0fbd334281aba34),
  21,860,214,272 bytes. SHA-256
  `48271199ee97d5559caa6bb963162265a9fc35cb5c7ec2b181513f7c4c810122`.
- [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf)
  build 13368, CUDA 12.8.1, server-cuda manifest
  `sha256:e1daa9daf96c9cba2bff900fe258a405a838de072004a8ea9329ea7867d4792a`.
  One slot, batch and microbatch 512. Automatic fit, lazy loading,
  context shifts and prompt reuse off. Fresh process per cell.
- The loader saw 23,654 MiB free after CUDA initialization and offloaded
  81/81 layers. GPU weights occupied 20,409.49 MiB. The 430.55 MiB
  embedding stayed mapped on the host. At 16,384 tokens the compute
  buffer used 264.01 MiB. The K and V buffers each used 833 MiB at
  q8_0 and 784 MiB at f8_e4m3. These match the
  [payload calculation](vram-budget.md). Rotation widths were 128 and
  64 with a separate 6.25 MiB buffer at q8_0, zero at f8_e4m3.
- Flash Attention was enabled. The CUDA library contained both
  symmetric vector specializations. The logs retained both requested
  types and gave no missing-kernel warning. The
  [CUDA dispatch](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/ggml/src/ggml-cuda/fattn.cu#L749-L769)
  can use FP16 scratch. We did not profile individual kernel launches
  or supply external FP8 scales.

Each cell used a 256-token warmup, six paired two-key retrievals
and a repeat of the first. The prompt occupied the total minus 24.
All 24 greedy tokens returned with zero prompt reuse. The server
flagged the exact boundary as `truncated`. The last sampled token
need not itself enter KV. These are completed prompt plus output
lengths. Warmup and repeat are excluded from medians and scores.

| Total | K and V | Peak MiB | First token ms | Decode tok/s | Median per-request p95 gap ms | Correct |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | q8_0 | 21,335 | 539 | 39.60 | 25.56 | 3/6 |
| 1,024 | f8_e4m3 | 21,317 | 533 | 40.16 | 25.33 | 3/6 |
| 10,240 | q8_0 | 22,267 | 6,011 | 35.78 | 28.63 | 4/6 |
| 10,240 | f8_e4m3 | 22,197 | 5,910 | 34.91 | 29.19 | 4/6 |
| 16,384 | q8_0 | 22,897 | 10,115 | 33.30 | 30.32 | 3/6 |
| 16,384 | f8_e4m3 | 22,791 | 9,953 | 31.95 | 31.95 | 3/6 |

The initial cold q8_0 launch took about 48 s. We repeated the comparison
with detailed logging. Those servers became ready in 4–5 s with warm
files. The FP8 medians met the 120% first-token and 80% decode-rate
limits versus q8_0. Repeats matched. All 18 first lines matched across
arms, but only 3, 3 and 5 of six full token sequences matched in order
of increasing length. All paired score differences were zero, so the
paired bootstrap interval collapsed to [0, 0]. With six cases this
cannot establish equivalence. Both missed five correct per length.
At 16K all three errors reversed the two requested values.

| Total | SHA-256 of serialized cases |
|---:|---|
| 1,024 | `adb827ba15259131bc21b0163225a954277ad0aaed09e91a0c5b8112f70bdace` |
| 10,240 | `dd1c01870758f11a5bb25bb21af579bded53971d7f3991a2d27b2d350823178c` |
| 16,384 | `ef0ab7d2ae4c2d18032f2c14b9f7bd539e8e7a7510b899cf43eeaf0a30fad8b8` |

Single-case capacity probes started at 24,576 and advanced by 2,048.
q8_0 completed 26,624 (23,949 MiB peak) and failed at 28,672.
f8_e4m3 completed 28,672 (23,979 MiB peak) and failed at 30,720.
Both failures were CUDA out-of-memory during startup after KV allocation.
The FP8 probe at 26,624 returned a wrong value. Keep q8_0 as the
historical control. Check local headroom and retrieval before choosing
FP8 to extend context.

## Would buying weight precision change the result?

The [tutorial](../tutorials/first-run.md) reserves 2 GiB for overhead.
Adding 98 MiB for block scales changes layer 3 from four bits to three
and raises predicted damage from 0.2776 to 0.3905. That is a prediction
from one sensitivity map.

For [#626](https://github.com/Alberto-Codes/vramfit/issues/626) we
instead held the largest observed 16K residual fixed across both arms.
Subtract the desktop, GPU weights and KV payload from the q8_0 peak
in MiB. The result is 22,897 − 83 − 20,409.49 − 1,666 = 738.51.
Round up to 739 and add 527 for the difference between nominal 24 GiB
and starting free memory. Include 1,568 or 1,666 MiB of cache. With
the [same map](https://huggingface.co/datasets/Alberto-Codes/Llama-3_3-Nemotron-Super-49B-v1_5-sensitivity-maps/tree/fbc6ab8ca133ae14eaec77fafa4774ee5ab7a6e8)
run the following from an empty output directory containing the map.

```bash
for mib in 2834 2932 2404 2502; do
  vramfit plan sensitivity-64k-kquant-imx-no2-sized.json \
    --vram 24GiB --kv-headroom "${mib}MiB" --out "m${mib}.json"
  jq -c .assignments "m${mib}.json" | sha256sum
done
```

Pricing all predicted weights against VRAM, both first runs chose
identical assignments for all 82 groups, 22,565,341,370 predicted
bytes and 0.1651 predicted damage. Crediting 430 whole MiB for the
observed host mapping as a sensitivity check also gave identical
assignments within that pair, 23,135,539,714 bytes and 0.1359.
A different embedding can change this credit. These estimates use
one sampled peak and cannot guarantee residency for a new pack.

The measured allowance removed the difference between recipes.
We stopped before repacking or comparing crossed pairs. There is no
evidence here to implement a joint optimizer or a per-layer cache map.

## Native vLLM on Qwen3-4B

[Protocol](https://github.com/Alberto-Codes/vramfit/issues/627#issuecomment-7862479397)
and [client, dependency versions and commands](https://github.com/Alberto-Codes/vramfit/issues/627#issuecomment-7862686167).

We loaded [official BF16 weights](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
entirely on CUDA with [vLLM 0.35.0](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914),
torch 2.14.0+cu130 and Transformers 5.25.1. No plugin. One eager
engine per arm, seed 627, up to four sequences, 2,048-token chunked
prefill, prefix reuse off. Each got exactly 5 GiB for KV. All 36
layer views were inspected. Initialization times include different
compiler cache states. BF16 ran first with empty caches.

| Cache | Attention | Bytes/token | 32K GiB | Pages × tokens | Pool tokens | Init s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | FlashAttention 2 | 147,456 | 4.500 | 2,275 × 16 | 36,400 | 35.76 | 13,657 |
| fp8_e4m3 | Triton | 73,728 | 2.250 | 4,551 × 16 | 72,816 | 6.24 | 13,669 |
| turboquant_4bit_nc | TurboQuant + FlashAttention 2 | 50,688 | 1.547 | 3,309 × 32 | 105,888 | 10.45 | 14,715 |

FP8 used verified unit K and V scales, without calibration. The default
FlashInfer path failed during warmup without a working CUDA compiler.
We explicitly selected Triton for FP8. Backend changes affect speed.
TurboQuant kept layers 0, 1, 34 and 35 in BF16. The other 32 layers
used [134 bytes per head](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/turboquant/config.py#L122-L213)
across eight heads. The engine raised the requested page size from
16 to 32 tokens and forced FlashAttention 2 for this arm.
A 16-token estimate gives 105,904 slots. Rounding
down to whole effective pages predicts all three observed pools.

The shared synthetic ledger placed three keys near 10%, 50% and 90%.
Each length had four retrievals and four sums after a 512-token warmup.
Thinking was disabled. Score the first line before EOS. Ignore EOS for
timing to keep 64 greedy output tokens in each total. The serialized
prompt list had SHA-256
`5234a600ce4366261b43c407c734de51f29b46f8f317eeaf4f9e9a25be5fcf8f`.

Each cell below gives **p95 first token in seconds / p95 token gap in
milliseconds / median decode tokens per second** for one request at a
time. The first-token percentile is the maximum of eight observations.

| Total | BF16 | FP8 | TurboQuant |
|---:|---|---|---|
| 512 | 0.030 / 11.07 / 97.83 | 0.032 / 15.26 / 73.94 | 0.031 / 15.21 / 69.62 |
| 8,192 | 0.553 / 11.29 / 89.00 | 0.610 / 14.76 / 75.29 | 0.688 / 15.74 / 68.21 |
| 16,384 | 1.399 / 12.61 / 79.70 | 1.641 / 15.35 / 76.26 | 1.420 / 18.04 / 55.59 |
| 32,768 | 3.929 / 15.31 / 65.52 | 4.940 / 13.68 / 78.83 | 3.992 / 25.62 / 39.28 |

### Two simultaneous arrivals at 32,768 tokens each

| Cache | Completed | Peak decoding together | Max queue s | Max first token s | Pooled p95 gap ms | Wall s | Output tok/s including prefill | Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 2/2 | 1 | 4.89 | 8.82 | 15.29 | 9.78 | 13.08 | 1/2 |
| FP8 | 2/2 | 2 | 3.98 | 10.03 | 352.47 | 10.95 | 11.69 | 0/2 |
| TurboQuant | 2/2 | 2 | 3.28 | 8.30 | 283.39 | 10.05 | 12.74 | 1/2 |

Each engine counted 526,656 prompt and 2,240 generated tokens including
warmup, zero cached prompt tokens and zero preemptions. All met 30 s to
first token and 60 s to finish. BF16 serialized decode. Both compressed
arms exceeded the 250 ms gap limit. The stopping rule ended the ramp
before three or four requests. The target of three remains unproven.
Even alone at 32K, TurboQuant exceeded 1.5 times the BF16 gap.

BF16 and TurboQuant retrieved 16/16 (95% Wilson interval 81–100%).
FP8 retrieved 14/16 (64–97%), two paired losses and no wins, including
one loss at 32K. This exceeds the allowance of one loss overall.
All three scored 0/16 sums (0–19%), no paired wins or losses. Some
answers included an equation despite the integer-only instruction.
Others used wrong operands. The BF16 control failed the required 75%
per category. No burst had both answers correct. Retain the original
scores and [validate a fresh control](https://github.com/Alberto-Codes/vramfit/issues/635)
before comparing quality again.

## Scope of the result

Keep the [runtime surface](https://github.com/Alberto-Codes/vramfit/issues/484)
unchanged. There is no demonstrated workload here for a native preset
or [third-party integration](https://github.com/Alberto-Codes/turboquant-vllm/issues/86).
The pool calculation alone misses page changes, layer exceptions,
extra memory, queueing and slow decode.

[UltraQuant](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/attention/ops/ultraquant/format.py#L1-L16)
uses grouped FP4 with scales. At width 128 that layout takes 136 bytes
per K/V head pair. It is absent from the pinned
[CUDA priority list](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/platforms/cuda.py#L155-L180).
[KIVI](https://arxiv.org/abs/2402.02750) changes the quantization axes
for keys and values. Neither was measured here. A useful next control
would compare [calibrated FP8](https://docs.vllm.ai/en/v0.35.0/features/quantization/quantized_kvcache/)
with the native compressed cache under the same scheduling policy.
