---
status: stable
---

# VRAM budget math

> **Status: stable** — implemented in `vramfit.domain.budget` and computable via
> `vramfit budget`; the worked example below uses the target model's real
> config. The runtime-overhead constant remains a planning figure until
> measured under the serving runtime (llama.cpp per
> [ADR-0010](../adr/0010-sub-4-bit-serving-path.md)) on the reference
> box.

The plan step optimizes against a *weight budget*, which is what's left of
the card after everything else takes its cut.

```
weight_budget = vram_total − kv_cache − runtime_overhead − vision_line
```

The vision line is zero for a text-only card — the ledger's fourth
term exists only when the model card claims vision (see below).

## Weights

```
weight_bytes ≈ Σ_groups (params_in_group × effective_bits_group ÷ 8) × (1 + format_overhead)
```

`effective_bits` is what the runtime's quantization type really spends per
weight, block scales included — Q4_K stores a nominal 4-bit group at 4.5
bits/weight. When the target runtime has a measured table
([ADR-0014](../adr/0014-per-type-effective-bits.md)) the solver uses it and
`format_overhead` shrinks to a residual (~0.5%) for file metadata and
unquantized tensors. Without a table, nominal bits stand in and the scalar
(default 5%) has to cover the quantization metadata too. Embedding and
output-projection tensors are usually kept at 8-bit or higher and must be
counted; on large-vocab models they are gigabytes, not a rounding error.

## KV cache

Each attention layer prices its own cache (`KVLayer`, #421). Per layer
and sequence:

```
head_bytes     = sum of the allocated key and value rows for one head and token
layer_kv_bytes = n_kv_heads × head_bytes × cached_tokens
```

Three mechanisms decide `cached_tokens`, and one constant decides
which caches the layer pays for:

- A **global** layer caches `context` tokens — it grows with context.
- A **sliding** layer caches `min(context, window + 512)` tokens. The
  serving runtime pads each window with its `n_ubatch` batch size —
  512 by default, `KV_WINDOW_PAD_TOKENS`, measured on #431. Past the
  padded window the allocation is a constant.
- A **shared-KV** layer reuses an earlier layer's cache and allocates
  nothing (`num_kv_shared_layers`).
- `kv_tensors` is 2: the runtime allocates a K and a V cache for every
  layer, so `head_bytes` is the whole pair. A value of 1 prices the
  key cache alone. The field admits 1 or 2 and `KVLayer` refuses
  anything else, because a silent prefix would under-price the cache.
  Where the model declares `attention_k_eq_v` the runtime fills V with
  K but still allocates both, so the price stays 2 (#431).

The stack's total therefore splits into two terms: **KV growth**
(`kv_growth_bytes_per_token`, the global layers' bytes per context
token) and the **window pool** (`kv_window_pool_bytes`, the sliding
layers' saturated bytes per sequence). For a uniform full-attention
stack the pool is zero and the formula collapses to one product:

```
kv_growth_bytes_per_token = n_attention_layers × n_kv_heads × head_bytes
```

Multiply by context length and concurrent sequences. A matched pair
costs twice one row. Grouped-query attention reduces the number of
rows by reducing `n_kv_heads`.

### The two caches carry their own dtypes

The key cache and the value cache are priced as a **KV dtype pair**
(#424). llama.cpp already serves the two at separate types, so a
budget with one shared dtype cannot describe an asymmetric cache at
all. `--kv-dtype` names the key dtype and prices the value cache at it
too, which is the symmetric reading the budget has always had.
`--kv-value-dtype` splits the pair. With fp16 keys, fp8 values
reduce the symmetric fp16 price by one quarter.

The pair is run-wide. A per-layer assignment waits until a ruled
runtime accepts one (#424).

### Block storage ruling, 2026-12-18

The [#575 ruling](https://github.com/Alberto-Codes/vramfit/issues/575)
prices integer bytes per storage block. Use these
[GGML layouts](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/ggml/src/ggml-common.h#L196-L259).

| Dtype | Elements per block | Bytes per block | Bytes per 128-element head |
|---|---:|---:|---:|
| fp16, bf16 | 1 | 2 | 256 |
| fp8 | 1 | 1 | 128 |
| q8_0 | 32 | 34 | 136 |
| q4_0 | 32 | 18 | 72 |

Price each allocated row independently. Divide its head width by the
block length and multiply by the block bytes. Each quantized block
includes a two-byte scale. Reject a remainder, even if adjacent heads
would complete the block. This matches the
[head-width check](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/src/llama-context.cpp#L4810-L4842).
Shared layers allocate no rows. A key-only layer pays for K alone.
Apply window limits per layer and multiply by the sequence count.
Capacity uses this same cost. Only complete tokens and sequences fit.

These are payload estimates. They exclude page alignment, runtime
workspace beyond the supplied allowance and kernel availability.
The window estimate assumes a 512-token microbatch (#433).
llama.cpp requires Flash Attention for quantized V. Check the compiled
pair, effective cache types, placement and context before claiming a fit.
Disable automatic fitting during measurement. The `fp8` price alone
says nothing about the runtime's scale policy or answer quality.

### Worked example: Gemma 4 31B (mixed sliding/global)

From the official config (verified 2026-08-25, #423): 60 layers — 50
sliding (window 1024, 16 KV heads × width 256) and 10 global (4 KV
heads × width 512, `attention_k_eq_v`). The runtime allocates a K and
V pair on every layer (#431). At fp16, one sequence, measured on the
ruled instrument:

- KV growth: `10 × 4 × 512 × (2 + 2)` = **81,920 B/token**;
- window pool: `50 × 16 × 256 × (2 + 2) × (1024 + 512)` = **1,200 MiB**;
- total: **11.17 GiB at 128k context**, **21.17 GiB at 256k**.

Past ~1.5k tokens the card pays 80 KiB per extra token instead of the
~0.86 MiB the same 60 layers would charge priced fully global. That is the
arithmetic behind #423's capacity claim: every GiB of KV headroom buys
~13.1k tokens once the windows saturate.

## Capacity readout: the ledger in reverse

The forward ledger takes context and concurrency as inputs. But the
recipe's payoff — the VRAM its compression frees — deserves a readout of
its own (#422). Invert the ledger:

```
kv_headroom  = vram_total − weight_bytes(recipe) − runtime_overhead − vision_line
max_context  = the largest context whose KV cache fits kv_headroom
max_sequences = kv_headroom ÷ kv_cache_bytes(shape, context, 1 sequence)
```

On a uniform stack the first inverse reduces to one division by KV
growth. On a mixed stack it is piecewise: sliding terms saturate while
global terms grow, so `vramfit.domain.capacity` binary-searches
`kv_cache_bytes` itself over integer contexts in every case rather than
special-casing the uniform division. The result is exact at the fit boundary —
the returned context fits and one more token does not. An all-sliding
stack whose saturated pool fits the headroom has no finite maximum, and
the readout says so (`unbounded`) rather than inventing one.

On Gemma 4 31B the inverse reproduces the forward figures: a recipe
that leaves 11.17 GiB of KV headroom reads back exactly 128k tokens,
and the first further GiB buys 13,107 tokens (2³⁰ ÷ 81,920, floored —
later GiBs occasionally buy one more as the remainders line up). The same
headroom reads as concurrency at a fixed context — the serving
interpretation #68 parks — and as an image capacity when the caller
supplies a measured image token cost per
[ADR-0030](../adr/0030-vision-budget-sidecar.md) (its 2026-08-29
amendment records the vision-quality bound). `vramfit capacity`
prints all three from a packed recipe.

## Runtime overhead

CUDA context, allocator workspace, activation scratch, fragmentation.
Planning figure: **1.5–2 GiB** on a 24 GiB card until measured.

## Vision line

A multimodal checkpoint serves images through its projector sidecar,
and the sidecar costs VRAM the ledger must reserve: projector
weights, a compute reserve, and an image-encode transient. The line
is a *serving measurement*, never the mmproj file size — on Gemma 4
31B the vendor BF16 file is 1.118 GiB and its measured serving cost
was **1,600 MiB**, five ladder rungs of displaced global KV
([ADR-0030](../adr/0030-vision-budget-sidecar.md) decision 3,
2026-08-28 frame). The 2026-08-31 amendment re-measured the line at
**960 MiB** with the shipped converted sidecar — the line names its
sidecar and frame. The
budget subtracts the line only when the model card claims vision
(`vision_config` in its config); a card that claims no vision
subtracts nothing, and the ledger states the absence. The caller
supplies the measurement (`--vision-line`) — whether an unmeasured
vision-capable target should warn or refuse is ADR-0030's open
question. An under-budgeted encode fails at serve time: ADR-0030
records an HTTP 500 and a dead run at the contexts the line would
have protected.

## Worked example: the north-star target

Computed with `vramfit budget --model-config <nemotron config.json>` from
the real checkpoint config: 80 blocks of which **49 have attention** (31 are
NAS `no_op` blocks), GQA with 8 KV heads × head_dim 128 → **200,704 KV
bytes/token at fp16, 100,352 at fp8**.

RTX 4090 (24 GiB), 16k context, 1 sequence:

| Item | fp16 KV | fp8 KV |
|------|---------|--------|
| VRAM total | 24.00 GiB | 24.00 GiB |
| − KV cache @16k | 3.06 GiB | 1.53 GiB |
| − runtime overhead | 2.00 GiB | 2.00 GiB |
| **= weight budget** | **18.94 GiB** | **20.47 GiB** |

Against ~49B parameters (plus format overhead), the fp8-KV budget forces an
*average* of ~3.5 bits/parameter; fp16 KV forces ~3.3. Below uniform-4-bit,
above uniform-3. Selectivity is not an optimization here; it's the only way
the average can be spent unevenly enough to preserve quality. This
arithmetic is the entire reason the project exists — and it's also why
[ADR-0010](../adr/0010-sub-4-bit-serving-path.md) moves the benchmark's
serving path to GGUF, past vLLM's 4-bit kernel floor.
