---
status: stable
---

# CLI reference

> **Status: stable** — `version`, `budget`, `plan`, `scan`, `pack`,
> `refine`, `validate`, and `capacity` are implemented, and the flags
> and behaviors below match the built commands (audited 2026-08-14 on
> #149, promoted with the #228 build; `capacity` added 2026-08-26
> on #422, `refine` added 2026-09-14 UTC on #590). `pack` and `refine`
> cover the GGUF backend only (ADR-0010).

## `vramfit version`

Run `vramfit version` to print the installed package version.

## `vramfit budget`

Implemented. Prints the VRAM budget breakdown. The `--kv-headroom` value
for `plan` is the sum of the KV-cache and runtime-overhead lines. The attention shape comes from
exactly one source: `--model-config` (a Hugging Face `config.json`) or
the manual triple. The reader handles DeciLM NAS configs with
skipped-attention blocks and composite configs that nest the decoder
under `text_config`. It prices declared per-layer KV geometry (#421).
That covers a `layer_types` sliding/global pattern with its window,
split local/global head geometry, the `attention_k_eq_v` KV-head
override (#431), shared-KV layers that allocate no cache, and a hybrid
`layers_block_type` stack whose `mamba`, `moe`, and `mlp` blocks store
no KV (#427). A `hybrid_override_pattern` string expands to the same
stack, one block per letter: `M` mamba, `E` moe, `*` attention, `-`
mlp. An active window without `layer_types`, an unknown layer or block
type, an unknown pattern letter, or a llama-geometry key beside
`block_configs` refuses rather than guessing. So does a hybrid stack
beside `layer_types` or beside a `num_kv_shared_layers` above zero.
A `layers_block_type` list is authoritative when both keys come.

```
vramfit budget
  --vram SIZE            Total VRAM  [default: 24GiB]
  --context INT          Context length in tokens  [default: 16384]
  --kv-dtype TEXT        Key cache: fp16 | bf16 | fp8 | q8_0 | q4_0  [default: fp16]
  --kv-value-dtype TEXT  Value cache: fp16 | bf16 | fp8 | q8_0 | q4_0
                         [default: the --kv-dtype value]
  --sequences INT        Concurrent sequences  [default: 1]
  --overhead SIZE        Runtime overhead reservation  [default: 2GiB]
  --vision-line SIZE     Measured vision line, subtracted when the
                         card claims vision (ADR-0030)  [default: none]
  --model-config PATH    Model config.json to derive the shape from
  --attn-layers INT      Attention layer count (manual shape)
  --kv-heads INT         KV heads per layer (manual shape)
  --head-dim INT         Head dimension (manual shape)
```

Exits 1 when nothing is left for weights, and 2 on conflicting or missing
shape sources or a `--vision-line` with the manual shape triple.

```console
$ vramfit budget --model-config config.json --vram 24GiB --kv-dtype fp8
attention layers      49  (KV grows 100352 bytes/token, fp8)
VRAM total            24.00 GiB
- KV cache            1.53 GiB  (16384 tokens x 1 seq)
- runtime overhead    2.00 GiB
vision                none claimed — nothing subtracted
= weight budget       20.47 GiB
```

On a mixed sliding/global stack the first line adds the saturated
window pool, e.g. `(KV grows 81920 bytes/token, fp16, + 1.17 GiB
window pool per sequence)`. Each concurrent sequence pays its own
pool. The KV-cache line sums both terms at the given context and
`--sequences`.

`--kv-dtype` prices both caches on its own. `--kv-value-dtype`
prices the value cache apart from the key cache, the way llama.cpp
serves the two at separate types (#424). The first line then names
the pair:

```console
$ vramfit budget --attn-layers 49 --kv-heads 8 --head-dim 128 \
    --kv-dtype fp16 --kv-value-dtype fp8
attention layers      49  (KV grows 150528 bytes/token, fp16 keys / fp8 values)
VRAM total            24.00 GiB
- KV cache            2.30 GiB  (16384 tokens x 1 seq)
- runtime overhead    2.00 GiB
= weight budget       19.70 GiB
```

The pair is one run-wide assignment. The budget assigns no per-layer
KV type, and it will not until a ruled runtime accepts one (#424).
Each allocated head must have a width divisible by 32 for `q8_0`
or `q4_0`. Both commands exit 2 on a partial block. Prices include
block scales and exclude runtime page rounding. See the
[storage ruling](../explanation/vram-budget.md#block-storage-ruling-2026-12-18).

For example, the 49B target has 49 attention layers with eight
128-element heads each. At four blocks per head, this pair costs
`49 × 8 × 4 × (34 + 18) = 81,536` bytes per token.

```bash
vramfit budget --model-config config.json --kv-dtype q8_0 --kv-value-dtype q4_0
```

Confirm kernel support separately before using a pair.

The ledger subtracts `--vision-line` only when the model card
claims vision — a top-level `vision_config` object in
`--model-config`
([ADR-0030](../adr/0030-vision-budget-sidecar.md) decision 3). The
line is a serving measurement, never the mmproj file size. On the
Gemma 4 31B target it is 960 MiB with the shipped sidecar
(2026-08-31 frame, ADR-0030 amendment). A card that claims no vision subtracts
nothing and states the absence, as above — a supplied
`--vision-line` does not apply there, and the note says so. The
manual shape triple
carries no card, so it admits no `--vision-line`. A vision-claiming
card with no supplied line subtracts nothing and states the gap —
whether that case should warn or refuse is ADR-0030's open
question.

## `vramfit capacity`

Implemented. Prints the capacity readout for a packed recipe (#422):
the budget ledger run in reverse. The KV headroom is the card minus
the recipe's predicted weight bytes, minus `--overhead`, minus the
`--vision-line` the card's claim licenses. The command
solves the headroom against the per-layer KV arithmetic itself.
Sliding terms saturate while global terms grow, so the readout
stays exact on a mixed stack. The attention shape comes from
exactly one source, as in `budget`, and so does the
`--kv-dtype` / `--kv-value-dtype` pair. `--vram` defaults to the
VRAM budget the recipe records. The weights line uses the recipe's
predicted bytes — the packed file can exceed them (#307), and
`vramfit pack` re-checks the real bytes.

```
vramfit capacity RECIPE
  --vram SIZE            Total VRAM  [default: the recipe's record]
  --context INT          Fixed context — adds the sequence-capacity line
  --kv-dtype TEXT        Key cache: fp16 | bf16 | fp8 | q8_0 | q4_0  [default: fp16]
  --kv-value-dtype TEXT  Value cache: fp16 | bf16 | fp8 | q8_0 | q4_0
                         [default: the --kv-dtype value]
  --sequences INT        Concurrent sequences for the context line  [default: 1]
  --tokens-per-image INT Measured image token cost — adds the image-capacity line
  --overhead SIZE        Runtime overhead reservation  [default: 2GiB]
  --vision-line SIZE     Measured vision line, subtracted when the
                         card claims vision (ADR-0030)  [default: none]
  --model-config PATH    Model config.json to derive the shape from
  --attn-layers INT      Attention layer count (manual shape)
  --kv-heads INT         KV heads per layer (manual shape)
  --head-dim INT         Head dimension (manual shape)
```

Exits 1 when the recipe leaves nothing for KV cache or the recipe
or config cannot be read, and 2 on conflicting or missing shape
sources or a `--vision-line` with the manual shape triple.

```console
$ vramfit capacity recipe.json --model-config config.json \
    --context 32768 --tokens-per-image 256
attention layers      60  (KV grows 81920 bytes/token, fp16, + 1.17 GiB window pool per sequence)
VRAM total            24.00 GiB
- weights (recipe)    14.97 GiB
- runtime overhead    2.00 GiB
vision                claimed — no --vision-line supplied, nothing subtracted
= KV headroom         7.03 GiB
max context           76774 tokens  (1 sequence)
max sequences         1  (at 32768 tokens)
image capacity        299 images  (256 tokens per image, 1 sequence)
```

The example reproduces from two public files, checked 2026-09-04 with
`vramfit` 0.4.0 (#493): the `recipe.json` of the published
[Gemma 4 31B fit24gib pack](https://huggingface.co/Alberto-Codes/gemma-4-31B-it-fit24gib-GGUF)
and the `config.json` of `google/gemma-4-31B-it`.

The context and image lines print `unbounded` when the KV cache
stops growing inside the headroom — an all-sliding stack past its
padded windows. The reading is then not KV-limited. Both lines read per
the `--sequences` split and say so. The sequence line goes
`unbounded` only for a shape that allocates no KV, which no
admitted config produces. The image line divides the context
capacity by the `--tokens-per-image` cost the caller supplies.
The caller takes that cost from a measurement, not a config claim
([ADR-0030](../adr/0030-vision-budget-sidecar.md) decision 4) —
256 tokens per 768×768 image on the Gemma 4 31B target, against
the config's 280.
ADR-0030 rules the multimodal VRAM ledger, and its 2026-08-29
amendment records the measured vision-quality bound.

`--vision-line` follows the `budget` rules (ADR-0030 decision 3).
The headroom subtracts the line only when the card claims vision.
A card that claims no vision subtracts nothing, and the ledger
states the absence. The example above shows the vision-claiming
card with no measured line supplied.

## `vramfit plan`

Implemented. Solves a sensitivity map into a recipe under a VRAM budget.

```
vramfit plan SENSITIVITY_MAP
  --vram SIZE            Hard VRAM ceiling (e.g. 24GiB)  [required]
  --checkpoint PATH      Checkpoint the map was scanned from. Its
                         safetensors headers price every group and
                         state each group's row width, so a map
                         covering part of the model no longer
                         defines it (ADR-0029, #515). A schema-5 map
                         states its own widths, so it plans without
                         this option (#558)
  --kv-headroom SIZE     Reserved for KV cache + runtime  [default: 4GiB]
  --pin TEXT             Pin groups to a precision, repeatable (glob=bits)
  --protect TEXT         Hold tensors at a precision floor inside
                         their groups, repeatable (glob=bits)
  --exclude-imatrix TEXT Quantize matched protected tensors without
                         their imatrix rows, repeatable (glob)
  --out PATH             Output recipe  [default: recipe.json]
  --runtime TEXT         Target runtime the recipe is planned for
                         [default: llama.cpp]
  --format-overhead F    Overhead fraction on top of the size model
                         [default: 0.005 with an effective-bits
                         table, 0.05 without]
```

Size predictions follow
[ADR-0014](../adr/0014-per-type-effective-bits.md): a runtime with an
effective-bits table prices each precision at its real per-weight
cost (llama.cpp: Q4_K spends 4.5 bits, not 4), and the overhead
fraction covers only unquantized tensors and file metadata. A
runtime without a table (vLLM, or `--runtime` omitted via the API)
keeps the nominal-bits prediction and the 0.05 scalar.

A group whose measured rows the 256 super-block does not divide
prices through the expert-stack type table instead
([ADR-0028](../adr/0028-expert-stack-type-table.md)): 2.25 bits at
nominal 2, not Q2_K's 2.625. The measured width decides, and no
class name does (issue #515). So the 30B Nemotron target's 2688-wide
classes take that table, and Qwen3-Coder-30B-A3B's 2048-wide and
768-wide routed-expert stacks keep the k-quant table. A precision
without a table row (3) keeps its dense entry on refused rows — pack
refuses it, and the plan-time refusal stays an open question in
ADR-0028.

Two sources state those widths. A map at `vramfit_schema` 5 records
each group's measured width
([issue #558](https://github.com/Alberto-Codes/vramfit/issues/558)),
and `--checkpoint` measures them from the safetensors headers. The
plan folds the two and keeps the checkpoint's where both state a
width, because `pack` quantizes that checkpoint. A disagreement
draws one warning on stderr. The warning counts the contested
groups, names the first, states both of that group's widths, and
states the precedence rule.

Under a runtime carrying both type tables the width routes
between — `llama.cpp` today — `plan` refuses a layer-class or
routed-expert-stack group neither source states a width for. Such a
width would take the k-quant table by omission, which misprices the
group silently. So a published schema-5 stack map plans on its own.
An older map of the same groups records no width, so it still needs
`--checkpoint` today. Issue #558's second half stays open: no record
states whether such a map must refuse, keep this fallback, or take a
re-scan. A runtime with no table prices every group at nominal bits,
where the width moves no byte, so `--runtime vllm` plans either map
without `--checkpoint`. A whole-layer group holds classes of several
widths, so it needs no measured width and keeps the k-quant table.

Size source ([ADR-0029](../adr/0029-plan-independent-size-source.md)):
`--checkpoint` reads each safetensors shard header, which is a JSON
parse and needs no torch. It sums the tensors into the groups the map
names. A map carries the naming root the loaded model's module tree
names. The scan normalizes none. So a `backbone.`-rooted module tree
yields `backbone.`-rooted group names, and a llama-family module tree
yields `model.`.

The size source keys its own sums under `model.`, so a domain table
reconciles the two roots. `measured_width` reads a group's width
under either spelling, and the plan and the pack share that one
lookup (#515). The table is explicit and carries no prefix wildcard.
A checkpoint rooted outside the table refuses, rather than pricing
one stack against another (#177). The MTP block stays out, because a
GGUF numbers one layer stack and backbone and MTP cannot pack
together.

The coverage match reconciles no root. `uncovered_groups` compares
the map's group names against the discovered names by exact string. A
`backbone.`-rooted map planned against its own checkpoint marks every
decoder group uncovered. Root-less groups such as `lm_head` still
match, so the refusal below stays silent. The plan warns that the
checkpoint carries only some of the map's groups. It then prices the
map's groups and the checkpoint's groups together. The recipe
reserves roughly twice the model when the budget admits it. The plan
refuses as over budget otherwise. That refusal counts the held
groups and requests a scan of them. It states no coverage mismatch.
Issue #564 carries this defect. Issue #554 owns the general root
question.

The coverage match reconciles the leaf. `vramfit scan` names a group
from the loaded `transformers` model, and the installed version
decides how many of the checkpoint's projections one parameter holds.
Qwen3-MoE on `transformers` 5.16.1 loads gate and up as one
`mlp.experts.gate_up_proj`, while the checkpoint keeps
`mlp.experts.gate_proj` and `mlp.experts.up_proj` apart (#576). The
plan folds the checkpoint's halves onto each such **merged
projection**, against an explicit table and never a prefix wildcard.
It reads the name's last segment only, so one tower's projection can
never name another's.

The fold fires only where the checkpoint states every half and holds
no merged name of its own, where the map measures no half already,
and where the halves state one row width. One perturbation measured
one damage curve, so the plan prices the merged projection as one
group. The solver counts that measurement once and ranks the pair as
one unit of damage-per-byte. Nothing divides the curve, which would
invent a number the scan never measured.

The recipe then names the checkpoint's projections, because `pack`
addresses `ffn_gate_exps` and `ffn_up_exps` separately. Each such
**split group** is one recipe row. The rows share the pair's
precision and sum to the merged prediction. The first row carries the
measured damage, and the rest carry 0.0 — the value a recipe records
for a row no measurement prices. The command echoes every
reconciliation it made.

`--pin` reaches a folded pair under either spelling. The recipe names
the checkpoint's projections, so an operator reads those names and
pins them. Such a pin lands on the group the plan prices. Only a fold
this run made adds a spelling, so a plan without `--checkpoint`
refuses one with the ordinary `matches no group`. A checkpoint that
carries a projection by itself keeps it as a group instead.

Two pins that leave one parameter's projections at two widths
refuse. One parameter takes one precision, so keeping the later pin
would discard the earlier one without a word. The refusal reads the
widths that survive the usual override, so a later sweep that carries
every projection to one width lands.

The map itself passes through untouched. `plan` writes a recipe, and
the recipe schema carries no provenance field for the fold. Read the
command's echo, or the recipe's 0.0 damage rows, to tell an inherited
curve from a measured one.

The merge is a `transformers`-version property and not a model
property, so the same checkpoint scanned on an older `transformers`
needs no fold. A version bound would hide the gap rather than close
it.

A group the checkpoint holds and the map does not measure is
*uncovered*. It prices at reference precision, and the recipe assigns
it there at nominal 16, the F16 passthrough. Both halves matter.
`pack` runs `llama-quantize --pure` at the recipe's precision floor. So
a group the recipe leaves unnamed reaches the artifact at that floor,
and not at the reference bytes the plan reserved.

An uncovered group carries no damage curve, so the solver never
downgrades it. `--pin` reaches it (the 2026-08-22
[ADR-0007](../adr/0007-recipe-solver-strategy.md) amendment): a
pinned uncovered group prices at the pinned width instead of holding
at reference, and it never enters the downgrade loop.

The command refuses a target runtime that cannot serve reference
precision, when any uncovered group holds at reference. It refuses a
checkpoint carrying none of the map's groups. It warns and continues
when the checkpoint carries only some of them.

`pack` maps decoder-layer groups, routed-expert stacks, and the
layer classes in the
[ADR-0012](../adr/0012-gguf-type-mapping.md) class table, as amended
2026-08-20. It refuses every other `stack` group by name. A group of
an unquantizable class — the router's `mixer.gate`, the Mamba
`mixer.conv1d` — packs at the F16 passthrough, and `pack` refuses a
recipe that assigns it a lower width. `plan` prices such a group at
the 32 bits the converter wrote it at, not at `F16`'s 16 (#409), and
`scan` never discovers one (#204). The checkpoint keys such a tensor
by its own name under every `--group-by`, so it holds uncovered. A
map of such a family requires `--checkpoint`: `plan` without it
refuses, because the scan skipped the class and nothing else prices
it (ADR-0029 decision 3, amended 2026-09-04). `--runtime vllm`
refuses the map too. The class has no vLLM width until a vLLM pack
path exists.

With `--checkpoint`, `plan` warns when a map group includes an
unquantizable-class tensor that the checkpoint also holds as an uncovered
group. The warning names the map, the group, and the affected tensors.
The plan prices each such tensor twice: inside the group at its
assigned width, and held at the convert dtype. This affects layer maps
from before the discovery skip (#204). Re-scan the model to remove the
double count ([ADR-0029](../adr/0029-plan-independent-size-source.md)).

Pin semantics: patterns are case-sensitive `fnmatch` globs matched
against the full group name (`--pin "model.layers.0.*=8"`). With
`--checkpoint` the match universe is every discovered group, and
without it the map's groups (the 2026-08-22 ADR-0007 amendment). A
fold this run made adds each merged projection's checkpoint
spellings, under the rules stated above. A
pin may name any width the target runtime serves, beyond the map's
candidates, and a width the map never measured records 0.0 damage. A
pattern that matches no group is an error (typo detection). Later
pins override earlier ones for overlapping groups — repeating a
pattern moves it to the last position. Pins are recorded in the
recipe in their effective order.

A pin on a group of an unquantizable class (the router's
`mixer.gate`, the Mamba `mixer.conv1d`) resolves by how many groups
the pattern matches (the 2026-09-04 ADR-0007 amendment, #371). A
pattern that resolves to exactly one held group refuses, whether
spelled literally or as a glob. A pattern that resolves to more than
one group skips each held group it sweeps, and the command prints one
`warning:` line per skipped group naming the pattern, the group, and
the filter that holds it. The held group stays at the F16
passthrough. So `--pin "*=8"` pins every group the quantizer accepts
and warns about the rest. A multi-group pattern that sweeps only held
groups pins nothing and warns for each.

Protection semantics
([ADR-0022](../adr/0022-within-layer-protections.md)): patterns are
the same `fnmatch` language, matched against full *tensor* names
(`--protect "*.self_attn.v_proj.weight=5"`). A protected tensor
packs at the higher of its group's assignment and the floor, priced
by size only — predicted damage stays the group-level sum. The
command rejects a floor the target runtime cannot serve, a pattern
that matches no tensor, a protection on a single-tensor group (use
`--pin` — the embedding and output head hold one tensor each), and a
map without per-tensor sizes. A rule whose floor every matched
group's assignment already meets draws a no-op warning. The recipe
records the rules verbatim and the resolved (tensor, precision)
pairs. A pair exists only where the floor exceeds the group's
assignment (issue #59). A matched tensor whose assignment already
meets the floor draws a per-tensor warning, and the recipe drops
that pair — it would quantize identically to the unprotected
reference and falsely fail the reconstruction check. A dropped
pair's `--exclude-imatrix` mark drops with it, and the warning says
so. An `--exclude-imatrix` pattern left with no surviving pair is
rejected — the pack would keep the imatrix rows the pattern names.
A glob that also matches unprotected tensors draws a warning
naming what it did not cover. The unprotected rows stay (ADR-0023).

Exit codes: 1 when the map is invalid, the output is unwritable, no
recipe fits the budget (the gap is reported), or a `--protect` or
`--exclude-imatrix` rule is rejected. Exit 2 on malformed options (`--pin` or `--protect` not of
the form `pattern=bits` with positive bits, unparseable sizes, a
negative, NaN, or infinite `--format-overhead`, or a `--runtime`
outside the capability table).

## `vramfit scan`

Implemented. Measures per-group damage and writes a sensitivity map.
Requires the scan extra (`pip install "vramfit[scan]"`) — without
it the command exits 1 with the install hint.

```
vramfit scan MODEL
  --calibration PATH     Calibration text file (UTF-8)  [required]
  --out PATH             Output sensitivity map  [default: sensitivity.json]
  --precisions TEXT      Candidate bit-widths, strictly descending CSV,
                         2-bit floor, default per ADR-0010
                         [default: 8,4,3,2]
  --group-by TEXT        Grouping granularity (layer | tensor | stack)  [default: layer]
  --groups TEXT          Restrict the run to these group names (CSV).
                         Names must be keys --group-by produces
                         [default: every discovered group]
  --max-tokens INT       Calibration token budget  [default: 131072]
  --device TEXT          Device map: auto | cpu | cuda  [default: auto]
  --trust-remote-code    Allow model repos with custom code (the
                         north-star target needs this)
  --resume / --no-resume Continue from the checkpoint file  [default: resume]
  --within-group TEXT    Within-group method: rtn | kquant | q0 |
                         q0-imx2 | q0-fit2
                         (ADR-0018). kquant prices cells with the
                         ported K-quant reference quantizers (8, 4,
                         3, 2). q0 prices them with the ported
                         block quantizers Q2_0, Q4_0, and Q8_0 (8,
                         4, 2), which reach the rows no K-quant
                         tiles. q0-imx2 also assists the nominal-2
                         fit, and q0-fit2 runs that same 2-bit
                         encoder without a matrix. Each pairs only
                         with precisions its port covers
                         [default: rtn]
  --imatrix PATH         GGUF imatrix for assisted pricing
                         (ADR-0018, ADR-0020). Requires --within-group kquant,
                         q0, or q0-imx2. q0-imx2 requires this file,
                         and q0-fit2 refuses it.
                         Use the file the pack step will consume
                         [default: none]
  --runlog PATH          Run-log path (JSONL)
                         [default: <stem>.runlog.jsonl]
  --gpu-memory SIZE      Byte cap on GPU 0 model shards (e.g. 17GiB),
                         parsed with the same grammar as --vram.
                         Requires --device auto. Keeps workspace free
                         for activations and quantization
                         [default: none]
```

Every run appends machine-readable events to a run log
(`<stem>.runlog.jsonl`, ADR-0011): scan_started, meter_built,
resume_loaded, one cell_measured per cell with damage, seconds, and
the RSS high-water mark, then scan_finished or scan_halted. Every
finished (group x precision) cell lands in a checkpoint file next
to `--out` (`<stem>.checkpoint.json`). A rerun of the same scan resumes
from it. The checkpoint carries the scan's fingerprint (model, metric,
calibration path, token count, calibration SHA-256 and byte count,
grouping, precisions, method, imatrix path) — a rerun with
any of those changed refuses the checkpoint instead of mixing numbers.
The calibration text enters by content, so a re-issued corpus behind
an unchanged path refuses the checkpoint. The digest pins the corpus,
not the tokenizer. A digest match does not promise the same
`calibration_tokens` count.
Checkpoints written before that change do
not resume — pass `--no-resume`. Every other input
enters by path: do not swap weights or an imatrix under an unchanged
path between resumes.
`--no-resume` deletes the checkpoint first and says so.

`--groups` takes literal names and no glob, by maintainer ruling
(2026-08-18, [#340](https://github.com/Alberto-Codes/vramfit/issues/340#issuecomment-5335499043),
recorded in chart #158's Notes). The three `plan` globs, `--pin`,
`--protect`, and `--exclude-imatrix`, act on a map the scan already
priced, so a pattern that matches too widely spends no compute.
`--groups` decides what the scan pays to measure. The
refuse-on-no-match rule catches a selection that matches nothing and
never one that matches too much. An enumerated list cannot widen, and
the run log records it verbatim.

`--groups` restricts the run to named groups. A caller that wants 46 of
164 groups pays for 46. The map then carries the selected groups alone.
A name that matches no discovered group halts the run. The halt runs
after the model loads and before any cell measures. It names every
unmatched name at once and records the stage `group_select`.

The selection stays out of the fingerprint, because a group subset is
not provenance. So a narrow run and a wide run share one checkpoint on
purpose. A narrowed run reuses the wide run's cells for the groups it
selects. The cells in deselected groups stay in the file, and the run
reports how many it ignored.

The checkpoint still validates against the whole model first. A cell
outside the full grid, or a cell that repeats, halts the run whatever
the selection. A selection narrows what a run measures and never what
it checks.

A meter that reports one group name more than once halts the run before the
selection matches and before the checkpoint loads. The halt names
each repeated group, calls it a meter defect, and records the stage
`group_discovery`. It offers no `--no-resume` hint, because the
checkpoint is not at fault.

A narrowed map measures a subset of the model. `vramfit plan
--checkpoint` prices the rest: it reads the checkpoint's safetensors
headers and holds every unmeasured group at reference precision
(ADR-0029). Without that option the map still defines the model, and
the command says so. A map of a family whose class the scan skips
refuses without it, as [`vramfit plan`](#vramfit-plan) records.

Groups that `auto` sharding offloads to host RAM measure through
accelerate's weights map (ADR-0015) — `meter_built` reports the count
as `offloaded_groups`. The scan refuses a model whose weights fall
beyond host RAM (disk spill) — an unperturbable weight would record
zero damage. Raise `--gpu-memory`, free host RAM, or use a smaller
model.

With `--imatrix` the kquant fit weighs every covered tensor with the
pack's importance matrix (assisted pricing, ADR-0020). The map records
the token `kquant-imx` and the imatrix path in `scan.imatrix`. The
command echoes the coverage split, and `meter_built` records it as
`imatrix_covered` and `imatrix_uncovered` — uncovered tensors price
unassisted, the `llama-quantize` fallback (`token_embd` is the
expected miss). A covered tensor whose rows do not divide into
256-element super-blocks joins the uncovered set instead of refusing
the scan. A scan is only comparable to a pack that consumes the
same imatrix file — the CLI resolves the path, and the map records
the resolved spelling. An assisted scan also reads each fused
expert stack's count vector and pools each group's vectors into the
`imatrix_counts` count minimum, median, and maximum
([ADR-0026](../adr/0026-moe-expert-pricing.md) decision 4). A group
without a resolved expert stack records none — see the
[sensitivity map format](../reference/sensitivity-map.md).

Exit codes: 1 when the scan extra is missing, the calibration file
holds no bytes, the model or calibration cannot load, sharding
offloaded a quantizable group beyond host RAM,
a `--groups` name matches no discovered group, the checkpoint
belongs to a different scan, a measurement fails (the checkpoint keeps
completed cells), a checkpoint write fails, or the map cannot be
written. Exit 2 on malformed `--precisions`, `--group-by`, `--groups`,
`--within-group`, or `--gpu-memory`, a `--gpu-memory` without
`--device auto`, a `--within-group kquant` or `q0` combined with
precisions the port does not cover, an `--imatrix` without
`--within-group kquant` or naming a missing file, or a missing
`--out` or `--runlog` directory.

A `kquant` scan also refuses a cell whose mapped type cannot tile the
tensor's rows, and the message names the parameter, the type, the
block size, and the row length. `Q2_K`, `Q3_K`, and `Q4_K` block 256
elements, which divides neither 2688 nor 1856 — the routed-expert row
lengths on the 30B target. `llama-quantize` never applies those types
there. `tensor_type_fallback` warns and substitutes `Q4_0` or `Q5_0`,
so pricing the requested type records a frame the pack cannot apply.
`Q8_0` blocks 32 elements and reaches both rows, so nominal 8 never
refuses. Use `--within-group q0` for those rows.

## `vramfit validate`

Implemented. Runs the whole-recipe validation pass (ADR-0006). The
command quantizes every group to its assigned precision in one
calibration pass. The pass uses the scan's own quantization,
selected with `--within-group` and `--imatrix`. The pass only checks
additivity when its frame matches the map that priced the recipe
(ADR-0019) — a recipe that records its map's method resolves the
frame by itself, and the command refuses flags that contradict the
record. Recipes without the record leave the pairing to the caller,
with a warning. The
command reports the measured damage next to the recipe's summed
marginal damages. The gap is the additivity assumption leaking.
Requires the scan extra — without it the command exits 1 with the
install hint.

```
vramfit validate RECIPE
  --calibration PATH     Calibration text file (UTF-8)  [required]
  --model TEXT           Model id or checkpoint path
                         [default: the recipe's model_id]
  --max-tokens INT       Calibration token budget  [default: 131072]
  --group-by TEXT        Grouping granularity (layer | tensor | stack)  [default: layer]
  --device TEXT          Device map: auto | cpu | cuda  [default: auto]
  --trust-remote-code    Allow model repos with custom code
  --gpu-memory SIZE      Byte cap on GPU 0 model shards (e.g. 17GiB).
                         Requires --device auto  [default: none]
  --within-group TEXT    Within-group method: rtn | kquant | q0 |
                         q0-imx2 | q0-fit2
                         (ADR-0018)  [default: the recipe's recorded
                         method, or rtn without a record]
  --imatrix PATH         GGUF imatrix for assisted measurement
                         (ADR-0020). Required when the recipe was
                         priced on an assisted map. --within-group
                         q0-imx2 requires this file too, and
                         q0-fit2 refuses it — use the
                         map's imatrix file  [default: none]
  --runlog PATH          Run-log path (JSONL)
                         [default: <recipe stem>.validation.runlog.jsonl]
```

With offloaded groups, the whole-recipe pass restores their originals
from the model's safetensors shards (ADR-0015), so `--model` must
point at a local safetensors directory — a bare hub id is refused
before any weight changes.

Use the scan's calibration file and token budget — damage values are
only comparable within one calibration set. The command refuses a
recipe whose groups do not match the model's discovered groups (wrong
model or wrong `--group-by`). The pass loads the same `transformers`
the scan did, so a recipe's split-group rows fold back onto the
merged name the model reports before that match (#576). A merged
projection the recipe names at two precisions cannot fold. That
refusal states the one-precision rule instead of the general advice,
because no scan on this `transformers` names the projections apart.
A `--model` that differs from the
recipe's `model_id` prints a warning — the comparison assumes the
scanned model. An `--imatrix` that differs from the recipe's recorded
imatrix path also prints a warning — a different file contaminates
the additivity comparison. The command echoes the imatrix coverage
split like the scan does. The command reports the gap and does not
gate on it: the invalidation threshold is an open question in
ADR-0006 until measured gaps exist.

Every run appends events to a run log: validation_started,
meter_built, then validation_finished with predicted_damage,
measured_damage, gap, and ratio — or validation_halted (stage:
meter_build, group_match, or measure).

```console
$ vramfit validate recipe.json --calibration calib.txt --max-tokens 32768
validated 37 groups over 32768 tokens
summed marginal damage (predicted)  0.066107
whole-recipe damage (measured)      0.032240
gap -0.033867 (-51.2 % of predicted)
```

Exit codes: 1 when the recipe is invalid, the scan extra is missing,
the model or calibration cannot load, the recipe's groups do not match
the model's, or the measurement fails. Exit 2 on a malformed
`--group-by`, `--within-group`, or `--gpu-memory`, a `--gpu-memory`
without `--device auto`, an `--imatrix` without the kquant method or
naming a missing file, a frame that contradicts the recipe's
recorded method, a `--within-group kquant` or `q0` that meets
recipe assignments the ported quantizers do not cover, or a missing
`--runlog` directory.

## `vramfit pack`

Implemented for the GGUF backend (ADR-0010, ADR-0012). Applies a
recipe through llama.cpp's quantizer: one f16 base GGUF conversion
(reused when present), then `llama-quantize` with one type override
per layer group. The embedding assignment binds
`--token-embedding-type`. An `lm_head` group binds
`--output-tensor-type` with its own assignment — without one, the
embedding assignment pins an untied head (ADR-0012 as amended). The
base type is the recipe's precision floor, applied with `--pure`, so
no heuristic mixing leaks in. After the quantizer exits 0 the command
rewrites the file's `general.file_type` to the tensor type that
covers the most bytes in the file (ADR-0012 decision 3, the
2026-09-04 amendment). The quantizer stamps the floor there, and on
a mixed pack the floor can name a type the file does not hold.
Then the command holds the file's `tokenizer.chat_template` against
the checkpoint's chat template, from `chat_template.jinja` or
`tokenizer_config.json` (#617). A file with none takes the
checkpoint's. A different one halts the pack at stage `quantize`.
A checkpoint with no template packs, and the command warns on
stderr that llama.cpp falls back to its ChatML template.

A group whose measured rows the 256 super-block does not divide maps
through the expert-stack type table
([ADR-0028](../adr/0028-expert-stack-type-table.md)): 8 to `Q8_0`, 6
to `Q5_1`, 5 to `Q5_0`, 4 to `Q4_0`, 2 to `Q2_0`. Every k-quant packs
256-element super-blocks, so the dense table cannot reach such a row.
The measured width decides, and no class name does (issue #515). A
2048-wide or 768-wide routed-expert stack keeps the k-quant table and
takes nominal 3. The backend refuses a precision without a row in the
table the width selected. Nominal 3 on refused rows draws the
dedicated refusal: it names the group, its measured row width, the
empty 2.25–4.25 bits-per-weight gap, and both neighboring table
entries.

`pack` reads those widths itself, from the checkpoint's safetensors
shard headers under `--model`. The read is a JSON parse of each
header and runs before the convert stage. A recipe needs readable
shards for a routed-expert stack, or for a layer-class group the
ADR-0012 class table maps, even when `--base-gguf` names a base the
command reuses. A group the read states no width for exits 1, and
the message names the group. A recipe of whole-layer groups reads
no shards, and neither does one whose only class groups are
unquantizable — the Nemotron-H `mixer.conv1d` and `mixer.gate` hold
at the convert dtype (#409), so no width decides anything for them.

```
vramfit pack RECIPE
  --llama-cpp PATH       llama.cpp checkout with convert_hf_to_gguf.py
                         and build/bin/llama-quantize  [required]
  --model PATH           Model checkpoint directory
                         [default: the recipe's model_id]
  --out PATH             Packed model path  [default: packed.gguf]
  --base-gguf PATH       f16 base GGUF, reused when present
                         [default: <model name>-f16.gguf beside --out]
  --python-bin PATH      Interpreter for the convert script and
                         vramfit's Q2_0 encoder — install
                         vramfit[pack] to provision it
                         [default: current]
  --threads INT          Thread count for the quantizer, vramfit's
                         Q2_0 encoder, and the smoke test
                         [default: 8]
  --imatrix PATH         Importance matrix for the quantizer
                         (ADR-0016)  [default: none]
  --mmproj PATH          Vendor mmproj shipped beside --out as the
                         projector sidecar (ADR-0030)  [default: none]
  --smoke-text PATH      Text for the post-pack smoke test (ADR-0017)
                         [default: none — pack warns]
  --smoke-chunks INT     Smoke-test chunk count  [default: 2]
  --smoke-threshold F    Perplexity ceiling a passing smoke test
                         stays under  [default: 1000]
  --runlog PATH          Run-log path (JSONL)
                         [default: <stem>.runlog.jsonl]
```

A recipe priced on an assisted map records its imatrix — the command
warns when `--imatrix` is absent or names a different file, because
the pack would not match the map's frame (ADR-0020). A warning, not
a refusal: packing itself works either way.

Every pack holds the recipe's overrides against the base GGUF's
tensor names before the quantizer runs. An override no tensor matches
refuses the pack (#303).

That read opens one file. The pack step refuses a base GGUF that
declares itself one shard of a split file, before the override check
runs. The message
names the shard, the shard count, and `llama-gguf-split --merge`. A
shard carries part of the model, so holding a whole recipe against it
reports a correct recipe as wrong (#308). `llama-quantize` follows
the chain from a first shard, so vramfit accepts less than the tool
at that one input. Every later shard the tool refuses itself. Issue
#351 carries whether the read should follow the chain too.

The same read holds the two dedicated flags against the exact tensors
they bind. `--token-embedding-type` reaches `token_embd.weight` or
`per_layer_token_embd.weight`, and `--output-tensor-type` reaches
`output.weight`. The base GGUF may carry none of a flag's target
tensors. The flag then binds nothing and the quantizer exits 0, so
that tensor takes the floor while the record states the recipe's
type. The command refuses a recipe whose `lm_head` group meets a base
GGUF with no `output.weight`. It refuses an embedding group the same
way, against a file carrying neither embedding tensor (#306).

A recipe with no `lm_head` group does not refuse. Its output flag
carries the embedding's assignment, and ADR-0012 decision 2 rules that
flag a no-op on a model that ties embeddings. The head is the
embedding tensor there, which the embedding flag already typed.

A layer the file numbers that no override
reaches does not refuse: it packs at the base-type floor, which
ADR-0012 decision 3 describes. The quantizer prints nothing for it,
so a console warning states the count and names the layers, and the
`model_packed` event carries them under `floored_layers` — a report,
never a gate (#307). Those layers carry no assignment, so the packed
file exceeds `plan.predicted_total_bytes` by their cost. Issue #320
carries whether the case should refuse instead.

An `--imatrix` pack also reads the matrix's `.counts` tensors
against the base GGUF, between the convert and quantize stages
([ADR-0026](../adr/0026-moe-expert-pricing.md) decision 5). The
quantizer fills a zero-count expert's row with ones and prints no
warning, so only this read finds the case. A console warning states
the zero-count pair total (#226). Each pair lands in the
`model_packed` event under `imatrix_zero_count_experts`, as
two-element `[stack, expert]` arrays — a report, never a gate. A matrix the reader cannot vouch
for halts the pack before the quantizer runs. The refusals form a
closed list: not an imatrix, no counts, an unknown tensor suffix,
a sums tensor without its counts twin, a count that is negative or
not finite, or a count length that contradicts the base tensor.
The read needs gguf-py, which the gguf extra provisions without
torch (#310). A matrix-less pack touches neither the library nor the
file.

A protected recipe drives its resolved (tensor, precision) pairs as
extra overrides, placed *before* the group overrides — the quantizer
applies the first matching pattern
([ADR-0022](../adr/0022-within-layer-protections.md)).

The command scans the quantizer's merged output for the
type-fallback warning pair
([ADR-0028](../adr/0028-expert-stack-type-table.md) decision 3). A
match means the quantizer substituted a type on a zero exit, so the
packed file no longer carries the recipe. The pack halts with exit
1 and keeps the file. The `pack_halted` event carries stage
`type_fallback`, every rewritten tensor, and the requested and
substituted types. The ADR-0016 imatrix-miss scan records and
continues — this scan halts.

The imatrix-miss scan halts on one input. A miss whose tensor name
carries U+FFFD means `run_tool` could not decode that name, so the
command refuses to record it as coverage (#252). The halt reports
stage `quantize`, keeps the packed file, and names every
undecodable tensor. A pack without `--imatrix` runs no such scan.

After quantizing, the command re-checks the packed file's real bytes
against `plan.weight_budget_bytes` — nominal-bit predictions
undershoot GGUF's effective bits (ADR-0012). A second line compares
the same bytes against `plan.predicted_total_bytes`: the signed
delta and its fraction of the prediction. A delta past the
predicted-bytes tolerance of 1.0 % warns on stderr and never
refuses — the weight budget stays the only size gate (ADR-0012
decision 4, amended 2026-09-04). A recipe with no positive
prediction prints that the prediction is absent. The prediction
comes from the recipe file, so a replay compares against the same
number. On a protected pack made
with `--imatrix`, the reconstruction check then runs, mandatory
([ADR-0022](../adr/0022-within-layer-protections.md)): the command
packs the same recipe with its protections stripped as the
reference, dequantizes every protected tensor from both files with
gguf-py, and compares each against the f16 base. The reference file
is deleted after measurement. A tensor that does not reconstruct
strictly closer to f16 than its unprotected type is collapsed — the
command names it, keeps the file, and exits 1. The remedy is the
user's: re-plan with `--exclude-imatrix` for the named tensors
(ADR-0023) — the refusal prints the exact flags. A
protected pack without `--imatrix` skips the check with a note —
every known fit collapse involved a promotion under one. A recipe
that records protections but resolved no pairs also skips with a
note: every floor was a per-tensor no-op at plan time (issue #59).

A recipe with imatrix exclusions drives one `--exclude-weights`
flag per marked pair when the pack runs with `--imatrix`
([ADR-0023](../adr/0023-imatrix-exclusions.md)). The excluded
tensors keep their promoted types and quantize without their
imatrix rows. The command reads the matrix's entry names first and
refuses an exclusion that reaches none of them. The quantizer erases
a row by substring, so such a name erases nothing and exits 0. The
tensor would keep the fit the recipe asked to drop, and the record
would state an exclusion that never applied. Packing such a recipe
without `--imatrix` warns that the exclusions change nothing.

A recipe recording `q0-imx2` or `q0-fit2` takes the pre-encoding stage
([ADR-0032](../adr/0032-assisted-q2-encoder-home.md),
[ADR-0018](../adr/0018-kquant-within-group-method.md)'s 2026-09-17
amendment).
Under `q0-imx2` the command selects the `Q2_0` tensors the matrix
covers, and under `q0-fit2` every candidate, because that fit reads
no matrix. It then runs the
encoder as a separate program under `--python-bin`, and writes a
temporary mixed GGUF beside `--out`. `llama-quantize` then reads
that file under the same flags and never `--allow-requantize`.
After the zero exit the command reads the packed payload bytes back
and refuses a mismatch. The stage refuses before it writes when an
override would leave a selected tensor at another type, or when its
rows do not divide into 64-element blocks. Under `q0-imx2` it also
refuses a pack without `--imatrix`, because the recipe priced an
assisted fit, and there a tensor the matrix does not cover, and one
the recipe excludes, pack stock. Under `q0-fit2` the matrix still
reaches the stock pass for the widths it fits, and decides nothing
about the nominal-2 encoder. The `model_packed` event records the
tensors under `pre_encoded`, the encoder revision under
`q2_0_encoder`, and whether the matrix weighted that fit under
`pre_encode_assisted`. A stage
failure removes the temporary mixed GGUF and the payload directory,
and names them. A failure after the stage keeps both for inspection
and names them.

`--mmproj` ships the supplied mmproj beside `--out` as the
projector sidecar
([ADR-0030](../adr/0030-vision-budget-sidecar.md) decision 2, as
amended 2026-08-31). The
stage runs after the size check and the reconstruction gate pass:
a byte-identical copy under
the supplied file name, proven by SHA-256 of the source and the copy.
A stale file at the destination is replaced. A symlink there
refuses, and a mismatch removes the copy — each halts with the
decoder kept. The `sidecar_shipped` event
carries the path, the bytes, and the digest. The sidecar never
enters the weight budget — the vision line is a serving
measurement, not the file size (decision 3). The command refuses an
`--mmproj` whose copy would land on a run-owned path — the decoder,
the base GGUF, the run log, or the reconstruction reference —
before any tool runs. An empty `--mmproj` refuses the same way.

With `--smoke-text` the command runs the smoke test: `--smoke-chunks` perplexity chunks through
`build/bin/llama-perplexity`, gated by the `--smoke-threshold`
ceiling (ADR-0017). Without the flag the command warns that the
packed model is unproven. Every run appends the pack events to the
run log: pack_started, gguf_converted (with `reused`), model_packed
(real bytes, base type, embedding and output tensor types, override
count, imatrix, uncovered tensors, excluded tensors, zero-count
experts, floored layers, declared file type, pre-encoded tensors,
the Q2_0 encoder revision, `pre_encode_assisted` (the last three
empty, null, and false on the stock path), `chat_template_source`,
and `chat_template_embedded`), size_checked (margin,
`fits`, `predicted_total_bytes`, `predicted_delta_bytes`,
`predicted_delta_fraction`, and `predicted_within_tolerance` — all
four null when the prediction is absent), reconstruction_checked
when the gate ran
(per-tensor
protected and reference RMSE, `collapsed`, `passed`),
sidecar_shipped when `--mmproj` shipped (mmproj, path,
bytes, sha256), smoke_tested
when the smoke test ran (perplexity — null
when non-finite, with a text copy — threshold, chunks, `passed`),
then pack_finished (with `smoked`) or pack_halted (stage:
convert, imatrix_counts, quantize, type_fallback, size_check,
reconstruction, sidecar, or smoke).

Exit codes: 1 when the recipe is invalid, the model directory does
not exist, a toolchain stage fails, the quantizer substitutes a
type (the file is kept), the packed model exceeds the
weight budget, the reconstruction check finds a collapsed tensor
(the file is kept), the sidecar copy fails or does not match its
source, or the smoke test fails (the file is kept).
Exit 2 when the llama.cpp checkout misses a needed tool,
`--imatrix`, `--mmproj`, or `--smoke-text` is not a file,
`--mmproj` is empty or its copy would land on a run-owned path,
`--smoke-threshold` is
not positive, or the `--out`/`--runlog` directory does not exist.

## `vramfit refine`

Searches a solved recipe's equal-byte neighbourhood and reports which
arm, if any, measures better than the recipe itself (ADR-0031).

```console
$ vramfit refine recipe.json --map map.json --llama-cpp ~/llama.cpp \
    --base-logits base.logits --eval-text wiki.test.raw \
    --runtime-build b10362 --hardware "H100 SXM" --bar 7.8
```

An arm swaps two assignments: one group's precision rises to a
second group's, and that second group's falls to the first's. The
command reprices both groups at their new precisions through the same
predictor `vramfit plan` used, and keeps the arm only when the two
repriced groups spend what they spent before. So every arm spends the
recipe's exact byte total and competes inside the same weight budget.
Equal reference size is not the test and the command does not use it:
a group's effective-bits table follows its measured row width, so one
reference size can carry two prices. It also skips any pair
naming a group the recipe already fixes: a group a `--pin` pattern
covers, or a group holding a tensor a `--protect` pattern floors.
Protections resolve from the recipe's verbatim patterns, not from its
resolved pairs, so a floor the assignment already meets still fixes
its group. The pack reads an arm's assignments and never its pins, so
a swap that moved a fixed group would pack against the constraint the
plan records.

**Every arm is packed and measured.** The sensitivity map does not
order the neighbourhood it prices — Spearman rho was +0.146 over the
fifteen arms of the 2026-09-11 sweep — so nothing here ranks by
prediction. When `--limit` is smaller than the neighbourhood, the
command takes an evenly spaced stride through the enumeration, which
is independent of the map.

The control runs first. A candidate's number is unreadable until the
control reproduces the frame it claims to be measured in.

Options: `--map` (required), `--llama-cpp` (required),
`--base-logits` (required), `--eval-text` (required),
`--runtime-build` (required), `--hardware` (required), `--bar`
(required), `--model`, `--base-gguf`, `--imatrix`, `--out-dir`
(default `arms`), `--out`, `--limit` (default 15), `--threads`,
`--python-bin`, `--runlog`, `--overwrite`.

The command checks every path it needs before the convert stage: the
three llama.cpp tools, `--imatrix` when given, and the destinations
`--out` and `--runlog` name. `--out-dir` is created first, so an
`--out` inside it resolves. A missing path costs no card time, and an
unwritable destination costs no measurement.

**It refuses an `--out` that already records a measured pass.** Each
write replaces that file and the default path is deterministic, so a
re-run on the same recipe would destroy the arms an earlier pass
banked, about four minutes in. The refusal names the file, whether
that pass finished or stopped, and how many arms it holds. A
control-only record reads as `0 arms`, because the control is a
measurement too. Pass `--overwrite` to replace the record anyway. A
declined pass measured nothing and never refuses, and neither does a
path holding another artifact.

It refuses a `--map` whose `model_id` differs from the recipe's. Every
other stage derives the recipe from the map inside one `plan` run, so
`refine` is the first command that can be handed a mismatched pair,
and a mismatched map otherwise declines cleanly — a comparison that
never happened, reading as a published no-winner result.

It warns, as `pack` does, when the recipe records an imatrix and
`--imatrix` is absent or names a different file (ADR-0020).

`--base-logits` names logits stored from the reference build. Write
them once with `llama-perplexity --kl-divergence-base` over the f16
base GGUF. Every arm measures against that same file, or the arms do
not compare.

`--bar` is the sigma an arm must clear to win, and the command has no
opinion about the right value. State it on every run. The project's
artifact precedent is 7.8 sigma.

Writes one refinement sidecar, by default beside the recipe at
`<recipe>.refinement.json`. It records every arm measured, the
winner, the stated bar, the control with its sigma, and the frame,
enumerated once below. The map's predicted delta is recorded as
provenance and orders nothing.

**The pass writes that file as it runs.** It writes once when the
control is measured, again after each arm, and last with the winner.
A pass that stops at arm 12 of 16 therefore leaves twelve measured
arms and its control behind, each with its mean, delta, sigma, and
better-chunk count. Every write replaces the file in one step, so an
interrupted pass leaves the record before it rather than a truncated
one. An arm costs about 0.48 USD of card time and its packed file is
deleted once measured, so an arm the pass did not write is an arm
nobody can read or re-measure.

Each record carries `finished`. Read it before `winner`. A null
winner means the pass judged every arm and kept none only when
`finished` is true. False marks a record the pass wrote before
selection ran, whose arms are real measurements. A declined pass is
finished: declining is an outcome, not an interruption.

The control's measured mean also prints to the terminal when it
lands, before the first arm packs. The control is the gate — every
arm's number is read against it — and it finishes about four minutes
into a pass that runs about 59 minutes on the 30B target. An operator
whose control did not reproduce its published frame can stop the pass
there rather than paying for the remaining arms.

Each arm also records `budget_margin`,
`weight_budget_bytes - packed_bytes`, the same figure `vramfit pack`
gates on. Byte-neutrality equalizes *predicted* bytes, so a swap can
still pack over: a negative margin means the arm exceeded the budget
its recipe was solved for. Such an arm is measured, recorded with its
margin, reported as excluded, and kept out of selection — never
dropped, because it cost card time. An arm that was never evaluated
has no entry at all. A control that exceeds the budget stops the
pass, because nothing downstream is readable against it — it refuses
between its pack and its measurement, so the pass never pays to
measure a control it will reject.

One classification serves the summary line and the run log. It names
the arms selection judged, the arms the budget excluded, and the arm
kept, so the two surfaces cannot describe one pass differently. An
arm excluded for budget is never reported as one that failed to clear
the bar. A winner is reported against the arms it was judged against,
with the exclusions counted separately. When the budget excluded
every arm, the summary says so rather than claiming nothing was
measured.

It also records `neighbourhood_moves`, how many byte-neutral moves
the neighbourhood held before `--limit` sampled it. Read it beside
the arm count: 15 arms of 15 and 15 arms of 385 are different
results.

It counts what was enumerated, never the outcome. A declined pass
records 0 only when the neighbourhood was genuinely empty. A pass
that declines for another reason — a pin this map cannot resolve —
records the moves it found, because a recipe with 385 moves the pass
could not prove safe is not a recipe with no neighbourhood.

**The frame carries every input whose substitution would change the
number.** That is the rule, and the instances follow from it: the
runtime build, the hardware, and the content identity of the
evaluation corpus, the reference logits, and the importance matrix.
The command hashes each of those three files once and records the
SHA-256 digest and the byte count, so two passes over different bytes
never record the same frame even under one path. A pass run without `--imatrix`
records `"imatrix": null`, so an assisted pass and an unassisted one
never serialize alike.

`--base-logits` is the sharpest of those: every divergence is
computed against those bytes. The three hashes run last in the
pre-flight, because the reference logits reach 39.7 GB on the 49B
target. An empty `--runtime-build` or `--hardware` — an unset shell
variable, say — refuses before the first byte is read.

The command reports what it measured and never a verdict on the
recipe. Every outcome line, winner or none, names the arms it
evaluated and the neighbourhood they came from, because a sample
supports no conclusion about the arms it never measured.

A recipe with no legal swap declines before the first pack: it packs
nothing and measures nothing, so it spends no card time. It does hash
the frame's inputs first, because the sidecar names them by content
even on a decline. The published 49B recipe is that case: 81 of its
82 groups sit at the 3-bit floor. A recipe carrying a pin the map cannot
resolve declines too. The pass resolves pins against the map's groups
alone, so a pin spelled with a checkpoint-discovered or
merged-projection name is reported as missed, and the command
declines rather than measuring arms that may violate it. That is a
choice and not a limit: the command opens the checkpoint for the row
widths one step earlier, so the names that would widen the match are
readable at that moment. Reading them is a second read the command
does not make today.

Each arm's packed file is deleted once the meter has read it. The
30B target's arms are about 21 GiB each, so a pass keeps none of
them past its own measurement.

The command writes a sidecar and never a refined recipe. Promoting a
winning arm to an artifact needs a tier-3 slice and a serve test.

Run log: refine_started (arms, neighbourhood_moves, bar) or
refine_declined (reason, neighbourhood_moves),
base_converted, then the control's arm_packing, arm_packed, and
control_measured, then per arm arm_packing, arm_packed,
arm_measured, and arm_over_budget for an excluded
arm, then refine_finished (winner, judged, excluded, refusal). Every
arm_packed carries budget_margin, control and candidate alike.

control_measured and arm_measured carry the same fields: arm, mean,
delta, sigma, better_chunks, and chunks. A name and a chunk count is
not a result, and a log that recorded one could not reconstruct a
lost pass.

The finished event carries the exclusions whether or not an arm won,
and `refusal` is null on a winning pass. An over-budget control
refuses after its arm_packed and emits no control_measured, because
the pass refuses before spending the measurement.

Every failure inside the pass prints one more line beside the
`error:` line: `banked: <path>` when the pass had written a record,
and `banked: nothing` when it stopped before its control measured.
An operator on a pod with a deletion deadline reads from that line
alone whether anything survived and where it is.

Exit codes: 1 when the recipe or map is invalid, the model directory
does not exist, `--runtime-build` or `--hardware` is empty,
`--base-logits` or `--eval-text` is not a file or cannot be read,
`--base-logits` holds no bytes, `--eval-text` holds no bytes or
measures fewer than two chunks, the control packs over the weight
budget, `--imatrix` is not a file or holds no bytes, the map prices a
different `model_id` from the recipe, the `--llama-cpp` checkout
misses `convert_hf_to_gguf.py`, `build/bin/llama-quantize` or
`build/bin/llama-perplexity`, either built binary is not executable,
`--out-dir` cannot be created, `--out` or `--runlog` names a
directory, the directory `--out` or `--runlog` sits in does not exist
or refuses a write, `--out` already records a measured pass and
`--overwrite` is absent, the recipe's protections do not resolve against
the map, a group has no row width, or a toolchain stage fails. A pin
that does not resolve declines at exit 0 rather than refusing. 2 when
`--bar` is not stated.
