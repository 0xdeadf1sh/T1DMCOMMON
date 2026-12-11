# The inference contract

*Binds: `T1DMAI` → `T1DMDROID`.*

A hardware- and framework-agnostic account of loading a trained T1DMAI checkpoint
and producing a blood-glucose (BG) forecast — on CPU, GPU, NPU, mobile, or a
non-PyTorch runtime. Verified against `T1DMAI`'s own source: `config.py`,
`model.py`, `utils.py`, `normalization.py`, `inference.py`.

**This is the only copy.** `T1DMAI` produces what is described here and
`T1DMDROID` consumes it; each keeps a stub pointing at this document. Changing
anything below is a shared-contract change — read
`../skills/shared-contract-change` first.

Read `invariants.md` alongside this. The two risk spaces, the quantile levels and
their order, the circadian bins and the five-minute grid are defined there; this
document says how the model uses them.

> [!CAUTION]
> **Research and educational use only.** T1DMAI is trained on synthetic
> simulator data and is **not a medical device**. Its output is a forecast of
> artificial or research signals, **not** clinical guidance. It must not be used
> to make medical, diagnostic, or treatment decisions, to calculate or adjust
> insulin doses, or to manage diabetes in any way. No regulatory clearance.

The model is plain **fp32 PyTorch** — no autocast, no custom CUDA. A non-PyTorch
runtime reimplements only the pre/post-processing: per-channel normalization, the
Kovatchev risk transform, and the quantile assembly. All are pure numeric, and
every constant they need is tabulated in [§11](#11-reference-constants). There is
**no input smoother** in the reference pipeline — the model consumes the raw
signal directly (BG only clamped to `[BG_CLAMP_MIN, BG_CLAMP_MAX]`, the other
channels floored at 0). A consumer may pre-filter its own input
([§7.1](#71-input-filtering-is-the-consumers-choice)).

## Table of contents

- [1. Mental model: three spaces](#1-mental-model-three-spaces)
- [2. Getting a checkpoint](#2-getting-a-checkpoint)
- [3. Architecture](#3-architecture)
- [4. Attention mask](#4-attention-mask)
- [5. The Kovatchev risk transform (physical ↔ risk)](#5-the-kovatchev-risk-transform-physical--risk)
- [6. Normalization (raw ↔ z-score)](#6-normalization-raw--z-score)
- [7. Input construction (the frozen index map)](#7-input-construction-the-frozen-index-map)
- [8. Forward pass and output decode](#8-forward-pass-and-output-decode)
- [9. End-to-end recipe](#9-end-to-end-recipe)
- [10. Minimal PyTorch example](#10-minimal-pytorch-example)
- [11. Reference constants](#11-reference-constants)
- [12. Porting to another runtime](#12-porting-to-another-runtime)

---

## 1. Mental model: three spaces

Every tensor lives in exactly one of three spaces, crossed by exactly two bridge
pairs. Tracking which space a value is in is the single most important thing when
reimplementing inference.

| space | representation |
|---|---|
| **(a) normalized z-space** | model **inputs**: per-channel z-scores. The BG input is `z(f(bg))` — Kovatchev risk **then** z-score. |
| **(b) mg/dL physical** | the anchor, the true forecast in mg/dL, all clinical thresholds, the GUI. |
| **(c) Kovatchev risk** | the BG input *before* its z-score (`f(bg)`), and **all model outputs** (`q_tau`, `median`). |

The two bridges:

- **(a) ↔ (b): `normalize` / `denormalize`** — [§6](#6-normalization-raw--z-score).
- **(b) ↔ (c): `f` / `f_inv`** on the descriptor's own constants — [§5](#5-the-kovatchev-risk-transform-physical--risk).

The model **never sees raw mg/dL** for BG, and it **never emits mg/dL**. Inputs
are risk-then-z; outputs are risk. Your code owns both bridges: build the input by
`f` then z; decode the output by `f_inv`.

---

## 2. Getting a checkpoint

A checkpoint is a `torch.save` pickle:

```python
import torch
ckpt = torch.load("t1dmai.pt", map_location="cpu", weights_only=False)
```

### 2.1 Checkpoint keys

| key | contents | needed for inference? |
|---|---|---|
| `arch_version` | e.g. `'risk-v7'` | provenance |
| `loss_schema` | e.g. `'kendall-pinball-dilate-mse-v7'` | provenance |
| `step` | training step | provenance |
| `model_state_dict` | live weights | base weights |
| `model_ema_state_dict` | EMA shadow weights (same keys) | **use these** |
| `weighting_state_dict` | `{log_sigma_Q, log_sigma_D}` | no (loss only) |
| `muon_optimizer_state_dict`, `adam_optimizer_state_dict` | optimizer state | no (bloat) |
| `training_config` | dict of shape/hparam scalars; `masked_channel_policy` (§7.3) | rebuild the graph |
| `input_layout` | `'curves'` or `'events'` (§6); absent reads as `'curves'` | **yes** |
| `normalization_stats` | `{channel: {mean, std}}` | **yes** |
| `conformal_delta`, `conformal_meta` | optional band recalibration (§8.4) | optional |
| `master_seed`, `loss_history`, `val_history`, `loss_ema`, `best_val_*` | telemetry | no |

Some checkpoints carry a leaner set and may **omit `training_config`**; recover
the architecture dimensions from the state-dict tensor shapes
([§3.1](#31-recovering-dimensions)).

**`arch_version` compatibility.** The descriptor's `arch_version` is provenance,
not a feature switch: nothing in the decode branches on it. A consumer is free to
reject a version it does not know, but that makes the string a hard gate, and
every consumer holding such a gate must be re-pointed in the same change that
moves `T1DMAI/config.py`'s `ARCH_VERSION`. An artifact whose version no shipped
consumer accepts must not be deployed. `T1DMDROID` accepts `risk-v7` only
(`crates/t1dm-core/src/preproc.rs:22`, `testdata/reference_descriptor.json:8`,
the `Inference.kt:74` comment); those three move with `ARCH_VERSION`.

### 2.2 Which weights to run

Validation and every reported metric were produced under the **EMA** weights.
Merge the EMA shadow over the live weights, then load:

```python
sd     = ckpt["model_state_dict"]
ema    = ckpt.get("model_ema_state_dict")
merged = {k: ema.get(k, v) for k, v in sd.items()} if ema else dict(sd)
model.load_state_dict(merged, strict=False)   # strict=False tolerates a time_head mismatch
model.eval()
```

### 2.3 Slimming a shipped checkpoint

For distribution, drop `muon_optimizer_state_dict`, `adam_optimizer_state_dict`,
`weighting_state_dict` and all telemetry; that shrinks the file to roughly the
model size. Keep the EMA weights (or a pre-merged state dict),
`normalization_stats`, and enough of `training_config` (or the shapes) to rebuild
the graph. Keep `time_head.*`, the hour-of-day probe: it never touches the BG
forecast, but the export emits its logits as the `time_logits` output the
descriptor names.

---

## 3. Architecture

`T1DMAI` takes **no constructor arguments**; it reads every dimension from
`config.py` module globals at construction. To rebuild the graph, set those
globals from the checkpoint and instantiate.

### 3.1 Recovering dimensions

| config global | meaning | from `training_config` | from state-dict shape |
|---|---|---|---|
| `D_MODEL` | hidden width | `d_model` | `patch_embed.weight` rows |
| `N_LAYERS` | transformer blocks | `n_layers` | count of `blocks.N.*` |
| `N_HEADS` | attention heads | `n_heads` | `D_MODEL / HEAD_DIM` |
| `HEAD_DIM` | `= D_MODEL // N_HEADS` | derive | `blocks.0.attn.q_norm.weight` length |
| `FFN_DIM` | SwiGLU inner width | `ffn_dim` | `blocks.0.ffn.w1.weight` rows |
| `PATCH_SIZE` | steps per patch = 6 | `patch_size` | `patch_embed.weight` cols `/ 4` |
| `N_INPUT_FEATURES` | 4 (fixed) | — | `PATCH_DIM / PATCH_SIZE` |
| `PATCH_DIM` | `PATCH_SIZE·N_INPUT_FEATURES` = 24 | derive | `patch_embed.weight` cols |
| `PREDICTION_PATCHES` | horizon patches | `prediction_patches` | — |
| `MIN/MAX_CONTEXT_PATCHES` | 168 / 336 | `min/max_context_patches` | — |
| `BG_HEAD_HIDDEN` | head MLP width | — | `bg_head.0.weight` rows |
| `N_SPREADS` | 3 | — | `bg_head.4.weight` rows `= 1 + 2·N_SPREADS` |

A few decode-critical constants are **not** stored anywhere and are fixed released
defaults — reproduce them exactly: `ROPE_BASE = 1000`, RMSNorm `eps = 1e-6`,
`QUANTILE_LEVELS = (.05, .1, .25, .5, .75, .9, .95)`,
`BG_QUANTILE_SPREAD_MIN = 1e-3`, and the Kovatchev constants (§5).

The graph emits `hidden` `(B, T, D_MODEL)`, the final-normed hidden state of every
patch, and the export writes `bg_head`'s weights, then `step_weight`, then the
`spread_growth` table of §8.1, beside the
artifact as the flat fp32 file `head.file` names. A consumer takes the last
`PREDICTION_PATCHES + 1` rows of `hidden` — the last context patch, then the
horizon — as the nodes of [§8.2](#82-the-step-states), applies `step_weight` and
runs the head file's MLP on each step state to reproduce `head_raw`. An adapter may
act on the node states, ahead of `step_weight`; with no adapter the two paths
agree, which is what a consumer checks at load. The `head` block carries the tensor
order, the shapes, a sha256 over the exact bytes, and
`decoder = "learned-step-weights"` — the name of the rule in
[§8.2](#82-the-step-states); a consumer rejects a value it does not implement
rather than assuming this one. A sidecar without the `head` block
decodes `head_raw` alone and needs no decoder name.

`geometry.MAX_CONTEXT_PATCHES` is what the artifact accepts
(`T − PREDICTION_PATCHES`), which a shorter export lowers;
`ARCH_MAX_CONTEXT_PATCHES` is the architecture's own ceiling.

### 3.2 Block structure (pre-norm, 2 residual writes per block)

```
x = patch_embed(patches)                      # Linear(PATCH_DIM -> D_MODEL), has bias
for block in blocks:
    x = x + attn(norm1(x))                    # RMSNorm -> TemporalSelfAttention
    x = x + ffn (norm2(x))                    # RMSNorm -> SwiGLU
x = final_norm(x)                             # RMSNorm
H        = step_states(x, step_weight)        # (B, P, PATCH_SIZE, D_MODEL) — §8.2
head_raw = bg_head(H)                         # (B, P, PATCH_SIZE, 7)
q_tau, median = assemble_quantiles(head_raw, anchor_bg)   # §8
```

- `step_states` reads the window's last `PREDICTION_PATCHES + 1` patches: the
  horizon is always the trailing slice (§4).
- **RMSNorm** (no mean subtraction, no bias): `x / sqrt(mean(x², dim=-1) + eps) *
  weight`, `eps = 1e-6`, learned per-channel `weight` (init 1).

### 3.3 Temporal self-attention (per block)

1. `q, k, v = w_q/w_k/w_v(x)` (no bias), reshaped to `(B, N_HEADS, T, HEAD_DIM)`.
2. **QK-norm**: per-head `RMSNorm(HEAD_DIM)` (`q_norm` / `k_norm`, eps 1e-6) on
   `q` and `k`, **before** RoPE.
3. **RoPE** on `q` and `k` (base 1000; §3.4).
   Position enters through RoPE alone: the block carries no additive distance or
   positional bias.
4. **Mask**: the boolean mask of §4 (`True = attend`), consumed as it stands. A
   `(T, T)` mask broadcasts over batch and head; a per-sample `(B, T, T)` one must
   gain the head axis — `(B, 1, T, T)` — before use, or `B` aligns onto the head
   axis and head *b* reads sample *b*'s mask.
5. `attn = softmax(QKᵀ / sqrt(HEAD_DIM) + mask) @ V`, with `-inf` at the blocked
   positions. In PyTorch this is
   `F.scaled_dot_product_attention(q, k, v, attn_mask=mask)` on the bool mask; the
   `1/sqrt(HEAD_DIM)` scaling is the only thing a reimplementation must reproduce.
6. `out = w_o(concat_heads)`.

A state dict carrying `blocks.*.attn.alibi_slopes` does not load into this graph.

### 3.4 RoPE cache (`build_rope_cache(T, HEAD_DIM, base=1000)`)

```
half     = HEAD_DIM // 2
inv_freq = 1 / (base ** (arange(0, half) / half))     # (half,)
freqs    = outer(arange(T), inv_freq)                 # (T, half)
emb      = concat([freqs, freqs], dim=-1)             # (T, HEAD_DIM)
cos, sin = emb.cos(), emb.sin()
```

Applied per head with the rotate-half convention:

```
x1, x2 = x[..., :half], x[..., half:]
x_rot  = concat([-x2, x1], dim=-1)
out    = x * cos + x_rot * sin
```

Tables depend only on `T` and `HEAD_DIM`, so they are built once per forward and
shared across layers.

### 3.5 SwiGLU FFN

`out = w2( SiLU(w1(x)) ⊙ w3(x) )`, all `bias=False`, where `SiLU(z) = z·σ(z)`.

---

## 4. Attention mask

Every patch of a `T`-patch window is **visible** (its BG is observed), **masked**
(its BG is withheld and the head predicts it) or **padding**. The boolean mask
(`True = attend`) follows that labelling, not a position rule:

```
visible row → visible col    allowed   (bidirectional among evidence)
visible row → masked  col    BLOCKED   (evidence never reads a prediction)
masked  row → any real col   allowed   (a prediction reads everything)
pad row / pad col            blocked, except the diagonal
```

Build it from a `(B, T)` visible bool and a `(B, T)` padding bool, in four lines,
all four load-bearing:

```python
vis    = visible & ~is_pad
masked = ~visible & ~is_pad
attn   = vis[:, None, :] | masked[:, :, None]
attn  &= ~is_pad[:, None, :]    # nothing reads a pad column
attn  &= ~is_pad[:, :, None]    # a pad row reads nothing but itself
attn[:, diag, diag] = True      # no all-False row, which would NaN the softmax
```

The mask goes to attention as bool (§3.3); nothing additive is materialized, and
nothing is memoized — the gaps vary per sample and no cheap key identifies the
masked set.

The masked set is the **horizon** — the window's last `P = PREDICTION_PATCHES`
patches, always — plus any context **gap** (§7.3). The horizon patches are decoded
**jointly** in one forward pass, with no causal triangulation among them, and
future leak is prevented solely by the blocked visible→masked direction. A gap is
blocked from visible rows the same way and has no head row. The model accepts any `n_ctx` in
`[MIN_CONTEXT_PATCHES, MAX_CONTEXT_PATCHES]` = `[48, 336]` patches (24–168 h).

`create_attention_mask(n_ctx, P)` builds the gap-free case: `n_ctx` visible
patches, then the horizon, as a `(T, T)` mask.

---

## 5. The Kovatchev risk transform (physical ↔ risk)

The symmetrizing transform whose risk-distance equates the clinical danger of a
low and a high excursion. It is the (b) ↔ (c) bridge.

```
f(g)     = SCALE · ( ln(g)^POWER − OFFSET )                         # mg/dL -> risk
f_inv(r) = exp( ( r/SCALE + OFFSET )^(1/POWER) )                    # risk  -> mg/dL
```

### 5.1 Which parameterization, and where it comes from

Two Kovatchev parameterizations coexist across the suite — a **model** space and a
**clinical** space — defined once, in `invariants.md` §4. Read it before touching
either. Everything on the model path uses the model space; the clinical space
never decodes a forecast.

The model constants are **a property of the checkpoint**, not of the domain, and
travel in the exported descriptor's `kovatchev` block: `SCALE`, `POWER`, `OFFSET`,
`BG_CLAMP_MIN`, `BG_CLAMP_MAX`. Every (b)↔(c) crossing on the model path reads them
from there — the BG input transform, the masked-patch anchors, and decoding
`q_tau`/`median` back to mg/dL.

A checkpoint re-anchored to a different physical BG range ships different
constants, and decoding one against the other fails silently: the output stays
finite and plausible while being wrong by tens of mg/dL. `arch_version = risk-v7`
is anchored on `[40, 400]` — `f(40) = −√10`, `f(400) = +√10` — while its clamp
`[BG_CLAMP_MIN, BG_CLAMP_MAX]` runs lower at the floor; the anchors are not the
clamp, and the acting pair is whatever the descriptor carries.
Against the superseded `risk-v2` constants a true 55 mg/dL decodes as 32 and a
true 300 as 394.

A descriptor carrying no `kovatchev` block is **rejected** rather than defaulted:
there is no safe constant to fall back to.

### 5.2 Clamp guards

Reproduce these to match the model at extremes. `BG_CLAMP_MIN`/`BG_CLAMP_MAX`
below mean *the acting parameterization's* bounds.

- The block is rejected unless `BG_CLAMP_MIN >= 1`: below it `ln` at the low rail
  is negative and `ln(g)^POWER` is NaN for a fractional `POWER`. At exactly 1 the
  round trip is total — `ln 1 = 0`, `0^(1/POWER) = 0`, `exp 0 = 1`.
- `f_inv`: first replace non-finite risk inputs (NaN/−inf → `f(BG_CLAMP_MIN)`,
  +inf → `f(BG_CLAMP_MAX)`), then **clamp the risk input** to
  `[f(BG_CLAMP_MIN), f(BG_CLAMP_MAX)]` (this keeps the base `r/SCALE + OFFSET ≥ 0`
  — no complex/NaN — and prevents fp32 `exp` overflow), compute `f_inv`, then
  **clamp the output** to `[BG_CLAMP_MIN, BG_CLAMP_MAX]` mg/dL.
- `f` on BG is applied inside `normalize` on physically-clamped mg/dL, so it is
  always well-defined.

The physical bounds are plain numbers travelling in the descriptor — inference
needs no simulator. They also set the rails `forecast_degeneracy_check` tests a
pinned-flat median against, which is why that check takes the descriptor: given
the wrong range it cannot fire at all.

---

## 6. Normalization (raw ↔ z-score)

A checkpoint is trained on one of two **input layouts** and accepts only that one:
`curves` (this section's channels, the default) or `events`
([§6.1](#61-the-events-layout)). The exported descriptor names it in its `inputs`
block:

```json
"inputs": {
  "layout": "curves" | "events",
  "masked_channel_policy": "announced" | "blind",
  "channels": [{"name": "bg_absolute", "transform": "kovatchev"},
               {"name": "carb_intake", "transform": "log1p"}, ...,
               {"name": "carb_gi", "transform": "log_ratio", "ref": 50.0}, ...]
}
```

`channels` lists the normalized channels in feature order; the `bg_masked` bit
follows them. `normalization_stats` keys exactly these names. A descriptor with no
`inputs` block predates it and is `curves` / `announced`.

Three normalized channels under `curves`, fixed order — the index **is** the model
input-feature index:

```
CHANNEL_NAMES = ['bg_absolute', 'carb_intake', 'insulin_combined']
                #  feat 0        feat 1         feat 2
```

Membership sets: `RISK_SPACE_CHANNELS = {'bg_absolute'}`,
`SPARSE_LOG1P_CHANNELS = {'carb_intake', 'insulin_combined'}`.

Input feat 3 (`bg_masked`, §7.3) is a bit, not a signal: no entry here, no
statistics, no encoding.

**Units.** BG in mg/dL; carb in **grams per 5-min step**; insulin in **units per
5-min step**, with basal and bolus already **summed** into the single channel. One
timestep = 5 min; one patch = 6 steps = 30 min.

Both are curves in the sense `invariants.md` §5 fixes: carbohydrate is the
appearance rate, insulin the PK action rate, neither the eating or injection
instant. What each curve **sums to** is the **patient's own record** — the grams
they guessed and the dose they injected — never a corrected total and never the
delivered amount. The training corpus is built to the same rule (`cache.md` §4),
so a curve summing to true grams or to delivered units, and a spike at the
logging step, are each a channel the model never saw.
Exercise is not a model input: `T1DMDROID` records it,
`invariants.md` §3 and §5 fix its unit and its curve, and no model consumes it.

**normalize (raw → z):**

```
bg  (risk) :  z = ( f(clamp(x, BG_CLAMP_MIN, BG_CLAMP_MAX)) − mean_bg ) / (std_bg + 1e-8)
carb/ins   :  z = ( log1p(max(x, 0))     − mean_c  ) / (std_c  + 1e-8)
```

**denormalize (z → raw):**

```
bg  (risk) :  x = f_inv( z·(std_bg + 1e-8) + mean_bg )
carb/ins   :  x = max( expm1( z·(std_c + 1e-8) + mean_c ), 0 )
```

`log1p(x) = ln(1+x)`, `expm1(x) = eˣ − 1`. The `std + 1e-8` floor and the
`max(·, 0)` on the sparse inverse are load-bearing.

**Stats structure** (`ckpt['normalization_stats']`, mirrored on disk as
`normalization_stats.json`):

```json
{ "bg_absolute":      {"mean": <risk-space>,  "std": <risk-space>},
  "carb_intake":      {"mean": <log1p-space>, "std": <log1p-space>},
  "insulin_combined": {"mean": <log1p-space>, "std": <log1p-space>} }
```

The BG mean/std live in **risk space** (fit on `f(bg)`); the other two in log1p
space. All three keys are required, each with `std > 0`. Prefer the checkpoint's
embedded stats — they are exactly what the model was trained with.

### 6.1 The events layout

Nine normalized channels: `bg_absolute`, then each dose at its **onset step** only
(`T1DMSIM/simulator.EVENT_CHANNELS`, this order):

| channel | raw value on a dosed step | transform |
|---|---|---|
| `carb_g` | grams | `log1p` |
| `carb_gi` | glycaemic index | `log_ratio`, ref 50 |
| `bolus_u` | units | `log1p` |
| `bolus_peak_min` | minutes to peak action | `log_ratio`, ref 60 |
| `bolus_dur_h` | hours of action | `log_ratio`, ref 5 |
| `basal_u` | units | `log1p` |
| `basal_peak_min` | minutes to peak action | `log_ratio`, ref 60 |
| `basal_dur_h` | hours of action | `log_ratio`, ref 5 |

`log_ratio` is `ln(max(x, 1e-6) / ref)` where `x > 0`, else `0`; its stats are
fixed at mean 0, std 1 and it has **no inverse** (no dose and a dose at `ref` both
map to 0). Every non-dosed step is 0 raw. `N_INPUT_FEATURES = 10`, `PATCH_DIM = 60`,
`bg_masked` at feat 9.

**From a logged dose** — the rule the phone corpus was converted under
(`T1DMAI/t1dmdroid_converter.py`), which a consumer must reproduce:

- **Onset.** `round((ts − grid_start) / 5 min)`; a dose whose onset falls outside the
  window is absent, whatever its action tail. Doses sharing a step sum; their
  descriptors are dose-weighted means.
- **Meal.** Its stored GI, or 50 where none is stored (a multi-food meal).
- **Insulin**, first match wins: a stored per-step curve → peak at its first
  maximum (`argmax · 5` min), duration its length; a basal → the Bateman peak
  `60 · ln(ka/ke) / (ka − ke)` min (glargine U100 `ka`/`ke` where unstored) and the
  stored duration; a bolus with stored gamma `k`, `θ` → `(k − 1) · θ` min and the
  stored duration; otherwise aspart's dose-scaled gamma (`bolus_pk_for_dose`).
- **Logged doses only.** A basal schedule produces no event; only a logged
  injection does.

---

## 7. Input construction (the frozen index map)

Per timestep the features are
`[bg_absolute, carbs, insulin, bg_masked]` (`N_INPUT_FEATURES = 4`):
feats 0–2 are §6's normalized channels in that order, feat 3 the per-patch mask
bit (§7.3). The output-channel → input-feature map is
`CHANNEL_TO_FEAT = {0: 1, 1: 2}` (carb-channel 0 → feat 1, insulin-channel 1 →
feat 2). BG (feat 0) is never overrideable. Under `events` the same rule holds
over §6.1's channels: feats 0–8, the bit at feat 9, `N_INPUT_FEATURES = 10`. The
figures below are the `curves` ones.

**Patch flatten order is step-major:** `(PATCH_SIZE, N_INPUT_FEATURES) →
PATCH_DIM` via a C-contiguous reshape:

```
flat_index = t · N_INPUT_FEATURES + feat        # t in [0, 6), feat in [0, 4)
PATCH_DIM  = PATCH_SIZE · N_INPUT_FEATURES = 6 · 4 = 24
```

### 7.1 Input filtering is the consumer's choice

The reference pipeline applies **no smoother**. Inputs, forecast target, loss and
metrics all live in one raw post-noise space: the same raw BG is the model input,
the forecast target and the anchor. BG is clamped to the descriptor's
`[BG_CLAMP_MIN, BG_CLAMP_MAX]`; carb and insulin are floored at `0` (the `log1p`
transform does this in `normalize`).

A consumer may denoise its own BG channel before normalization — a live CGM feed
is noisier than the simulator's — but that is an application decision outside this
contract, and one that moves the anchor with it. Any filter must be **strictly
causal**: reading `x[> t]` to estimate `x[t]` leaks the future into a forecast and
invalidates every metric measured against it. A consumer that filters documents
its own window and taps, in its own repository.

### 7.2 Building the context tensor

`context` has shape `(n_ctx, PATCH_SIZE, N_INPUT_FEATURES)`, already normalized.
From a raw history:

1. Take the trailing raw per-step series for BG (mg/dL), carb (g/step) and insulin
   (U/step, basal + bolus summed), length `n_ctx · PATCH_SIZE`, with
   `n_ctx ∈ [168, 336]`.
2. Clamp BG to `[BG_CLAMP_MIN, BG_CLAMP_MAX]`; floor carb and insulin at 0.
   Optionally pre-filter BG (§7.1); the reference applies no filter.
3. `normalize` each channel (BG via risk-z, the other two via log1p-z).
4. Reshape to `(n_ctx, 6, 4)`: the three normalized channels in feats 0–2, feat 3
   written by §7.3.

### 7.3 Masked patches

A masked patch withholds its BG and announces that it did:

- **feat 0 (BG): 0** — it is what the model predicts.
- **feat 3 (`bg_masked`): 1** in all `PATCH_SIZE` step-major columns of that
  patch, `0` on every visible patch. The bit is per patch, and `z = 0` in a
  masked BG slot is an ordinary reading rather than a sentinel:
  the masked set is announced, never inferred.
- **feats 1–2 (carb / insulin): the announced plan.** A gap keeps its logged
  values. A future patch takes the no-event baseline `normalize(0)`
  per channel. A literal `z = 0` routes through the sparse `log1p` inverse and
  announces a phantom dose — `expm1` of the channel's fitted mean, not the mean
  itself. Overwrite these slots with **announced** future doses (normalized) to
  condition the forecast; never write into them anything the patient did not
  announce.
- **Under `masked_channel_policy: blind`** every dose feat of every **horizon**
  patch is `normalize(0)`, and nothing is announced. A gap keeps its logged doses
  under both policies: they are past, not announced. The model was trained never
  to read a dose in a horizon patch, so a future dose reaches a forecast only once
  it lies in context: within one forward, every candidate dose draws the same fan.

The `P = PREDICTION_PATCHES` horizon patches carry no observed BG, so all of them
are masked. A context patch with no CGM reading is a **gap**, masked the same way.
The last context patch is never a gap: it carries the anchor (§7.4).

### 7.4 The anchor

`model.forward` requires a `(B,)` mg/dL anchor, one per window: the last step of
the last context patch, read back from the context:

```
anchor = f_inv( context[n_ctx−1, S−1, 0] · (std_bg + 1e-8) + mean_bg )  # clamp to the physical range
```

Reading a gap cell yields a plausible anchor rather than an error, since its feat 0
is a legal-looking `z`; `inference.predict` asserts the last context patch is not
flagged `bg_masked`. The forward asserts `anchor_bg ≥ BG_CLAMP_MIN − 1e-3` (a units
tripwire that catches a z-scored value routed in by mistake) and forms the risk
anchor `f(anchor_bg)` internally.

---

## 8. Forward pass and output decode

**Signature** (frozen):
`forward(patches, attn_mask, anchor_bg, return_time=False) -> (q_tau, median)`.

- `patches`: `(B, T, PATCH_DIM)`, `T ≤ MAX_SEQ_LEN` — a batch is left-padded to
  its own longest window, so `T` varies and is never fixed at `MAX_SEQ_LEN`;
  `attn_mask`: `(T, T)` or `(B, T, T)` bool (`True = attend`); `anchor_bg`:
  `(B,)` mg/dL (§7.4).
- `q_tau`: `(B, P, PATCH_SIZE, 7)` in **risk space**, ascending τ.
- `median`: `(B, P, PATCH_SIZE)` in risk space (`== q_tau[..., 3]`).
- `return_time=True` additionally returns the diagnostic hour-of-day probe logits,
  one row per horizon patch; they never affect `q_tau`/`median`.

Row `p` of every output is horizon patch `p`, the window's last `P` patches in
order.

`QUANTILE_LEVELS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)`, median column
index `3`.

### 8.1 `assemble_quantiles(head_raw, anchor_bg, carry_spread=0.0, *, tie_beta, growth)`

`head_raw` is `(B, P, S, 7)`: column 0 = median delta; columns 1..3 = the τ>.5
spreads (nearest→far, .75/.9/.95); columns 4..6 = the τ<.5 spreads (nearest→far,
.25/.1/.05).

The median is pointwise per `(patch, step)`. The spreads are tied to the horizon:
each level's spread is its mean over all `P·S` steps, shaped per step by a learned
growth table `g` and scaled by the median's own excursion from the anchor.

**Growth.** `g` is `(P·S) × 6`: rows in horizon order, row `p·S + s` for step `s`
of horizon patch `p`; columns in `head_raw[..., 1:]`'s layout,
`[.75 .9 .95 | .25 .1 .05]`. Every entry is positive and every column averages 1
over the horizon, so the horizon mean keeps its meaning. The table is one per
checkpoint, the same for every window: it carries how each level's width grows
with distance from the forecast origin, which a window's own six means cannot.

The head file ships `g` as its last tensor, `spread_growth`, after `step_weight`,
already normalized; a consumer multiplies by it and derives nothing. How training
parameterizes it is `T1DMAI`'s own.

`tie_beta` is the descriptor's `constants.SPREAD_TIE_BETA`, the checkpoint's
`spread_tie_beta` buffer. `constants.SPREAD_GROWTH` is `"learned-step-table"`. A
descriptor without either, or a head file without `spread_growth`, is refused, and
the exporter refuses a checkpoint without either: no other fan decodes.

```
anchor = f( clamp(anchor_bg, BG_CLAMP_MIN, BG_CLAMP_MAX) )  # (B,), risk; flat over P, S
delta  = head_raw[..., 0]                                   # (B, P, S)

# --- median ---
m = anchor[:, None, None] + delta                           # (B, P, S)

# --- spreads ---
raw    = softplus(head_raw[..., 1:]) + 1e-3              # strict positive floor
mean   = raw.mean(dim=(1, 2))                            # (B, 6): over the horizon's P·S steps
g      = spread_growth.reshape(P, S, 6)                  # the head file's table, column mean 1
spread = mean[:, None, None, :] * g * (1 + tie_beta·|delta|)[..., None]     # (B, P, S, 6)
d_up   = spread[..., :3]                                 # .75/.9/.95
d_dn   = spread[..., 3:]                                 # .25/.1/.05
c_up   = carry_spread[..., :3]                           # .75/.9/.95
c_dn   = carry_spread[..., 3:]                           # .25/.1/.05
up = m[..., None] + hypot(c_up, cumsum(d_up, dim=-1))     # ascending
dn = m[..., None] − hypot(c_dn, cumsum(d_dn, dim=-1))     # descending in value
q_tau = concat([ flip(dn, -1), m[..., None], up ], dim=-1)   # (B, P, S, 7) ascending τ
```

The median is the window's anchor plus the head's per-step delta. At
initialization (`delta ≈ 0`) it is `≈ anchor`, a flat persistence forecast. Its
smoothness comes from the step states the head reads, not from this assembly
([§8.2](#82-the-step-states)). The `cumsum` of strictly-positive spreads
guarantees a monotone ascending fan around the median.

The band's time profile is the median's shape on the growth table: where the
median dives, every edge dives with it and widens by `tie_beta·|delta|`. In training `delta` enters the scale
detached, so the pinball loss cannot bend the median through the band.

`carry_spread` is **per level**, in `head_raw[..., 1:]`'s own layout —
`[.75 .9 .95 | .25 .1 .05]`, six risk-space offsets — and defaults to `0` (only
rolling inflation uses a non-zero value, §9). A scalar broadcasts to all six and is
a defect anywhere the six differ: it re-seeds every level from the outermost one's
accumulation, and the fan stops being a fan.

The carry composes with the horizon's own spread **in quadrature**, not by addition:
the two are increments of different rolls, and independent increments add
variances. Addition is the perfectly-correlated bound, and over four rolls it is
twice as wide as it should be. `hypot(0, x) = x`, so a zero carry is the identity
and every non-rolling caller is bit-unaffected.

### 8.2 The step states

The head runs on one `D_MODEL` state per 5-minute step, mapped from the trunk's
patch states by a learned matrix. `step_states(x, step_weight)` returns
`(B, P, S, D_MODEL)` from the final-normed `x` `(B, T, D_MODEL)`.

**Nodes.** The `P + 1` nodes are the last context patch (node `0`), then the `P`
horizon patches (nodes `1..P`) in order: `N = x[:, T−P−1:]`.

**The map.** `step_weight` is a free `(P·S) × (P+1)` parameter — rows in
patch-major step order (`row = (i−1)·S + j` for step `j` of horizon patch `i`),
columns the nodes ascending — and the step states are `H = step_weight · N`. It is
trained, stored in the checkpoint and shipped in the head file (§3.1). Nothing
recomputes it.

**Initialization.** Training starts `step_weight` at the uniform cubic B-spline
over the nodes. Every node sits at its patch centre. Step `j` (`0..S-1`) of horizon
patch `i` (`1..P`) sits at

```
c = i + (j − (S−1)/2) / S          # node units; S = PATCH_SIZE
```

and, with `k = floor(c)` and `u = c − k`,

```
w(u) = ( (1−u)³/6, (3u³ − 6u² + 4)/6, (−3u³ + 3u² + 3u + 1)/6, u³/6 )
h(c) = Σ_{o = −1..2}  w_o(u) · N[ clamp(k + o, 0, P) ]
```

The clamp at `P` repeats the last horizon node. The initial rows sum to 1; training
does not hold them there. `utils.step_weight_departure` reports how far a trained
matrix has moved from the initial one.

### 8.3 Decoding to mg/dL

Inference owns the risk → mg/dL inverse:

```
median_bg = f_inv(median).flatten()      # (P·S,) mg/dL — the headline forecast
bands     = f_inv(q_tau)                  # (P, S, 7) mg/dL band edges
```

At the 2 h default, `P·S = 4 · 6 = 24` steps = 2 h at 5-min cadence. Both are
clamped into `[BG_CLAMP_MIN, BG_CLAMP_MAX]` by `f_inv`.

### 8.4 Conformal recalibration

A band correction `delta` is additive mg/dL per `(step, τ)`, applied downstream of
`f_inv`. It may be carried by the checkpoint (`ckpt['conformal_delta']`) or fitted
by the consumer; the same rules govern it either way.

**The apply.** `apply_quantile_conformal(bands, delta, median_idx=3)` takes one
**two-dimensional** delta, shaped like the fan's own trailing `(step, τ)` axes —
`(P·S, 7)` over a flattened horizon — adds it, and re-enforces three invariants:
the **median is held fixed** (`delta[..., 3] = 0`), the **fan stays monotone** (no
crossing), and an **all-zero delta is the identity**. The point forecast is
untouched. Skipping the apply is bit-identical to the raw bands. A delta of any
other rank is rejected, never broadcast.

**The fit.** Split conformal on a held-out calibration set of matured
`(forecast, realized)` pairs. Per `(step, τ)` the residuals are
`realized − band[step, τ]`; `delta[step, τ]` is the empirical `τ`-quantile of those
residuals, taken as the **side-aware** 1-indexed order statistic over the `n`
sorted residuals:

```
idx(n, τ) = floor((n+1)·τ)   for τ < 0.5      # a LOWER edge
            ceil((n+1)·τ)    for τ > 0.5      # an UPPER edge
```

clamped into `[1, n]`; the median column is skipped. The two sides round opposite
ways: `ceil` on a lower edge sits that edge one order statistic too high and lets
realized BG escape below it more often than the nominal rate — anti-conservative on
exactly the hypo edge, and worst at small `n`. Below the `n` at which every level
resolves without clamping (**19** for the seven levels of `invariants.md` §6) the
extreme levels' offsets are simply the minimum and the maximum of the residual
sample, and the coverage they claim is arithmetic that never ran.

**The region bins.** A fit is either **marginal** — one delta over the whole
calibration set — or **region-binned** (Mondrian): the same fit run once per bin on
that bin's own rows, stacked to `(n_bins, P·S, 7)`. The region is a property of the
whole window, read off where its forecast is heading: the mean of the median line
over the final patch of the horizon. An apply holds the median fixed, so a window's
region is the same before and after correction. The one edge is at 110 mg/dL,
inside the euglycaemic band; an edge at a clinical threshold would split the windows
that decide an alarm across two separately fitted corrections. A bin holding fewer
than **39** calibration windows — the `n` below which its own τ.05 offset is the
calibration-sample minimum — takes the marginal delta instead. A stack travels with
a meta carrying `layout`, `region_edges`, `region_variable` and the per-bin fallback
record; without them a consumer cannot reconstruct the bin.

**Applying a stack.** Group the windows by bin and call the apply once per group
with that bin's `(P·S, 7)` slice. A per-window delta is never gathered.

Validity rests on **exchangeability** between the calibration set and the forecasts
the delta is later applied to. Two consequences are not optional: the split is
**chronological** (older fitted on, newer held out and scored), and the held-out
τ.05–.95 coverage is **reported beside the mean band width**, per `invariants.md`
§6.2 — a band widened until it swallows every truth covers perfectly and forecasts
nothing.

**Where each fit lives.** A checkpoint-carried delta is fit on the **simulator**
distribution; for real-world CGM it must be re-fit per cohort or omitted, and the
export path ships none. Off device, `T1DMAI/conformal.py` fits and applies one
delta and `T1DMAI/mondrian.py` bins it into a stack. On device, `T1DMDROID` fits a
**marginal** per-patient delta from forecasts replayed over the patient's own recent history — one
`(step, τ)` correction, no region axis — and applies it only to fans that are
drawn: its own, and the forecast record it pushes to peripherals (`link.md` §5.5,
flagged `CALIBRATED`). The raw fan is what the alarm engine, the dose calculator,
the accuracy suite and the `prediction` table all carry. Both implementations are bound by the
order-statistic rule above, and because both publish τ.05–.95 coverage under one
name, neither may change it alone.

The delta *corrects* a fan the model already emitted. It is fitted after the
model, stored apart from it, and skippable, so a raw and a calibrated fan both
exist and only the raw one may be classified on or stored. It may never move a
median.

---

## 9. End-to-end recipe

**Single window** (≤ `PREDICTION_HORIZON_HOURS`, default 2 h):

1. Gather the trailing raw history: BG (mg/dL), carb (g/step), insulin (U/step,
   basal + bolus summed), length `n_ctx · 6`, `n_ctx ∈ [168, 336]`.
2. Clamp BG to `[BG_CLAMP_MIN, BG_CLAMP_MAX]`; floor carb and insulin at 0 (no
   filtering — `normalize` floors the sparse channels through `log1p`).
3. `normalize` each channel → `context (n_ctx, 6, 4)`, feat 3 written in step 4.
4. Build `patches (T, 24)`: context reshaped step-major, then `P` horizon patches
   with BG = 0 and carb/insulin at `normalize(0)` **or** announced. On every
   horizon patch and every gap zero feat 0 and set feat 3 (§7.3).
5. Build `attn_mask` from the visible/masked labelling (§4).
6. `anchor_bg`: the last context BG cell in mg/dL (§7.4).
7. `q_tau, median = model(patches[None], attn_mask, anchor_bg[None])`.
8. `median_bg = f_inv(median)` (mg/dL); `bands = f_inv(q_tau)`; optionally
   conformal-recalibrate `bands` (§8.4).

**Autoregressive rolling** (horizons beyond one window): repeat the window; each
roll —

1. Run steps 4–8 → a risk-space `median`.
2. Re-feed: `median → f_inv → mg/dL → normalize → BG feat-0 slot` of the new
   context patches, clearing feat 3 — those patches are visible now. Carb and
   insulin come from the caller's announced schedule for that roll, else the
   `normalize(0)` no-event baseline.
3. Slide the context forward, dropping the oldest patches once it exceeds
   `MAX_CONTEXT_PATCHES`. BG anchors at the last forecast BG carried across rolls.
4. To keep the band fan from resetting at each roll seam, carry the terminal-step
   spread forward via `assemble_quantiles`'s `carry_spread`, **per level**:

   ```
   c_up[k] = q_tau[−1, −1, 3 + 1 + k] − m[−1, −1]      k = 0,1,2 → .75/.9/.95
   c_dn[k] = m[−1, −1] − q_tau[−1, −1, 3 − 1 − k]      k = 0,1,2 → .25/.1/.05
   ```

   read off the fan the roll just produced — which already carries the incoming
   `c`, so each roll folds in the model's own terminal spread and no more. Every
   level resumes at the width it reached; the median is untouched.

The shipped `inference.predict` and `inference.predict_rolling` implement both
recipes; `predict_what_if` is `predict` with `overrides`.

---

## 10. Minimal PyTorch example

```python
import numpy as np, torch
from model import T1DMAI
from inference import predict
from normalization import normalize, CHANNEL_NAMES
from config import MIN_CONTEXT_PATCHES, PATCH_SIZE, N_INPUT_FEATURES

# 1. Load a checkpoint and its embedded stats.
ckpt   = torch.load("t1dmai.pt", map_location="cpu", weights_only=False)
stats  = ckpt["normalization_stats"]
model  = T1DMAI()                                   # dims read from config.py
sd, ema = ckpt["model_state_dict"], ckpt.get("model_ema_state_dict")
merged = {k: ema.get(k, v) for k, v in sd.items()} if ema else dict(sd)
model.load_state_dict(merged, strict=False)
model.eval()

# 2. Build a normalized context from a raw history.
n_ctx = MIN_CONTEXT_PATCHES
n_ch  = len(CHANNEL_NAMES)                          # 3 normalized channels
raw   = np.zeros((n_ctx * PATCH_SIZE, n_ch), dtype=np.float32)
raw[:, 0] = 120.0        # BG mg/dL   (raw; clamp a real stream to the physical range)
raw[:, 1] = 0.0          # carb g/step
raw[:, 2] = 0.02         # insulin U/step (basal)
ctx_norm = normalize(raw, stats)                    # (n_ctx*6, 3) normalized
context  = torch.zeros(n_ctx, PATCH_SIZE, N_INPUT_FEATURES)
context[..., :n_ch] = torch.from_numpy(
    ctx_norm.reshape(n_ctx, PATCH_SIZE, n_ch))      # feat 3 stays 0: predict() writes it

# 3. Forecast. predict() handles the mask, the anchor, and f_inv.
with torch.no_grad():
    out = predict(model, context, normalization_stats=stats)

median_bg = out["median_bg"]    # (P*PATCH_SIZE,) mg/dL headline, P horizon patches
bands     = out["bands"]        # (P, PATCH_SIZE, 7) mg/dL fan
```

To announce future doses, pass
`overrides={0: carb_norm, 1: insulin_norm}` (each
`(PREDICTION_PATCHES, PATCH_SIZE)` **normalized**) to `predict`. For horizons past 2 h use
`inference.predict_rolling(...)`.

---

## 11. Reference constants

Everything a from-scratch reimplementation needs (none require the simulator):

| constant | value |
|---|---|
| Kovatchev `SCALE / POWER / OFFSET` | **descriptor-carried** (§5.1); `risk-v5` onward specifies `2.2211457449985317 / 1.084 / 5.540076976170212` |
| `BG_CLAMP_MIN / MAX` | **descriptor-carried**; `1.0 / 400.0` from `risk-v5` on |
| risk clamp `[f(min), f(max)]` | derived from the two bounds; `[−12.3053, +3.1623]` from `risk-v5` on — asymmetric, since the transform's anchors (`f(40) = −√10`, `f(400) = +√10`) are not the clamp |
| the clinical scale | **not here** — `invariants.md` §4. It never decodes a forecast. |
| `PATCH_SIZE` | `6` (5-min steps; one patch = 30 min) |
| `N_INPUT_FEATURES` / `PATCH_DIM` | `4` / `24` |
| feature order | `[bg_absolute, carb, insulin, bg_masked]` |
| `CHANNEL_TO_FEAT` | `{0: 1, 1: 2}` |
| patch flatten | step-major: `flat = t·4 + feat` |
| `PREDICTION_PATCHES` / output steps | `4` / `24` (2 h) at the default horizon |
| `MIN / MAX_CONTEXT_PATCHES` | `48 / 336` (24–168 h) |
| `QUANTILE_LEVELS` | `(.05, .1, .25, .5, .75, .9, .95)`; median idx `3` |
| `N_SPREADS` / `N_QUANTILES` | `3` / `7` |
| `BG_QUANTILE_SPREAD_MIN` | `1e-3` |
| `SPREAD_TIE_BETA` | **descriptor-carried** (`constants`), from the checkpoint's `spread_tie_beta` buffer (§8.1) |
| `SPREAD_GROWTH` | `"learned-step-table"`, **descriptor-carried** (`constants`); required (§8.1) |
| `spread_growth` | **checkpoint-carried**, shipped in the head file as the `(P·S) × 6` table (§8.1) |
| `step_weight` | **checkpoint-carried**, shipped in the head file (§8.2) |
| `ROPE_BASE` | `1000` |
| RMSNorm `eps` | `1e-6` |
| normalize `std` floor | `1e-8` |
| input filter | none in the reference (raw signal; BG clamped to the descriptor's physical range, carb/insulin floored at 0); a consumer's own filter must be strictly causal (§7.1) |
| position encoding | RoPE only; no additive distance bias |
| SDPA scaling | `1/sqrt(HEAD_DIM)` |

The per-channel `mean` / `std` come from `ckpt['normalization_stats']` (BG in risk
space, carb/insulin in log1p space).

---

## 12. Porting to another runtime

- **The graph is plain fp32 PyTorch** — `model.eval()` + `torch.no_grad()`, no
  autocast anywhere. Once the dimensions are fixed the graph is static and
  **traceable / ONNX-exportable**.
- The only non-elementwise/matmul op is `F.scaled_dot_product_attention` with a
  bool mask. Export with a math-fallback SDPA, or hand-roll
  `softmax(QKᵀ/sqrt(HEAD_DIM) + mask) @ V` with `-inf` at the blocked positions.
  RoPE, RMSNorm and SwiGLU are all elementwise or matmul.
- **What a non-PyTorch runtime reimplements outside the exported graph** (all pure
  numeric): per-channel `normalize` / `denormalize`; `kovatchev_f` /
  `kovatchev_f_inv` with their clamp guards; the anchor; the step-major
  patch flatten; the masked-patch fill (feat 0 zeroed, feat 3 set, the maskable
  feats at `normalize(0)` or the announced plan); the bool attention mask; the
  `step_weight` map (§8.2) and the head MLP over its output;
  `assemble_quantiles` (softplus, horizon mean, growth table, median-scaled tie,
  cumsum); and the
  optional conformal apply.
- **Watch the `bg_masked` bit.** Nothing else writes feat 3, so a builder that
  forgets it announces every masked patch as an observation, with every shape still
  matching and every fan still monotone.
- **Keep the decode constants exact.** `ROPE_BASE` and the quantile floor are not
  stored in the checkpoint; a released model is locked to the values in §11.
