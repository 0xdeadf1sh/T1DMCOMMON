# T1DMAI — working knowledge

Trains the forecasting transformer on `T1DMSIM`'s synthetic traces and exports
the ExecuTorch artifact plus the descriptor `Polyphemus` loads. Python. MIT.

Passive tooling — run by hand when a new model is wanted.

## The risk-v7 architecture

What `ARCH_VERSION = 'risk-v7'` carries that matters across the suite:

**No input or target smoothing.** The causal Savitzky-Golay smoother was deleted.
Inputs, the forecast target and the anchor are the raw post-noise simulator
signals, glucose clamped to `[1, 400]` and carbohydrate/insulin floored at zero.
`scipy` is not a dependency.

**Kovatchev re-anchored to `[40, 400]`** — `../SPEC/invariants.md` §4 for the
constants, the two-space rule, and why the anchors are not the clamp. The
euglycaemic zero-risk centre sits near 128 mg/dL rather than 112.5.

**Position comes from RoPE alone.** No additive per-head distance bias and no
`alibi_slopes` tensor. QK-norm on Q and K stays.

**No model input carries exercise.** Neither layout has the channel, no
production, normalisation, export, GUI or metric path reads it, and the exported
descriptor's statistics key exactly its `inputs.channels`.
`../SPEC/inference.md` §6 fixes that input and what carbohydrate and insulin
mean in it; `../SPEC/invariants.md` §3 and §5 keep the unit and the disposal
curve for `Polyphemus`'s record alone.

**The model forecasts, and nothing else.** The horizon is the window's last
`PREDICTION_PATCHES` patches. A `bg_masked` bit announces it, and any context gap,
rather than leaving either inferable from position; a gap has no head row. The
anchor is one value per window, the last step of the last context patch.
`../SPEC/inference.md` holds the feature map, the patch geometry, the forward
signature and the head's row layout.

**The glucose head decodes a continuous step state.** Its nodes are the last
context patch and the horizon patches. A learned `step_weight` matrix, started at
a uniform cubic B-spline over the patch centres, gives every 5-minute step its own
`D_MODEL` vector, and one shared 3-layer MLP maps that vector to the median delta
and the six spreads; the median is the anchor plus the delta. The head takes no
position input. `step_weight` is stored in the checkpoint and shipped in the head
file. The DILATE shape/time term of the loss is unchanged. `../SPEC/inference.md`
§8.2 carries the nodes, the map and its initialization.

**Configured capacity** — `D_MODEL` 16, `N_LAYERS` 16, `N_HEADS` 1, set through
`resize_model.py`. Context window `[48, 336]` patches (24–168 h); see
`../SPEC/inference.md`.

The clinical LBGI/HBGI indices in `T1DMSIM` stay on the published constants so
they remain comparable to the diabetes literature. **A cross-repo reviewer will
flag the duplication as drift — it is not.** Model risk space only.

## Cache and statistics seam

T1DMAI's own cache builder is gone; it relies on
`../T1DMSIM/cache_simulator.py` (symlinked as `T1DMSIM/`) to build the blosc2
cache, which also emits `normalization_stats.json` beside `meta.json`.
`../SPEC/cache.md` is that cache's contract.

`data.py` reads that contract. `SUPPORTED_CACHE_FORMATS` is
`('blosc2-ndarray-v3',)`; it validates the `meta.json` geometry keys and holds
no simulated-hours scalar; a sample is one uniformly drawn arm of one row, the
context cropped from the right end, the arm's tail doses the horizon input and
its tail BG the target. Its un-cached path calls `T1DMSIM`'s own row builder,
so cached and simulated rows cannot drift.
`docs/` carries `COMPARISON.md` and `INFERENCE.md` and no cache stub;
`ARCHITECTURE.md`, `CLAUDE.md` and `config.py` name `cache.md` by path, so an
agent entering by the repository's own files reaches the contract.

**Regenerate normalization statistics from the actual training cache**, not from
a re-simulation — the re-simulate path skips the cache's hypoglycemia
oversampling.

`normalization_stats.json` is gitignored, so a fresh clone has none. Every
checkpoint embeds its own copy, the authoritative z-space for those weights; the
loose file is only what an untrained run needs.

## Input layouts

`train.py` and `finetune.py` take `--inputs curves|events`. `curves` is
`bg_absolute`, `carb_intake`, `insulin_combined` and the mask bit; `events`
replaces the two action curves with `T1DMSIM`'s eight `EVENT_CHANNELS`, each
dose at its onset step, read from a cache built with `cache_simulator.py
--events`, whose `normalization_stats_events.json` is its statistics.
`normalization.py` pins the normalized counts at 3 and 9 — `../SPEC/inference.md`
§6 fixes the first, `T1DMSIM`'s `EVENT_CHANNELS` the second. A checkpoint is stamped
`input_layout` and is one or the other; both export, the descriptor's `inputs`
block carrying the layout, the masked-channel policy and each channel's transform.

## Checkpoints and metrics provenance

**Every checkpoint carries `spread_tie_beta` and `spread_growth`**: the β of
`../SPEC/inference.md` §8.1's horizon-tied spreads, a buffer, and the learned
`(P+1) × 6` knots its growth table is built from, a parameter. The exporter writes
the normalized `(P·S) × 6` table into the head file. A checkpoint without either,
or one whose `spread_growth` is the scalar marker of the fixed √-distance growth,
fails a strict load and the exporter refuses it. `models/t1dm-v0.1.0` has the tie
and no growth; its 90% band covered 0.96 at 30 min and 0.81 at 120 min, the
constant-width signature the growth removes.

A checkpoint is self-contained: it embeds the training configuration and
normalization statistics. Inference merges the EMA state dict over the plain one.
Architecture is read from `config.py` globals rather than constructor arguments,
which makes re-evaluating an archived checkpoint a multi-step ritual: resize the
config to that architecture, copy the checkpoint into place, rebuild metrics from
the repository root, then copy the results back into the archive. Snapshot and
restore both `config.py` and the live checkpoint around it.

**The archived checkpoints and exports are retired, not regenerated.** They sit
with their manifest under `scratch/retired-alibi-risk-v3/`, gitignored and never
tracked. All twenty carry an `alibi_slopes` tensor per layer and load through
none of the strict load sites; every exported descriptor beside them stamps
`arch_version risk-v3` with a `BG_CLAMP_MIN` of 40. No checkpoint and no export
in the tree loads or decodes against the current architecture.

## The model zoo

`zoo/` holds the comparison models: persistence, linear extrapolation, ridge
AR/ARX, ARIMA, SARIMAX, SVR, sparse GP, Kalman, XGBoost, LightGBM, MiniRocket,
LSTM (2 h and 15 h), GluNet, PatchTST, N-HiTS, Chronos-Bolt, zero-shot Chronos-2
and TimesFM 2.5, and Timestral (5M, 28M, 123M, 209M; zero-shot and fully
fine-tuned). Every one has an export graph. Chronos-2, TimesFM 2.5 and Timestral
export under `.venv-zoo-export` (`requirements-zoo-export.txt`). TimesFM's
exported given track fits its XReg ridge on one window, while its leaderboard run
fits one ridge per 256-window chunk. The band is the calibration-day residual
quantiles of `SPEC/zoo.md` §4. XGBoost and LightGBM fit with their own
packages and export as a torch gather walk over one node table; split thresholds
sit a margin off each cut so float32 and float64 inputs take the same branch.
`zoo.run` fits a model, fills a leaderboard template and scores it; `zoo.score`
scores the transformer's own submissions; `leaderboard.py` builds the README
tables and figures from those predictions. Two tracks: what-if, with doses after
the origin as logged, and `--causal`, with them zeroed. On closed-loop sources
the logged future insulin is the pump reacting to glucose not yet seen, so only
the causal track describes a live forecast.

The last 10 days of each person's train period are held out of every fit: days
−10 to −5 select the epoch of the trained networks, days −5 to 0 calibrate the
exported bands. A window's last context reading is a measured one and its targets
are measured readings only. Models are compared by a Wilcoxon signed-rank test on
the mean absolute-error difference per subject, or per day on a one-subject
record.

Each model's `graph()` is built from the code its fit uses, so the exported
`.pte` and the scored model are one implementation. `zoo.export` writes the
bundle of `../SPEC/zoo.md`.

Chronos-Bolt is a plain-torch port with no `transformers` dependency, pinned to
the reference pipeline by `tests/data/chronos_bolt_golden.json`.

## Where the documentation splits

`ARCHITECTURE.md` is the **producer** side: dimensions, blocks, heads, the loss
algebra, the optimiser, and what the validation table measures. Its formulas are
symbolic so a `resize_model.py` resize does not falsify them.

The **consumer** side — the three spaces, the Kovatchev constants, the
quantile-assembly algebra, the decode recipe — is `../SPEC/inference.md`, and
`ARCHITECTURE.md` defers to it by name. Where the two appear to touch, the spec
wins. `docs/INFERENCE.md` is the stub that routes there and lists where each
concern is implemented.

The four metric levels, the band projection, and the CG-EGA anchoring and window
are shared with `Polyphemus`, which scores its own forecasts against them, so they
are defined in `../SPEC/invariants.md` §6.1–6.3. `config.py` holds the
implementation; a document here stating what those levels are, rather than which
name to import, is a second copy.

The README is the benchmark: findings, per-model tables and plots comparing
T1DMAI with the zoo on the owner's record (non-blind) and on MetaboNet (blind),
all generated by `leaderboard.py` from `zoo/paper_metrics.py`. The build and usage
reference is `docs/USAGE.md`.

## Publishing decisions

Public at <https://github.com/0xdeadf1sh/T1DMAI>, single branch `main`. History
begins at the initial import, so a file overwritten before that commit is
unrecoverable.

- **Weights are never in the git tree.** `.pt`, `.pth`, `.pte` and `*.tar.gz`
  are gitignored. The zoo models trained on MetaboNet ship on Hugging Face, one
  model repository per family in the `blood-glucose-forecasters` collection,
  each holding both tracks in the repository form of `../SPEC/zoo.md` §1; the
  README's *Download* section links them. T1DMAI's own models and checkpoints
  are not shipped.
- **Generated figures and reports are gitignored wholesale** — on the order of a
  gigabyte of regenerable PNGs under `figures/`, `models/*/` and
  `metrics/**/figures/`. The source scripts stay. The exception is
  `screenshots/`, which is committed: `leaderboard.py` writes the light/dark
  plots the README embeds and `make_readme_figures.py` the diagrams
  `docs/USAGE.md` embeds, and those must survive a fresh clone. Keep it to
  figures those two documents reference.
- **JSON summaries are gitignored too** — `metrics/*.json` and
  `models/comparison/data/`. The exception is `results/`: the per-model metrics
  and tables the README quotes.
- `T1DMSIM` ships as a documented external clone; the local symlink is
  gitignored.
- MIT, with a research-only, not-a-medical-device banner atop the README.

## The CG-EGA columns in every training record are void

`train.py` writes nine `cgega_*` keys into each checkpoint's `val_history` and
into `logs/validation_log.csv` at validation time, and its call site passes
reference then prediction. Every such column already on disk is the transposed
statistic — reference and prediction reversed — and none of it can be recomputed,
each being the record of a training run that no longer exists to be re-scored.
Only a retrain replaces those numbers.

One flag decides whether those columns are published. `make_figures.py` declares
`CGEGA_COLUMNS_TRUSTWORTHY` and `make_card.py` imports it rather than declaring a
second. While it is false the CG-EGA panel drops out of `fig05_clinical`,
`fig13_cgega_regions` is not written, the three `cgega_ap_*` keys leave
`summary.json`, and the card's six CG-EGA rows are omitted with the card's height
scaled so the remaining table keeps its pitch. It binds by value at import, so
monkeypatching one module at runtime does not reach the other.

The flag tracks the logs, not the source. Set it true only for a tree whose
`logs/validation_log.csv` a retrain has regenerated; a run that merely re-renders
existing logs leaves it false.

The report path is unaffected: `metrics/core/suite.py` recomputes CG-EGA from
stored forecasts, so `metrics/**/stats.json` and the READMEs built from them hold
the correct statistic. Treat the training-log columns as void rather than
patching them, and never compare a card figure against a report figure.

Whether a tree's region partition is anchored on truth is checkable without
rerunning anything. The region is decided by the reference trajectory alone, so
the CG-EGA per-region share must be identical across every capacity and must
track the evaluation set's own hypoglycaemia prevalence, not the model's
predicted rate.

## Working in this project

**Never wrap a test run in `timeout`.** Some tests run long simulator warm-ups or
training-step smoke checks, and a hard timeout turns a genuine convergence or
throughput regression into a spurious failure. Investigate an apparent hang
rather than killing it. Where a wall-clock cap is genuinely needed on a non-test
command, use the tool's own timeout parameter rather than the shell utility.
