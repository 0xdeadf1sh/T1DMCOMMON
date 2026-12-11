# T1DMSIM — working knowledge

Seed-driven generator of synthetic Type 1 Diabetes glucose traces. Unlike the
UVA/Padova family it models patient *behaviour* as the primary driver —
carbohydrate intake, insulin action and insulin sensitivity are generated as
factor curves, and blood glucose emerges from their interaction. Python. MIT.

Passive tooling. It produces the corpus `T1DMAI` pretrains on, builds the blosc2
cache, and emits the normalization statistics that pipeline consumes.
`../SPEC/cache.md` is that cache's contract: row geometry, the four
counterfactual tails, the arrays and the meta keys. `cache_simulator.py` builds
it — the 2016-step context, the four behaviour-off tails, the `tail_` and
`tail_dose_` arrays, `skills.npy`, `modality.npy`, the geometry meta keys and
`cache_format` `blosc2-ndarray-v5`. `cache_simulator.py`, `CLAUDE.md`, `README.md`,
`docs/math.md` and both cache tests name `cache.md` by path, so an agent entering
by the repository's own files reaches the contract.

Patients here never exercise: no constant, patient field, event channel, step key
or normalized channel for it. `../SPEC/invariants.md` §3 and §5 keep the unit and
the curve for `T1DMDROID` alone.

## Reading the comparison artefacts

The simulator is deterministic — repeated runs are bitwise equal — so a committed
artefact that will not reproduce from a clean checkout is environmental, not a
code regression. The discriminator: only the simulator column drifts while the
real cohorts stay bit-identical, and the cache metadata records a source path on
another machine.

Magnitudes differ by artefact. The primary comparison barely moves and prose
claims survive at their stated precision; the cross-simulator comparison moves
qualitatively — a mean-BG gap collapsed by an order of magnitude — because both
engines replay the same event stream and shift together.

Speed figures are machine-dependent, and a ratio can improve because the
*baseline* got slower.

## The dosing policy

Boluses follow meals: each is dosed from the logged carb count over the patient's
ICR, skipped below the patient's hypo threshold and cut within
`BOLUS_REDUCE_MARGIN` above it. Corrections fire above a skill-lowered
`BG_HIGH_THRESHOLD` once the patience window has run. Every dose rounds to the
patient's pen or pump step.

A patient is on MDI with probability `MODALITY_MDI_FRACTION`, otherwise on a pump;
a pump runs the AID controller with probability `PUMP_AID_FRACTION`, otherwise it
is sensor-augmented. A pump delivers its basal profile per slot, scaled by the
AID controller or a low suspend; an `AID_AUTOBOLUS_USER_FRACTION` of AID controllers
also autobolus above their threshold.

Behaviour constants tagged `[FIT]` in `simulator.py` are fitted by
`diff/fit_behaviour.py` to the MetaboNet quantiles in `diff/behaviour_targets.json`
and the literature priors in `diff/behaviour_priors.json`.

Blood glucose is the UVA/Padova model (`padova.py`), a numba port of simglucose's
2008 model that matches it within 0.21 mg/dL on its 30 patients. Patients are
drawn from a population fitted to its 10 adults, with insulin potency scaled 1.8×
to match MetaboNet daily bolus units, and their therapy settings
scatter around the ones derived from their own parameters. The model has no
glucagon counter-regulation; an insulin-independent AR(1) glucose-flux term on
`kp1`, with a per-patient SD, stands in for the appearance and disposal it does not
carry. That term and the CGM noise draw from their own seed stream, so the
behavioural draws do not depend on them and every tail arm of a row shares them.
They are calibrated to MetaboNet's open-loop pump (SAP) subjects on 30-min
predictability from the past hour, the lag-6 autocorrelation of 5-min deltas, and
the first- and second-difference SDs. Seeds 1000–1011 over 168 h each, after a 48 h
warm-up, put `bg_observed` at a 144.4 mg/dL mean, SD 49.2, 3.8% below 70 mg/dL,
0.6% below 54, 74.8% in 70–180 and none at the 400 ceiling. An MDI patient starts
with its long-acting stack already on board, so the context opens at steady state. Exported BG is clamped
to [`BG_CLAMP_MIN`, `BG_CLAMP_MAX`] = [1, 400] mg/dL; the model state is not.

The reactive behaviour constants (rescue, correction, CGM-check, urgent-low alarm,
AID, therapy error, dawn) are fitted on the Padova engine by
`diff/fit_behaviour.py --reactive`. On 150 held-out patients, episodes below
55 mg/dL CGM average 0.41 h, near the MetaboNet adult figure of 0.40 h; 2.4% exceed 1 h and none
exceeds 2 h.

An undosed tail can fall far: behaviour is off, so no rescue fires, and nothing in
the model counters a low. No test pins the undosed tail's floor or the hypo rescue
refractories. A boundary bolus can drive a tail to the clamp; the cache re-draws the
dose of any row whose tail dips below `--tail-reject-below` (`../SPEC/cache.md` §5),
so at the default no stored tail touches the clamp.

## The exported record is the patient's log

What leaves the simulator is what the patient believes: `total_carb` and the
`carb_g` / `carb_gi` events carry guessed grams and a guessed GI at the true onset
step, and `total_insulin` / `basal_insulin` / `bolus_insulin` and the dose events
carry the intended dose, before the injection-site factor. A bolused meal, when
logged, logs the carb count its bolus is dosed from; some bolused meals and many
unbolused carbs are not logged at all. Blood glucose runs on the `*_true` keys, which the
cache does not store. `../SPEC/cache.md` §4 is the rule.

A cache built before these splits exports true carbohydrate and insulin under the
same names, and nothing about a row's shape says which build made it.

## Comparison baseline

`diff/stats.json` holds only the current simulator's distribution, written by
`diff/build_report.py --baseline-only` (100 seeds × 70 days); a cache's
`DATASET.md` measures the pool against it. No cohort report is committed: the full
report needs the three real datasets, which are not on this machine.
`tests/test_hypo_oversample.py` pins no number against that baseline: it asserts
the section renders when a baseline is present, is omitted when it is not, and
that an oversampled pool shifts against an unbiased one built in the same run.

The September refit onto the one real CGM record (`2f6c966`) is not on `main`.

Analysis code deserves the same scrutiny as the thing it analyses: an audit of
the comparison tooling once fixed fifteen defects in it.

## Working in this project

**Be aggressive when tuning numerical constants.** Prefer moves of 30–100% over
10–20%; six cautious rounds barely moved the metrics.

**Regenerate reports after changing the scripts that build them**, and commit the
refreshed outputs alongside.
