# Polyphemus — working knowledge

The Android app: reads the CGM, runs forecasting on device, owns the patient's
data, pushes to paired BLE peripherals over the link, and can mirror a
subset outward or send encrypted photo features to an analysis server — see
*Outbound destinations*.

Kotlin + Compose, multi-module Gradle, with a Rust core (`crates/t1dm-core`) over
JNI. MIT. Sideload-only, never a store listing. Android 12+ on arm64-v8a and
x86_64; tested on one phone.

> Some of this project's knowledge is **deliberately not here**: device protocol
> work, the branch seam, and safety-override design stay in the project's own
> memory and its own repository, because this repository is public. See
> `../skills/common-boundary`. Absence from this file is not absence of rules —
> read the project's own skills.

## Priorities

Performance > easy-to-refactor > easy-to-understand, stated by the author. Code
quality is held high because the repository is public.

**All heavy compute runs off the main thread.** Inference, dose grid-search,
statistics recomputation, backups and database writes go to background
dispatchers, WorkManager, or the foreground service. The UI observes reactively
and must never block.

## Target device

**Floor: Android 12 / API 31. ABIs: arm64-v8a and x86_64**, one list,
`t1dm.abis` in `gradle.properties`, read by the cargo-ndk cross-build and every
`abiFilters`. Release lint runs with `NewApi` fatal and `checkDependencies`, so an
unguarded call above API 31 in any module, JVM modules included, fails the build.
Below API 33 and on x86_64 nothing has run on hardware; that path has run on an
x86_64 API 31 emulator, which has no Bluetooth.

The test phone: **Redmi K90 Max** (`ro.product.model 2604FRK1EC`, adb codename
`prague`), **MediaTek Dimensity 9500 / MT6993**, NPU **APU 990**, Android **16** /
SDK **36**, HyperOS OS3.0, arm64-v8a, ~16 GB RAM, 165 Hz panel. Step counter
present.

The NPU stack is **NeuroPilot / Neuron**, not NNAPI (deprecated on Android 16) —
but nothing reaches it. The APU sits idle; see *Inference runtime*. Do not
describe this phone's accelerated path as an NPU one.

Runtime page size is **4 KB**, not 16 KB. The NDK build targets 16 KB ELF
alignment anyway, and a 16 KB-aligned `.so` loads correctly on a 4 KB-page kernel
— alignment at or above page size is always safe. Forward-compatible, not a bug;
do not "fix" it.

## Inference runtime

**ExecuTorch**, one exported model on **one** backend: **CPU fp32 via XNNPACK**,
which the stock `executorch-android` AAR registers. No integer quantization. The
seam that keeps the backend replaceable is still there, but `InferenceFactory`
registers this one and `BackendId` carries no other executing path.

**Only an `executorch_xnnpack` artifact loads.** `ModelStore` refuses a descriptor
declaring any other engine, so a model built for a delegate this runtime does not
register never loads. A model reaches the phone by `adb push` of its `.pte` and
`descriptor.json` into the app's external-files `models/` directory.

**Only a horizon-tied, √-grown fan decodes.** `parse_descriptor` refuses a
descriptor without `constants.SPREAD_TIE_BETA` or with any `constants.SPREAD_GROWTH`
but `"sqrt-origin-distance"`, and a head block whose `decoder` is not
`"learned-step-weights"` (`../SPEC/inference.md` §8.1–8.2). The adapter fit's
backward holds the `g·(1 + β·|delta|)` scale constant, as training does.

**Deviation: the fan it decodes is not the specification's.** `../SPEC/inference.md`
§8.1 grows the spreads by the learned `spread_growth` table the head file ships
last, under `constants.SPREAD_GROWTH = "learned-step-table"`. `spread_growth` in
`crates/t1dm-core/src/head.rs` computes `√d / mean √d` instead, `parse_descriptor`
in `preproc.rs` refuses the new constant, and the head-file reader expects
`step_weight` last. A model exported by the current `T1DMAI` does not load.

**There is no GPU or NPU inference.** The NeuroPilot runtime ships through Play
feature delivery, which a sideload-only build cannot fetch, and the stock
ExecuTorch AAR registers the XNNPACK CPU delegate and nothing else.

Everything numerically sensitive — the Savitzky-Golay causal smoother,
normalize/denormalize, the Kovatchev transform and its inverse, quantile assembly
— runs in the **fp32/fp64 Rust core on CPU**. Only the transformer core runs in
the ExecuTorch graph.

The artifact is a **single fixed shape**; the graph is cut in risk space, with the
anchor, inverse transform and quantile assembly left to Rust. The exporter lives
in `T1DMAI/exporters/`, and the **descriptor is the sole source** of pre/post
constants — the app never parses a checkpoint pickle, and parses the descriptor
in the shape the exporter writes rather than projecting it onto a second schema.
`../SPEC/invariants.md` §4 says why those constants come from the descriptor.

**The model input carries no exercise.** `crates/t1dm-core/src/preproc.rs` takes
either layout of `../SPEC/inference.md` §6–7 from the descriptor's `inputs` block
and refuses any other channel list or feature count. The app keeps its exercise
record and its panels, and none of it reaches a forecast.

**An events model reads logged rows.** `curve.rs` `point_dose` turns a stored
row into its onset descriptors and `event_channels` lays them on the grid, pinned
by `testdata/pipeline_golden_events.json` to the converter that built the
training corpus. That fixture and `reference_descriptor_events.json` come from a
`risk-v5` events export with only the contract keys moved to `risk-v7`; no
`risk-v7` events checkpoint exists to regenerate them, so only their dose
channels and gap-free forecast input are checked. The basal schedule produces no event. A blind model
(`masked_channel_policy: blind`) is given no announced dose: the dose advisor
refuses, the sensitivity probe withholds, and an adapter fit has no
counterfactual and so no verdict.

**A context patch with no measured reading is masked as a gap.** The series
assembly names each such patch, and `build_graph_input` masks it under
`../SPEC/inference.md` §7.3 rather than reading the carried-forward value. An
interpolated slot is not a reading. Nothing in the app holds a geometry of its
own: sequence length and context bounds come from the descriptor, and the graph
input is built in the Rust core.

**The head is re-runnable, and that is the adapter seam.** The graph emits
`hidden`, the trunk's state for every patch, and the export ships the head's
weights, `step_weight` last, beside the artifact. The head maps the last
`PREDICTION_PATCHES + 1` rows of `hidden` through `step_weight`
(`../SPEC/inference.md` §8.2) and runs its MLP on the result, so it reproduces
`head_raw` outside the graph and can put a low-rank adapter on the step states.
The trunk stays frozen inside the `.pte`; a fit is a few thousand numbers trained
from the patient's own matured windows. A head that does not reproduce the
graph's own output is refused.

**One adapter per model, on the forecast.** It serves the live cycle, the dose
path and the backtest. A fit trains on forecast windows drawn from up to a year of
every sensor's measured readings; where two sensors overlap in time, the
authoritative one keeps the window. A window is admitted only if no meal or bolus
starts inside its horizon. Candidates sit on an hourly grid and, for each meal or
bolus, immediately beside it: the horizon opens on the step after it. Onsets 15
minutes apart or less count as one event; basal is not an event.

**An adapter is refused at attach unless it has been measured against the model's
own dose response.** A few thousand parameters fitted to one patient's weeks can
null the model's marginal response to insulin with a rank-1 map, score better on
the loss it was fitted on, and leave the dose calculator reading a forecaster
that does not move when insulin is added — which is what the predicted-low veto
tests, since that rail reads the median line and not a band edge. Two things
stand against it: a distillation term pinning the adapted response to the frozen
model's during the fit, and a verdict measured on held-out forecast windows and
stored on the adapter's row. The refusal is structural rather than a disabled
button, covers an adapter nobody measured as well as one that failed, and is
overridable only by a deliberate second action that sticks to that row.

Attaching or detaching an adapter keeps that model's band correction and stored
predictions. A channel-affecting edit or deletion of a logged meal or dose drops
both: those forecasts were conditioned on a history that no longer exists. The band correction goes only where the window it was fitted over
reaches the change; a blanket drop would narrow the displayed band over a
week-old correction, the wrong direction to fail in.

Dose advice is scored on the fp32 XNNPACK CPU path or not at all. A model served
by the `StubBackend` — no artifact, or one that would not load — publishes no
forecast: nothing is drawn, stored, pushed or alarmed on, and the Models note
names the missing `.pte`.

**Cold start**: the model needs a minimum context of patches before it may
predict, and a configurable warm-up window on top suppresses forecasts until
enough *measured* context has accrued.

**The band correction is fitted here, per patient.** No exported descriptor
carries a `conformal_delta`, so the fan the phone draws is the raw fan until the
user asks for a fit from the Models drill-down. That fit is
`../SPEC/inference.md` §8.4's, run in the Rust core over `(forecast, realized)`
windows at the model's own horizon, stored per model id. The windows are not the
stored forecasts: the fit replays the authoritative sensor's last fortnight through
the model as it runs now, by the backtest's rules, on every 16th origin, adding a
pass midway between until the calibration split reaches its floor. An attached
adapter replays as it runs live, and the result notes it may be in-sample. The
correction reaches three fans that are drawn and nothing that classifies:
the BG panel's forecast overlay, the hindsight sweep beside it, and the forecast
record pushed to link peripherals (`../SPEC/link.md` §5.5). All three, or a raw
fan would state a second and narrower uncertainty beside a calibrated one. The sweep
applies it in-sample to the rows the delta was fitted on, which §8.4's
exchangeability argument does not cover — accepted, because nothing the sweep
draws is read by anything. Every classifier — alarm
engine, calculator rails, accuracy suite — reads the raw fan, the `prediction`
table stores the raw fan, and the median never moves. A stored correction lapses one fitting
window after it was made. Each model refresh fingerprints an id's files; a
changed fingerprint drops that id's correction and stored forecasts and detaches
its adapters.

**Every model the app runs is an exported graph.** There is no on-device
forecaster without a descriptor and an artifact, so a device with no `.pte`
publishes no forecast, and neither does the warm-up window.

**One model runs: the selected one.** The Models list shows every installed model, and
its radio picks the one that is loaded and forecast each tick, transformer or zoo. An
unselected model loads only for an on-demand run — a backtest, Compare, an adapter fit —
and closes after it. No setting raises the count. A switch forecasts at once; until that run
lands, the model's last forecast shows if it is within the freshness limit and from the same
source.

**Two hours of any forecast are shown; the rest is drawn apart.** `DISPLAY_HORIZON_MS` in
`core/model` caps a longer model's forecast at 2 h for the glance, the predicted-excursion
alarms, the top-bar status, the link's forecast and outlook records, and the graph's
auto-follow edge. The graph draws the full horizon, the fan and median past 2 h in the
theme's `outline` colour, and reaches it by panning. The band correction is fitted and applied at the model's own
horizon, then cut.

**A backtest scores a model on days it did not forecast.** The Models drill-down
replays the last 30 or 90 days, or the whole record, through one model as it runs
now — offset, adapter, smoothing — on every sensor with readings, hidden ones
included: one forecast per measured slot, each built from that sensor's readings and what the phone had
logged by then: readings by `rxWallMs` (the sensor's own sample instant over the
connected session), meals and doses by `loggedAtMs`. An edit or deletion made
after the replayed instant shows in the replay. The replayed
forecasts are paired with their own sensor's realized BG by the stored forecasts'
rule and scored, pooled across sensors, by the same suite. Nothing is written to
`prediction`; nothing reaches the band fit, which runs its own replay,
the hindsight sweep, an alarm or a dose. An attached adapter scores in-sample on
the days it was fitted on.

**Zoo models are a second family, kept apart.** A `t1dm-zoo-1` bundle
(`../SPEC/zoo.md`) imports through the same zip path; the Hugging Face form is not
read. `ModelStore.discover`
skips it so the transformer path never sees it. `ZooController` parses every zoo
descriptor, loads the selected one alone, runs it each forecast tick from
`fitBgSeries` and `ChannelBuilder.rawDoseSlots`, and publishes its own predictions flow. A zoo model may be selected: `InferenceController.onZoo`
then puts its forecast first in `InferenceState.predictions` and persists it, so the
graph, glance, link and predicted-excursion alarms follow it. `authorityModelInfo`
stays null, so the dose advisor and the sensitivity probe withhold; no adapter or band
fit takes it. The bg window fill and the fan are in the Rust
core (`zoo.rs`), pinned to `T1DMAI`'s `zoo.golden` vectors.

**Compare** builds one backtest plan sized to the longest context of every installed
model, runs the models on it one after another, and scores each only on the origins
all of them forecast, so the ranking is on shared windows.

## Safety posture

**Advisory only. The app never actuates insulin** — no pump, no closed loop. It
recommends; the patient administers. That is the mitigation that makes
model-driven calculators defensible at all.

The fail-closed architecture, load-bearing and not to be weakened:

- a **model-free** threshold and loss-of-signal alarm path, independent of
  inference and with no dependency on the inference module
- a **forecast-degeneracy guard** in Rust — NaN, rail-pinned flat output,
  collapsed band, mis-ordered quantiles
- **every rail structurally fail-closed** on missing or degenerate input: it
  blocks rather than silently doing nothing. No rail judges the anchor reading's
  age; the decision card shows it
- a point-of-decision confirmation the user must acknowledge

Guard-rail *toggles* exist (bolus-IOB ceiling, predicted-low veto), but
their thresholds are user-set and deliberately **unbounded** — the author
explicitly overrode a proposed compiled ceiling. Advisory-only plus manual
administration is the safety net. Respect that decision.

Interpolated or warm-up readings never clear an alarm. A threshold alarm clears or
steps down only on a measured value past the crossed threshold by
`AlarmConfig.clearMarginMgdl`, and no older than the newest measured reading. A
restarted service seeds the engine from the last stored measured reading, so loss
of signal still fires when the sensor never returns.

No CI runs these on push; the gates are local. `:calc:testDebugUnitTest` pins the
calculator invariants, and `cargo test -p t1dm-core` holds the core to bit-for-bit
vectors.

## Outbound destinations

Four, and none is a contract. Settings → Privacy lists them, each with its
switch; **Offline** (`privacy.offline`) stops the first three at once.

- **The Nightscout bridge** — one way, and only BG, carbohydrate and bolus, to a
  host speaking the Nightscout `/api/v1` subset. It sends whenever the user has
  configured a URL and a secret, left the switch on, and Offline is off. A plain
  `http://` URL is refused before a byte leaves unless the user opted that one
  host in (`ns.cleartext_host`); a refused row stays queued. **Remove** deletes
  the secret, the URL and every queued row at once.
  Not a specification: it binds nothing but `Polyphemus`, and nothing about it
  belongs in `SPEC/`.
- **OpenStreetMap tile servers** — the exercise review's map fetches basemap
  tiles directly while a bout is being read, when Map tiles
  (`privacy.map_tiles`) is on and Offline is off; otherwise it draws the track
  over cached tiles or a plain backdrop and requests nothing. Nothing of the
  patient's is sent, but the request discloses which tiles are being looked at,
  and a review of a recorded route is what that is a function of.
- **The analysis server** (`polyphemus-server`, the app's private backend) — only while Encrypted analysis (`privacy.analyze`,
  off by default) is on, Offline is off, and a server URL (`analyze.url`, empty
  by default) is set, in Settings → Polyphemus settings. **Analyze** on a capture
  in Twin → Captures sends it the CKKS-encrypted input vector of that photo
  (features, capture date, image type and the answers entered); setup sends the
  evaluation keys; model packs and encrypted results are fetched. The photo, the
  secret key and decrypted results never leave the phone; captures and
  reports (a job record with its decrypted output, kept apart from the photo
  and read in Twin → Reports) are stored on it, each store encrypted under its
  own Keystore-wrapped key; with Keep reports (`analyze.keep_reports`, on by
  default) off a result is held in memory only; the server sees request times and sizes, the model addressed, the
  access code and the network address. A plain `http://` URL is refused unless
  that one host was opted in (`analyze.cleartext_host`). The bearer token is
  sent only to the origin its code was redeemed on. `Polyphemus`'s
  `docs/ANALYZE.md` holds the rest; the wire contract belongs to
  `polyphemus-server`, not to `SPEC/`.
- **Android system backup and device transfer** — only while System backup
  (`privacy.system_backup`, off by default) is on. `SystemBackupAgent` reads the
  switch from a mirror file in `noBackupFilesDir`, because a full backup runs
  without `T1dmApplication`. A cloud backup also needs the transport's
  client-side encryption flag while `privacy.system_backup_e2e` (on by default)
  is set; a phone-to-phone transfer is exempt from that second switch.
  Keystore-wrapped secrets and the external files are never copied. Offline does
  not gate it.

## The measurement store

Manual health logs — weight, blood pressure, pulse, sleep, temperature, SpO₂,
ketone, labs, caffeine, alcohol — and the camera's pulse and respiration live in
one `measurement` table. It binds nothing but `Polyphemus`:

- `MeasurementType` in `core/model` is the only definition of each type's key,
  storage unit, display conversions and input range. Nothing else may restate one.
- `tsMs` is the instant of the measurement and is **not** on the five-minute
  grid; `SPEC/invariants.md` §1 governs the `sample`, meal and dose series, not
  this table. `tzOffsetMin` follows §2.
- Record and display only: no reference range, judgement label or advice, and no
  path into dosing, alarms or inference.
- Local only: never bridged to Nightscout or the link. It leaves the phone only
  in a file the user picks: the CSV/JSON export and the health report PDF, both
  user-started. The backup archive carries it, merged on each row's `clientId`; a delete writes an
  `event_tombstone` of kind `measurement` that a restore honours.

Medications sit beside it in `medication` and `medication_intake`: a list and a
taken-or-skipped log, under the same limits and the same archive discipline
(tombstone kinds `medication` and `medication_intake`). No screen lists, logs or
edits either table, or the measurements; the rows are read by Stats, the export,
the health report PDF and the backup archive. `MedicationReminders` runs with
`enabled = { false }`: it posts nothing, and each sync (process start, `TIME_SET`,
`TIMEZONE_CHANGED`) cancels any alarm, notification and snooze an earlier build armed.

A logged meal and a food may also carry protein, fat and energy. They are a
record only: carbohydrate and GI stay the sole meal inputs to the appearance
curve, the calculators, the forecast and the Nightscout bridge, and
`MealMacrosChannelTest` and `NightscoutMappersTest` pin that.

Trackers (`Settings → Trackers`) switch each of these on or off for display; a
tracker switched off keeps its rows. Every manual tracker is off until switched
on, and medications are on until switched off; only explicit switches are stored
(`health.tracker_choices`).
The camera's pulse and respiration chart on Stats → Vitals whatever the
switches say. Steps are recorded only while Record steps
(`privacy.record_steps`) is on; off is the same state as a denied
`ACTIVITY_RECOGNITION` grant.

MediaPipe's `tasks-core` bundles Google's datatransport, which would upload usage
statistics on every face scan. The manifest removes its backend discovery service
and both schedulers, so each event is dropped unsent, and
`TelemetryManifestTest` pins the removal. A MediaPipe upgrade can bring it back:
re-check the merged manifest.

The bridge rides the durable outbox: one FIFO queue, drained each pass up to a
request budget, every row age- and size-evictable. A host that is off,
unreachable, or rejecting its secret backs its rows off. Offline alone stands the
queue down: no pass runs, so nothing is sent, backed off or evicted. A BG row is due the moment it is written; a treatment waits out the
withdrawal window an undo recalls it inside. A backlog is metered rather than
burst: a third party is owed no flood, and the budget is what meters it.

Basal and exercise are withheld deliberately. Nightscout's basal is a **rate**
where §3 makes ours an **amount**, and `exercise` is carbohydrate-equivalent
disposal whose sign is opposite a meal's. Either mapping misreports the record
while looking plausible. Relabelling does not rescue basal either: the host's IOB
sums every treatment carrying an `insulin` field and never reads `eventType`, so
a day's long-acting lands there as one rapid bolus.

Nothing bridged carries a bare grid timestamp. A BG entry carries the reading's
unsnapped `measuredAtMs` — the sensor's own sample clock over the connected
session. A treatment carries its grid slot plus the sub-slot
milliseconds of the instant it was logged (`loggedAtMs`, or `updatedAt` on a row
without one), so an edit that moves the event moves it on the host. The host keys
by timestamp and discards a collision with a `200`, and the grid manufactures
collisions: it puts a meal and the bolus taken with it on one instant, and two
readings contesting one slot on one `date`. Do not "restore" the grid here; the
grid still governs the phone's own record. Only measured readings are bridged:
gap-fills and warm-up values stay on the phone.

The `/api/v1` write has no idempotency key, so a lost acknowledgement can
duplicate an upload. The phone narrows that window by reading back before a
retry; it does not close it. What comes back is not what was sent — the observed
host rewrites `notes` and `enteredBy`, normalises `created_at` to UTC,
materialises absent amounts as `0`, and ignores `find[…]` queries outright.
Recognition tolerates all of that and is pinned by tests carrying verbatim
response bodies. Treat any new assumption about what a host preserves as false
until a real response says otherwise.

## Platform traps — HyperOS / MIUI

**Background BLE scanning stops when the screen locks.** Not a process kill — the
foreground service survives and its heartbeat keeps advancing — the platform
*suspends* a backgrounded app's scan. `dumpsys bluetooth_manager` is decisive:
the scan reads `Filter Suspended` rather than `Filter`. Scan *mode* is a red
herring; a suspended scan delivers nothing at any mode, and `onScanFailed` never
fires because suspension is not a failure. The diagnostic discriminator is a
process that is alive while the newest reading timestamp is frozen.

Two mitigations, both costly: **offloaded batch scanning** while locked (the
controller buffers in hardware and the OS flushes on roughly a five-minute timer)
at the price of latency and dropped marginal signal; or holding a
genuinely-interactive display behind a dimmed activity, which is heavy on
battery. A plain background `startActivity` is **BAL-blocked on Android 16**; the
working raise is a full-screen-intent notification.

**Foreground-service type matters.** `dataSync` carries a cumulative daily
runtime cap and cannot be started from `BOOT_COMPLETED` on Android 15+, which
kills an always-on service. `connectedDevice` has neither limit.

**Thermal sensors are unreadable.** A sideloaded app cannot read any absolute
CPU/SoC/GPU/NPU temperature: sysfs thermal zones are denied even via `run-as`,
and `HardwarePropertiesManager` requires device-owner. Never ship a sysfs thermal
path. What works: `getThermalHeadroom(forecastSec)` (1.0 marks the severe-throttle
point and follows the slow skin sensor, so treat it as a sustained-load gate
rather than a per-inference thermometer), `getThermalHeadroomThresholds()`, the
coarse thermal-status bucket, and battery temperature.

**Notification icons.** The prominent icon HyperOS shows in the shade is the
static `<application android:icon>`, immutable at runtime. `setSmallIcon` drives
only the status-bar silhouette; `setLargeIcon` renders but lands on the *right*,
leaving two mismatched icons. Theming the notification app-chip is not achievable
here.

**Lock-screen notifications** are hidden by default: MIUI classifies any silent
notification as suppressible and removes the AOSP control. One device-wide secure
setting restores them; it persists across reboot and cannot be set by an app on
the user's behalf.

**Install quirks.** Session-split installs fail with
`INSTALL_FAILED_USER_RESTRICTED` — use `adb install -r`. A *new package* install
also needs a physical tap unless "Install via USB" is enabled.
`POST_NOTIFICATIONS` prompts even after `install -g`; grant it before a scripted
launch or the dialog stalls the launch.

## Platform traps — Android 12 and other phone makers

**Below API 33 the GATT stack calls only the value-less callbacks**, with the
bytes on the shared characteristic. A callback that overrides only the
value-carrying `onCharacteristicChanged`/`onCharacteristicRead` receives nothing
on 31–32, silently. Every transport extends `core:ble`'s `GattCallbackCompat`
(both generations reach `onNotify`/`onRead`) and writes through
`writeCharacteristicCompat`/`writeDescriptorCompat`. The debug AiDEX probes are
`@RequiresApi(33)`.

**A random-address handle needs API 33** (`getRemoteLeDevice`). Below it
`remoteLeDeviceCompat` returns null for a random address, so a CT5 is found by
scan rather than redialled at its stored address; a public AiDEX address still
dials.

**Exact alarms.** `USE_EXACT_ALARM` exists from 33; 31–32 hold
`SCHEDULE_EXACT_ALARM`, pre-granted and revocable. A revoked grant schedules the
alert repeat inexactly rather than not at all.

**A background foreground-service start is refused from 31** unless the app is
exempt from battery optimization. The CGM watchdog's restart depends on it; the
app asks for the exemption once per install.

**Phone makers add their own kill switches** — autostart, sleeping apps, app
launch — whose state no app can read. Settings › Background opens the maker's
page by component name and falls back to the app's details page, since the
components move between OS releases. Only the Xiaomi component is confirmed to
exist, on the test phone.

**uniffi's bindings reference `java.lang.ref.Cleaner`** (API 33). They probe for
it by reflection and fall back to JNA's cleaner, so `core/native/lint.xml`
ignores `NewApi` in the generated sources only.

## Build traps

- **`cargo test -p <libs>` skips the root binary.** A non-exhaustive match in a
  binary crate passes the test gate and fails `cargo build --release`. Always
  build the release profile in any Rust gate. Related: `cmd | tail` returns
  *tail's* status and masks a cargo failure — capture `PIPESTATUS[0]`.
- **Room rejects leftover columns.** Room compares the live table to the entity
  exactly on open and crashes on launch on any difference, so a column removed
  from an entity must also leave the table: `ALTER TABLE … DROP COLUMN` on the
  bundled SQLite driver, not a leave-the-column migration. Verify a migration both
  by instrumented test *and* by a real reinstall over old data — they catch
  different failures.
- **Stale cross-compiled `.so`.** If the Rust sources are not declared as task
  inputs, Gradle repackages an old library while the bindings reference new
  functions. The signature is an `UnsatisfiedLinkError` naming
  `uniffi_..._checksum_func_*`.
- **`cargo` and `cargo-ndk` must be on `PATH`** or the build fails.
  `cargo install`ed tools live in `~/.cargo/bin`, not on the default path here.
- **No NDK found skips the native build silently**, and the APK packages whatever
  `.so` an earlier build left in `build/generated/jniLibs`. The NDK is looked up
  under `ANDROID_NDK_HOME`, `ANDROID_NDK_ROOT`, then the first SDK path set
  (`ANDROID_HOME`, `ANDROID_SDK_ROOT`, `local.properties`), so an SDK without
  `ndk/` skips even when a later path has one.
- **Lint runs inside the Gradle JVM** (`android.experimental.runLintInProcess`).
  Release lint covers every module; a separate lint JVM beside the Gradle one
  exceeds a 4 GB build cap and is OOM-killed.
- **Wrapping arithmetic in checksums.** A checksum that summed in wider precision
  than the specification passed every published golden vector — none of which
  overflowed — while failing on real data, where the fail-closed gate then dropped
  every frame silently. Test against real captures, not only golden vectors.

## Driving the device over adb

**Do not type text into the app with `adb shell input text`.** It has a known IME
race that drops or rotates the first character — `localhost` arriving as
`ocalhostl`.

**When the phone cannot reach the laptop over the network** — access-point
isolation on public WiFi is the usual cause — pipe the connection down the USB
cable:

```sh
adb reverse tcp:<port> tcp:<port>    # then point the app at 127.0.0.1:<port>
```

The mapping persists until the device disconnects or the adb server restarts;
`adb reverse --list` confirms it.

## Debugging discipline

When something that **used to work** breaks, it is a regression: something
changed. Do not chase the symptom by disabling protections — optimization tiers,
full-mode shrinking, keep-everything rules, lint, or safety gates. Ask what
changed since it last worked, and inspect the resolved dependency graph for
transitive version bumps before touching build flags. A version pin that restores
the known-good state beats switching off an optimization the author wants on.

## Link

Optional; the app is fully functional without it. `../SPEC/link.md` is the
contract. The phone is the central and holds any number of pairings, one link
each; no ESP32 peripheral is built, and `T1DMKDE` is the peripheral in use.

The session crypto and every frame and record codec are the Rust crate
`crates/t1dm-link`, which `T1DMKDE` builds from this checkout by path;
`crates/t1dm-core/src/link.rs` is only its uniffi face, and `:link` reaches it
through the `LinkCodec` port. The GATT UUIDs in `LinkGatt` are the one second
copy, pinned to the crate's `records_golden.json` by `LinkGattGoldenTest`.

ERR_EPOCH, ERR_AUTH and a STATUS epoch mismatch never touch keys: the link shows
the pairing refused and retries at the backoff ceiling. A rotation handshakes on a
separate session and keeps the live keys until the peripheral confirms.

Pairing runs from the Security panel, or on debug builds from the `LINK_*`
broadcasts (`docs/LINK_BLE.md`). A reconnect tries the cached address first, a direct
connect that needs no scan; the scan by name, which the screen-lock suspension
above stops, is the fallback. A live link reads RSSI and STATUS every 15 s; a
failed STATUS read tears the link down and reconnects it (`../SPEC/link.md` §7). Pairings made before multi-device support named no
device and are dropped on first start: re-pair.

## Working with the author on this project

- The phone is a daily driver. It may be disconnected between tasks, never
  mid-task. Say plainly when it is about to be needed.
- Each phase runs as its own multi-agent workflow, by standing preference.
- Never commit a Nightscout URL or secret, a sensor serial, personal thresholds, or
  planning notes. Those belong in gitignored local configuration.
