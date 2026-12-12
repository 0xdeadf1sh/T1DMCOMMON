# T1DM suite — shared working rules

## Start here

**You are running in `T1DMCOMMON`, which is not where the work happens.** This
repository holds the specifications and rules the suite shares. The software
lives in sibling checkouts, one directory up:

```
../T1DMSIM      ../T1DMAI      ../Polyphemus      ../T1DMKDE
```

Before doing anything in a project, read, in this order:

1. This file, and `SPEC/invariants.md` for any shared concept you will touch.
2. `../<PROJECT>/README.md` — what it is and how it is built and run.
3. `../<PROJECT>/CLAUDE.md` — its local rules.
4. `../<PROJECT>/.claude/skills/` — its skills. Several are **mandatory gates**;
   read their descriptions before you start.
5. `../<PROJECT>/docs/` — its interface documentation. Several of those files are
   **stubs**: the specification they name lives in `SPEC/` here, and the stub
   carries only what is local to that project. Follow the pointer; do not
   reconstruct the specification from the stub.

| Project | `CLAUDE.md` | Skills | `docs/` |
| --- | --- | --- | --- |
| `../T1DMSIM` | yes | — | `math.md` |
| `../T1DMAI` | yes | — | `INFERENCE.md` → `SPEC/inference.md` |
| `../Polyphemus` | yes | `android-device-testing`, `publish-audit`, `terse-ui-text` | `CGM.md`; `INFERENCE.md` → `SPEC/inference.md`; `LINK_BLE.md` → `SPEC/link.md` |
| `../T1DMKDE` | yes | `kde-apply` | — |

`CGM.md` must **never** be promoted here, in any part: see *What must never enter
this repository*.

`Polyphemus`'s skills are mandatory gates in their own right, and its build and
branch discipline live in its `CLAUDE.md` rather than here.

Write only to the project you were asked to change. Read the others freely.

## Project memories — load them on demand

Each project keeps its own memory directory, outside its repository:

```
~/.claude/projects/-home-omar-Desktop-<PROJECT>/memory/
```

Starting here means **only this repository's memory is loaded automatically**.
Every sister project's memory is invisible until you read it, and some of it is
load-bearing — that the model consumes carbohydrate as an appearance curve rather
than a delivery schedule lives in a memory, not in any source file.

**On demand, not in bulk.** Each directory has a `MEMORY.md` index, one line per
memory. Read the index and open only the entries your task touches. There are
more than twenty for `Polyphemus` alone.

Three cautions:

- **A memory records what was true when it was written.** It is not verified
  against the code. If one names a file, a constant, a device, or a decision,
  confirm it still holds. Where a memory and this specification disagree, this
  specification wins; where a memory and the code disagree, the code wins and the
  memory is a defect.
- **Some projects have memories under an older path encoding**, left behind when
  the checkout moved. `Polyphemus` and `T1DMSIM` both have a second directory
  under `-home-omar-<PROJECT>/`, largely superseded and in places contradicting
  the current set. Prefer the `-home-omar-Desktop-` directory.
- **Do not write a shared fact into a memory.** A memory is local, private and
  unversioned. A fact true for more than one project belongs in `SPEC/`.

## The four repositories, and how they differ

Two are **active** — running software that holds a patient's live record:

| Repository | Role | Language |
| --- | --- | --- |
| `Polyphemus` | The Android app. Reads the CGM, runs inference on device, owns the patient's data. | Kotlin + Rust |
| `T1DMKDE` | A Plasma wallpaper, a panel widget, and their BLE daemon. Shows what the phone pushes over the link. | Rust + QML |

Two are **passive** — offline tooling, run by hand, not part of any running
system:

| Repository | Role | Language |
| --- | --- | --- |
| `T1DMSIM` | Behavioural simulator. Generates the synthetic traces the model pretrains on. | Python |
| `T1DMAI` | Training and ExecuTorch export. Produces the model artifact and its descriptor. | Python |

This governs how strongly each shared fact binds. A disagreement that reaches
`Polyphemus` or `T1DMKDE` at run time is a live defect: it misreads, misstores or
misdisplays a patient record. One confined to the passive repositories surfaces at
the next training or export run, where a human is present.

## The rule that matters

**Never create a second copy of a shared fact.**

Every divergence this suite has suffered began as a local copy: a constant
inlined "just here", a contract document duplicated into a second repository, a
numeric routine ported rather than shared. Both copies were correct on the day
they were written and stopped agreeing later, silently, because nothing was
watching.

If a value, formula, or contract is defined under `SPEC/`, reference it. Do not
restate it, re-derive it, or re-hardcode it. If you find an existing duplicate,
report it rather than adding a third.

**Specifications are single-copy, and that is checked.** `SPEC/invariants.md`,
`SPEC/inference.md`, `SPEC/cache.md`, `SPEC/link.md` and `SPEC/zoo.md` exist here
and nowhere else. A project
that needs one keeps a **stub** at the path its readers expect, naming this
document, pointing at the sibling checkout, and carrying only what is local to
that project. Never restore a copy.

```
scripts/check-no-copies.sh          # 0 = clean, 1 = a copy exists
```

`check-no-copies.sh` fingerprints each specification with a handful of its own
sentences and scans the four sibling checkouts, so it catches a copy under any
filename, and a specification pasted into a source comment as readily as into a
document. Editing a fingerprinted sentence silently disarms that fingerprint —
change the script in the same commit. Run it before you finish anything that
touched `SPEC/` or a project's `docs/`.

## Keeping this repository true

A stale specification is worse than none: it is trusted, read first, and sends
the next agent to change working code to match something no longer true.

**Drift flows back here.** A change in a sister project that falsifies anything in
this repository obliges an update to this repository, in the same task. That
includes a `SPEC/` invariant the change contradicts, a `PROJECTS/` entry it
outdates, a deviation it resolves, and an open question it answers.

If the correction is not yours to make — you were asked to work in one repository
and the truth now lives in another — say so explicitly and name the file and the
claim. An unreported staleness is indistinguishable from a fact.

**State what is true now.** Every file here describes the suite as it stands, in
the present tense. When an implementation catches up with the specification,
**delete** the entry: do not annotate it "Resolved", do not leave the old
behaviour beside the new one, and do not narrate what changed. The same holds for
prose: describe the mechanism in place, not the one it replaced — unless the
superseded design is still on disk and could be reached by mistake, in which case
it is a live trap and belongs here as one.

## Concepts governed by SPEC/

Changing any of these in one repository obliges you to check its counterparts:

| Concept | Written in | Binds |
| --- | --- | --- |
| The five-minute grid, timestamps | `SPEC/invariants.md` §1 | all four |
| `tz_offset` | `SPEC/invariants.md` §2 | `T1DMSIM`, `T1DMAI`, `Polyphemus` |
| Physiologic units, scales, sign conventions | `SPEC/invariants.md` §3 | all four |
| The two risk spaces | `SPEC/invariants.md` §4 | `T1DMSIM`, `T1DMAI`, `Polyphemus` |
| Meal-appearance and insulin-action curve mathematics | `SPEC/invariants.md` §5 | `T1DMSIM`, `T1DMAI`, `Polyphemus` |
| Quantile levels and order, horizon, circadian bins | `SPEC/invariants.md` §6, `SPEC/inference.md` | `T1DMAI` → `Polyphemus` → `T1DMKDE` |
| The metric levels, band projection, CG-EGA anchoring | `SPEC/invariants.md` §6.1–6.3 | `T1DMAI` ↔ `Polyphemus` |
| The model descriptor format, graph cut, decode | `SPEC/inference.md` | `T1DMAI` → `Polyphemus` |
| The pretraining cache: row geometry, tail arms, doses, meta keys | `SPEC/cache.md` | `T1DMSIM` → `T1DMAI` |
| The conformal band correction — its apply AND its fit | `SPEC/inference.md` §8.4 | `T1DMAI` ↔ `Polyphemus` |
| The link: pairing, session crypto, record layouts | `SPEC/link.md` | `Polyphemus` → `T1DMKDE` |
| The zoo descriptor, window inputs, conformal band offsets | `SPEC/zoo.md` | `T1DMAI` → `Polyphemus` |

Anything on that list is a cross-repository change. Read
`skills/shared-contract-change` before touching it.

## Safety stance

All four projects are research artifacts and advisory only. None is a medical
device; none is clinically validated. No component may actuate insulin delivery.
Every repository carries a disclaimer to this effect in its README — keep them
consistent in substance, and never weaken one.

Where a calculation could mislead if wrong, prefer failing closed — withholding a
number — over showing a value you cannot justify.

## What must never enter this repository

`T1DMCOMMON` is public. Some of its consumers are not: `Polyphemus`'s `private`
branch is unpublished, backed up only to a private GitHub repository, and its
`docs/CGM.md` documents reverse-engineered CGM
sensor-control protocol. That repository has twice had to be deleted after private
content reached GitHub.

`polyphemus-server` (`../polyphemus-server`), the private backend of Polyphemus
(the Android app), is a private repository; nothing from it may enter
`T1DMCOMMON`.

Read `skills/common-boundary` before adding a file. Never move here:

- sensor-control protocol, activation, bonding, or session-key material
- device identifiers, serial numbers, or MAC addresses
- real patient data, screenshots of it, or anything derived from it
- credentials, tokens, keys, or private network addresses

Synthetic data and published clinical formulae are fine. When uncertain, leave it
in the repository that owns it and reference it from there.

## Working across repositories

The sister repositories are checked out beside each other. Read them freely;
write only to the one you were asked to change. A change to another repository is
a separate, explicit task — report what it needs instead of reaching into it.

### Polyphemus has two branches, and most work belongs on both

`Polyphemus` keeps `main` and `private`. Both carry the reverse-engineered
connected-session work — the connected sources and the session crypto. One thing
separates them: `private` reads a sensor past its rated life; `main` shows the
sensor expired, stores and alarms on nothing past expiry, and carries no in-app
reset. `main` is published to `origin`; `private` is never published, and is pushed
only to the private backup remote `personal`, as `private`. `.git/hooks/pre-push`
matches that backup by URL and lets it take `private` alone, ungated. Every other
remote takes `main` alone, after `private`'s `scripts/check-no-reset.sh` and
`scripts/publish-audit.sh` pass on the pushed commit: no commit of `main` may carry
the sensor reset, a `docs/CGM.md` beyond the advert-only copies already public, or
a real sensor serial or account ID. `docs/CGM.md` is tracked on `private`; on `main` it is a
gitignored local file.

**Unless a change touches that expiry seam, it lands on both branches.** A
forecast fix, a UI change, a calculator rail, a schema migration, a dependency
bump, a specification-driven correction: all of it. The branches are synced by
hand, so nothing will notice for you.

Apply the change to each branch **deliberately** — as its own commit on each —
rather than merging or cherry-picking across the seam; a careless merge is how
private content reached a then-pushable `main`, twice. When you cannot land both
halves in one task, say which branch has the change and which does not.
