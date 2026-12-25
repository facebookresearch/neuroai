---
myst:
  heading_anchors: 3
---

# Auto-routing

This document describes how `neuralreport` turns a study's **events** into a
runnable **`StudyValidation`** config with **no hand authoring** — the
"auto-routing" path. It is aimed at contributors who need to add a study, add a
new task/device, or debug why a study routed the way it did. For the overall
package layout see [architecture.md](./architecture.md); for end-user usage see
the [usage guide](usage.md).

---

## 1. When auto-routing runs

Auto-routing runs for every `neuralreport <Study>` invocation **unless** a
hand-authored config is supplied with `--config <file>`. It happens in
`runner.route_study`:

```
Study.run() on ~1 subject     ──▶ events DataFrame
router.classify(events)       ──▶ TaskRoute        (pure, unit-testable)
router.select_data_config(...) ──▶ TOML dict        (dumped to configs/<slug>.toml)
StudyValidation.model_validate ──▶ the run contract
```

The generated TOML is written to `configs/<slug>.toml` on **every** run and
carries an `# AUTO-GENERATED` marker. To customise, copy that file, edit it, and
re-run with `--config`.

The code modules:

| Module | Responsibility |
| ------ | -------------- |
| `router/classify.py` | pure `events → TaskRoute`. Never emits a config. |
| `router/defaults/*.toml` | the **tracked default configs** — one TOML per neural device (`eeg`/`meg`/`ieeg`/`emg`/`fmri`/`fnirs`) and per experimental event type (`image`/`word`/`video`/`audio`/`sentence`/`categorical`/`description`), plus `infra.toml` and `tier.toml`. |
| `router/defaults.py` | cached loader + typed accessors over those TOMLs (`neural`, `event`, `resolve_mesh`, `infra`, `tiers`, `validate_extractor_name`). |
| `router/build.py` | `TaskRoute` / `(device, task) → TOML dict`. Composes the loader's defaults into a full, self-contained study config and keeps the device-vs-head glue. |

The defaults are intentionally **transparent and tracked**: to see or change
what a device/event routes to, read or edit its TOML under `router/defaults/`
rather than hunting through Python. `build.py` still owns the *glue* (which head
runs over which front-end, runtime-injected values like `n_classes`), but the
literal field values come from the TOMLs. The emitted study config is still
**full and self-contained**, so a
dumped `configs/<slug>.toml` remains a reproducible snapshot.

---

## 2. Step 1 — `classify(events) → TaskRoute`

`classify` sniffs two things from the built events: the **neural modality** (the
signal front-end) and the **stimulus structure** (what to predict).

### 2a. Neural modality (device)

`_neural_modality` requires **exactly one** neural event type to be present so
routing is unambiguous, and maps it to a device alias:

| Neural event type | Device |
| ----------------- | ------ |
| `Eeg`, `MneRaw`   | `eeg`  |
| `Meg`             | `meg`  |
| `Ieeg`            | `ieeg` |
| `Emg`             | `emg`  |
| `Fmri`            | `fmri` |
| `Fnirs`           | `fnirs` (raises — no grounded template yet) |
| `Spikes`          | (raises `RouteError` — routed elsewhere) |

No neural events at all → `RouteError`.

### 2b. Stimulus structure (analysis head)

Detection uses a strict **priority order** for the default single-route path:

1. **`Word`**, then **`Image`**, then **`Video`** → discrete embedding.
2. **`Audio`** → continuous embedding.
3. **`Sentence`**, then **`Text`** → static multilingual sentence embedding.
4. **`Stimulus`**, otherwise **`Action`** → description embedding when semantic
   labels qualify; otherwise categorical code classification for 2–40 classes.
   Constant labels and stimulus/response event-role markers are not contrasts.
5. **Subject-level `diagnosis`**, otherwise **`group`** → connectivity-based
   classification when at least two classes are present across subjects.
6. **Otherwise** → metadata-only data quality.

`--all-event-types` opts into one task per supported, usable event type
(`Word`, `Image`, `Video`, `Audio`, `Sentence`, `Text`, `Stimulus`, `Action`)
using the same analysis
heads. A single usable route stays flat, even if an unusable higher-priority
marker is present. With no usable types, the subject-label/metadata fallback
still applies. Categorical/description targets must vary within a subject with
neural recordings on the same timeline; cohort-wide label unions and
recording-free timelines do not create within-subject contrasts. Categorical chance uses the common within-subject class count;
incompatible class counts require a manually specified scoring policy. Task-local
`QueryEvents` filters exclude subjects without that usable target. The light
cohort unions representatives of each route, so a late-only type is retained
(the shared cohort can exceed the usual first-N size). This does not split one
event type into semantic subgroups; hand-authored tasks can use per-task
`events_transforms` for that.

Read-text routes use `HuggingFaceSentence` with
`google-bert/bert-base-multilingual-cased`: one static vector per unit, averaging
its text tokens without neighboring-unit context. Text is retyped to Sentence
only in its task-local chain; existing Sentence annotations are excluded from
that chain so the two targets remain separate. Neither the shared event table
nor sibling tasks are retyped. Only `modality="read"` or unspecified
(`None`/missing) Text/Sentence events qualify; heard, spoken, imagined, typed,
written and caption annotations are
excluded from discovery and each emitted reading-task chain. Split/fold budgets
and representative cohorts use these same reading targets. Subjects need at
least two recording-covered reading targets after duplicate-onset removal;
singletons do not create a route. Emitted chains repeat this shared eligibility
check after retyping/deduplication and retain only subjects meeting the emitted
CV fold budget (minimum two), including subjects unseen by ordinary routing's
small modality sniff. This leaves normal light/full cohort defaults unchanged.
Text/Sentence reports share the Word index column.
This extractor is route-local, not a cross-package shared preset.

The result is a `TaskRoute(device, family, timing, response_type, stimulus_type,
n_classes, label_field)`. `family` is `embedding`, `description`, `categorical`,
`label`, or `none`. Embedding timing is `discrete` or `continuous`.

> **Note on categorical detection.** `_categorical_n_classes` treats
> `Stimulus.code` as a class label only when there are 2–40 distinct finite
> codes (`_MAX_CATEGORICAL_CLASSES = 40`, sized for multiclass BCI paradigms
> such as 12-class Nakanishi / 40-class Wang SSVEP). Higher-cardinality codes
> are assumed to be stimulus *ids* (not labels) — genuine stimulus-embedding
> paradigms surface as `Image` / `Word` types, detected ahead of categorical
> `Stimulus`. A binary code that alternates stim→response every event is
> rejected as an event-role antipattern rather than decoded as trivial
> structure.

---

## CPU and GPU extraction

A shared multi-task tier requests a GPU when a route needs one. CPU-only neuro
and feature extractors explicitly opt out, including per-step overrides and
nested wrapper children. Extractor-specific resource settings remain authoritative;
GPU-backed class defaults are not overridden.

## 3. Step 2 — `select_data_config` / `build_validation_data_config`

`select_data_config` turns the `TaskRoute` into the TOML dict:

- `family == none` → a metadata-only body (data-quality report, no analysis),
  still stamped with `[tier.light]` / `[tier.full]` so `--tier` works.
- `family == embedding` → `task = stimulus_type.lower()` and, importantly,
  **`event_type = route.stimulus_type`** — the concrete detected type is carried
  through so the segmenter triggers on an event the study actually emits.
- `family == categorical` → `task = "categorical"` (event type falls to the
  default `"Stimulus"`); chance level defaults to `1 / n_classes`.

It then calls `build_validation_data_config`, which resolves the **canonical
task** (`_normalize_task`) and fills every per-task default.

### 3a. The canonical task and its defaults

Free-form task aliases resolve to canonical tasks via `_TASK_ALIASES`
(e.g. `speech`/`listening`/`sound` → `audio`; `picture`/`rsvp`/`visual` →
`image`; `oddball`/`p300`/`erp` → `categorical`). Each canonical task has a
static spec and a set of defaults:

| canonical | family | timing | default window | default event type |
| --------- | ------ | ------ | -------------- | ------------------ |
| `image`   | embedding | discrete | `(-0.1, 1.0)` | `Image` |
| `sentence` | embedding | discrete | `(-0.2, 1.0)` | `Sentence` |
| `word`    | embedding | discrete | `(-0.2, 0.6)` | `Word` |
| `audio`   | embedding | continuous | `(-0.2, 0.8)` | `Audio` |
| `categorical` | categorical | — | `(-0.1, 0.8)` | `Stimulus` |

(fMRI/hemodynamic front-ends override the window with the HRF window
`(0.0, 12.0)` regardless of task.) Fast devices take their preset band-pass (see [3c](#3c-device-presets));
fNIRS uses a slow hemodynamic band.

> Each canonical event type has a TOML under `router/defaults/` (`image.toml`, `word.toml`,
> `audio.toml`, `categorical.toml`, plus `video.toml` and `description.toml`)
> that carries the routing **taxonomy** read via `defaults.event(...)` — its
> `family` / `timing` / `stimulus`, `window`, `event_type`, plus a few
> leaf scalars (`decoding_time_decimation`, `video.toml`'s `chunk_*`,
> `audio.toml`'s `n_mels` and its curated `[encoding_options.trf]`). The concrete
> `extractor` / `model` / `scoring` / `decoding` (+ `encoding`) blocks are built
> programmatically in `build.py` (keyed by family/stimulus), which also injects
> the runtime-dependent values (e.g. `n_classes`, `chance_level`, the concrete
> detected `event_type`).

The default event type is a **fallback only**: `evt = event_type or
_DEFAULT_EVENT_TYPE[canon]`. The embedding auto-route always passes an explicit
`event_type`, so the default is exercised by (a) the categorical route and (b)
direct/manual callers of `build_validation_data_config(task=...)` that don't
pass one (tests, `--config` generation helpers, the public API).

### 3b. Device front-end vs analysis head (two orthogonal axes)

The config is assembled from two independent choices:

- **Device front-end** (`_neuro_frontend`, keyed by device): *fast-neural*
  (EEG/MEG/iEEG/EMG) uses an epoch-locked window and adds an `[evoked]` +
  `[sensor_3d]` section; *hemodynamic* (fMRI) uses the HRF window + a surface
  projector and has no evoked section. The fast/fNIRS `frequency`, `clamp` and
  `baseline` policy are read **per device** from the device TOML
  (`_DEVICE_FREQUENCY` / `_DEVICE_CLAMP` / `_DEVICE_BASELINE`), so each neural
  type is independently editable. A device TOML that declares a fixed `baseline`
  window (e.g. `ieeg.toml`'s `[0.0, 0.2]`) uses it verbatim for every route;
  devices without one fall back to the epoch's pre-onset slice `(0.0, -start)`.
  An explicit `frequency` kwarg still overrides the device rate.
- **Analysis head** (keyed by family/stimulus): the extractor / model / scoring
  and the `[decoding]` (+ `[encoding]`) steps.

### 3c. Device presets

The fast front-ends, the default fMRI front-ends and the image embedding start
from shared presets: the team's common preprocessing configs, identified by id,
so reports share their preprocessing cache with every other project using them.
Each preset's values come from `neuralset.presets` and are read with
`defaults.preset(id)`; a device TOML's
`preset = "<id>"` selects its front-end. Keep the values as they are: changing a
field that enters the cache uid moves reports off the shared cache.

A preset config caches under the report's cache dir like any other config
(`--cache-dir`, default `NEURALREPORT_CACHE_DIR`): pointing it at the team's
shared cache folder reuses the entries every other project computed for the same
preset. Its infra is the tiers'.

| device | preset | extractor | picks | rate (Hz) | band-pass (Hz) | notch (Hz) | other |
| ------ | ------ | --------- | ----- | --------- | -------------- | ---------- | ----- |
| EEG | `eeg_100hz` | `EegExtractor` | `eeg` | 100 | 0.1–40 | 50, 60 | |
| MEG | `meg_100hz` | `MegExtractor` | `mag`, `grad` | 100 | 0.1–40 | 50, 60 | `compensation_grade = 3` (CTF), `apply_sss = "maxshield"`, `allow_maxshield` |
| iEEG | `ieeg_250hz` | `IeegExtractor` | `seeg`, `ecog`, `dbs` | 250 | 0.1–100 | 50, 60 | |
| EMG | `emg_500hz` | `EmgExtractor` | `emg` | 500 | 20–180 | 50, 60 | |

All four use a `RobustScaler`, no baseline, and cache as float16 (`store_dtype`; reads return float32) in the preset. Its `clamp = 20`
is then replaced by the device TOML's `clamp` (5), and the epoch `baseline` is
added as described in 3b; both are excluded from the cache uid, so the shared
entry stays the preset's. The device TOML's top-level `frequency` (20 Hz) is the
analysis rate: decoding's `time_decimation` is scaled by the preset rate over it,
so training sees as many time points as at 20 Hz.

| route | preset | config |
| ----- | ------ | ------ |
| fMRI surface (`--projection fs5` / `fsaverage5`) | `fmri_fs5` | `FmriExtractor`, `SurfaceProjector(mesh="fsaverage5", spatial_downsampling="mean")`, `offset = 0`, native rate, float16 cache |
| fMRI volumetric source (default, or `--projection schaefer1000`) and connectivity | `fmri_schaefer1000` | `FmriExtractor`, `AtlasProjector` (Schaefer 2018, 1000 ROIs, 2 mm, `resampling_target = "labels"`), `offset = 0`, native rate, float16 cache |
| image embedding | `image_dinov2_large` | `HuggingFaceImage`, `facebook/dinov2-large`, `layers = 2/3`, mean token aggregation, `batch_size = 128`, fast processor (`use_fast`, no rescale) |

An explicit `frequency` or `bandpass` (the `build_validation` / `route_study`
arguments) overrides the preset's rate
or band: the preset is the default, and an explicit value is intentional. Such a
report caches on its own entry instead of the shared preset's. A hand-written
TOML passed with `--config` skips routing altogether, so its values are used as
written.

An fMRI route with an explicit rate, another mesh or projection, or
`from_space="auto"` builds its own config instead of selecting a preset.

Two of the head's values are additionally **device-aware**, read per device from
the device TOML in the same style as `_DEVICE_BASELINE` (a device TOML that omits
the key falls back to the head default):

- **Video `ChunkEvents` clip size** (`_DEVICE_CHUNK`): long movies are chunked
  before embedding. Fast electrophysiology keeps `video.toml`'s default
  `max_duration = 2.0` / `min_duration = 1.0`; hemodynamic devices declare
  `chunk_max_duration = 60.0` / `chunk_min_duration = 30.0` (in `fmri.toml` /
  `fnirs.toml`) because the slow BOLD/haemodynamic response needs much longer
  clips. With `tiling="max"`, the router deep-copies the transform and
  overrides only the two durations, so the cached defaults are never mutated.
- **TRF lag window** (`_DEVICE_TRF_WINDOW`): when `speech_encoding="trf"` is
  selected for the continuous heard-audio head, the TRF `tmin`/`tmax` default to
  the **device's own analysis `window`** for hemodynamic front-ends (fMRI
  `[0.0, 12.0]`, fNIRS `[-2.0, 15.0]`) so the lag scan matches the device
  response timescale; fast devices keep `audio.toml`'s `[-0.2, 0.5]` fallback.
  The device window is the single source of truth (read from the device TOML, not
  hard-coded), and the `trf` dict is deep-copied before patching. When any delay
  rounds to a nonzero sample, each training fold and each test query can select
  only one continuous segment. The encoding `train_query` and `test_query` apply
  before this check. Use `stepwise_mapper` for lagged analysis across multiple
  segments.
- **Stepwise lag pairing:** `stepwise_mapper` pairs samples within each segment,
  then pools the valid pairs for fitting and scoring. Each segment must have at
  least two pairs at every requested lag. The lag axis reports distinct shifts
  on the actual sample grid; fMRI heard-audio reports response latency and
  retains the signed design shift separately. Segment-local pairing does not
  make the split a recording holdout: outside fMRI heard-audio, the default
  audio split groups by stimulus file.

| head | extractor(s) | model | scoring | encoding |
| ---- | ------------ | ----- | ------- | -------- |
| image | `HuggingFaceImage` (DINOv2) | `RidgeCV` | Pearson r | epoch-locked |
| word  | decode `WordFrequency`; encode `SpacyEmbedding` | `RidgeCV` | Pearson r | epoch-locked (diff. features) |
| audio (continuous) | `MelSpectrum` (log-Mel, `n_mels=40`) | `RidgeCV` | Pearson r | `stepwise_mapper` (lag-scan) |
| categorical | `LabelEncoder` on `event_type`/`field` | `RidgeClassifierCV` | Balanced accuracy | — |

The **same head runs over either front-end**, so e.g. image decoding is
identical for EEG and fMRI — the cleanest design property of the router.

### 3d. Tiers

Routed configs always emit `[tier.light]` (few participants, fast iteration) and
`[tier.full]` (all participants). Both use `cluster = "auto"`; Slurm is
selected when available, otherwise execution is local. `default_tier` is `light`. CLI
flags (e.g. `--cluster local`) still win.

The compute defaults are themselves tracked TOMLs: `infra.toml` holds the base
`[infra]` block (`cluster = "auto"`, walltime, memory, cpus; no partition, which
is resolved per job at build time) and `tier.toml` holds
the tier overlays plus `default_tier` and `light_n_subjects`. `build._default_slurm_infra`
reads `infra.toml` (adding `gpus_per_node` at run time) and `_default_tiers`
reads `tier.toml`, formatting the `light` query/description with the effective
subject count.

---

## 4. The event-type / trigger contract (important)

The single most load-bearing field the router chooses is **`event_type`**. It
becomes the segmenter trigger downstream:

```
Segmenter(trigger_query = f'type=="{validation.event_type}"', ...)
```

If `event_type` names a type the study does **not** emit, the trigger matches
zero rows and the run fails deep inside a SLURM worker with:

> `RuntimeError: the trigger query: type=="..." led to an empty set.`

**Therefore `event_type` must always be a real, emitted event type.** Two rules
enforce this:

1. `classify` reports the *concrete detected* type (e.g. `Audio`), and
   `select_data_config` carries it through as `event_type` rather than letting it
   collapse to a per-task label.
2. `_DEFAULT_EVENT_TYPE` values are all real event classes in the neuralset
   taxonomy (`Image`, `Word`, `Audio`, `Stimulus`) — there is **no** `Speech`
   event type. The canonical heard-audio task is therefore named `audio` (not
   `speech`), and its default event type is the real `Audio` class.

> **Worked example — `He2025Vocalmind`.** This study emits `Ieeg`, `Stimulus`,
> and `Audio` but no `Word`, so it is the first study to exercise the
> continuous-`Audio` branch. Historically the router collapsed the detected
> `Audio` type to a `"Speech"` default (a family label with no matching event),
> producing `trigger_query='type=="Speech"'` → empty set. The fixes above make
> it route to `type=="Audio"`, which matches the emitted audio events. (The
> canonical task was later renamed `speech` → `audio` to match this reality;
> `speech`/`listening`/`sound` remain accepted input aliases.)

---

## 5. Selecting options and overriding the router

There are two distinct ways to influence the output, by design:

### 5a. Selecting a curated / registered option (routing stays on)

These knobs **select which default is used** — they do not hand-set arbitrary
fields — so the output is still a clean, auto-generated config. They are exposed
on `route_study` / `select_data_config` / `build_validation_data_config` and on
the CLI:

| Knob | CLI flag | What it selects | Bounds |
| ---- | -------- | --------------- | ------ |
| `fmri_projection` | `--projection` | the fMRI atlas or surface, independent of `--tier` | `schaefer1000` (volumetric default), `schaefer100`, `fs5` (alias of `fsaverage5`), or a curated `fsaverage3`–`fsaverage7` mesh; surface-only sources cannot use a volumetric atlas or upsample |
| `mesh` | `--mesh` | the fMRI surface mesh projected onto | **curated**: a mesh declared in `fmri.toml` `[mesh.*]` (`fsaverage3`→1284 … `fsaverage7`→327684); unknown names raise `RouteError` |
| `embedding` | `--embedding` | the stimulus-embedding model/extractor | **open**: a `model_name` string swaps the model on the default extractor; a dict deep-merges. The resulting extractor `name` must be a neuralset-registered extractor (`defaults.validate_extractor_name`); field-level validation is left to neuralset |
| `speech_encoding` | `--speech-encoding` | continuous heard-audio encoding step | **curated**: `stepwise_mapper` (default) or `trf` (temporal response function, from `audio.toml`'s `[encoding_options.trf]`; its `tmin`/`tmax` default to the device analysis window on hemodynamic devices — see `_DEVICE_TRF_WINDOW`) |

Neural device front-ends and the fMRI mesh are a **closed, curated** set
(unknown device/mesh raises); embeddings are **open** (any neuralset extractor).
These flags are ignored by routes they don't apply to (e.g. `--mesh` on an EEG
study). `--projection` cannot be combined with `--config`, and conflicting
`--projection` / `--mesh` selections are rejected rather than silently ignored.
Volumetric fMRI must identify an MNI-registered source before the router applies
Schaefer or fsaverage projections. `T1w`, scanner-native, and unspecified
`custom` volumes raise `RouteError`: grid resampling does not register anatomy.
Use a known MNI source or a hand-authored, scientifically validated `--config`
for custom-space analysis. Projection-free metadata reports remain supported.
MNI volumes default to Schaefer-1000; surface-native data stays on its native
mesh capped at fsaverage5, and already-reduced datasets remain unprojected.
Both light and full tiers retain the selected projection. Reports include the
projection token **and** timestamp, so the two representations coexist.

For example, with the usual study/output/cache options:

```bash
python -m neuralreport validate Bellec2024Mario --projection schaefer1000 --tier light
python -m neuralreport validate Bellec2024Mario --projection fsaverage5 --tier light
```

`--all-event-types` inspects the full requested cohort before building tasks;
an explicit `--query` narrows discovery and analysis together. This opt-in scan
can load more timelines than the default single-route sniff, even for light-tier
analysis. It routes each supported type actually present to a task. Light-tier
selection includes usable representatives for every discovered route instead of
blindly keeping only the first participants; the shared light cohort may be
larger than the ordinary first-N sample. This representative selection applies
only to complete requested-cohort multi-event routing. The ordinary one-subject
modality sniff does not narrow validation: light keeps its normal first-N query,
and full remains unrestricted.
A study with video plus stimulus and action descriptions can get a separate task
for each event type. Those routes use Pearson correlation with embedding targets. They do
not automatically perform button classification. A genuine categorical-code
route uses `LabelEncoder`, balanced `RidgeClassifierCV`, and corrected
`BalancedAccuracy`. Each task retains its individual report. Multi-task
`--all-event-types` CLI runs additionally assemble a tabbed report from those
same snapshots, without re-running analysis. The combined report's verdict
covers every task; missing results prevent an otherwise-OK verdict.
See [multitask-reports.md](./multitask-reports.md).

### 5b. Full override (routing off)

- **Full override:** copy `configs/<slug>.toml`, edit, and run
  `neuralreport --config <file>` without positional study names. The config
  supplies `study_name`; auto-routing is skipped, so its values take precedence.
- **Targeted override (programmatic):** `build_validation_data_config` accepts
  explicit `event_type`, `window`, `bandpass`, `field`, `chance_level`, etc.,
  which win over the per-task defaults.
- **Per-task event filters:** `TaskConfig.events_transforms = None` inherits the
  study-level transforms. A list replaces them for that task; `[]` explicitly
  clears them. Transforms run before segmentation, so a `QueryEvents` filter
  can select a task's subset without changing its sibling tasks.

---

## 6. Quick reference — where routing lives

| Concern | Location |
| ------- | -------- |
| modality → device | `classify._NEURAL_MODALITY_TO_DEVICE` |
| stimulus priority order | `classify.classify` |
| categorical class detection | `classify._categorical_n_classes` |
| continuous stimulus set | `classify._CONTINUOUS_STIMULUS` (`{Audio}`) |
| task aliases | `build._TASK_ALIASES` |
| per-device front-end defaults | `router/defaults/<device>.toml` (via `defaults.neural`) |
| shared presets | `neuralset/presets/presets.yaml` (via `defaults.preset`) |
| per-event routing taxonomy (window/event-type + `n_mels`/`chunk_*`/`decoding_time_decimation`/TRF) | `router/defaults/<event>.toml` (via `defaults.event`); the extractor/model/scoring/decoding blocks are built in `build.py` |
| curated fMRI meshes | `router/defaults/fmri.toml` `[mesh.*]` (via `defaults.resolve_mesh`) |
| compute defaults (infra / tiers) | `router/defaults/infra.toml`, `router/defaults/tier.toml` (via `defaults.infra` / `defaults.tiers`) |
| embedding-name validation | `defaults.validate_extractor_name` (neuralset `BaseExtractor._CLASSES`) |
| device → extractor | `build._DEVICE_EXTRACTOR` (derived from the device TOMLs) |
| head/chain assembly + glue | `build.build_validation_data_config` |
| route → config | `build.select_data_config` |
| trigger consumption | `builders.py` (`Segmenter(trigger_query=...)`), raised in `neuralset/dataloader.py` |
