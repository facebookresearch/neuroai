---
myst:
  heading_anchors: 3
---

# Using NeuralReport

## Setup: environment variables

neuralreport has no site-specific defaults: where studies are read from, where
reports are written, and how jobs are scheduled all come from the environment.
Set these once (e.g. in your shell rc) before running a validation:

| Variable | Purpose | When unset |
|---|---|---|
| `NEURALSET_STUDY_FOLDER` | Root folder of the study data | `--study-folder` is required |
| `NEURALREPORT_OUTPUT_DIR` | Where reports are written (the shared corpus) | `--output-dir` is required |
| `NEURALREPORT_CACHE_DIR` | exca cache (event parquet, figures) | `<output-dir>/.cache` |
| `NEURALREPORT_DEFAULT_CLUSTER` | Execution backend: `slurm`, `auto` (SLURM where `sbatch` is reachable, else a capped local process pool), `local` | Runs in-process |
| `NEURALREPORT_DEFAULT_SLURM_PARTITION` | Partition for CPU-only jobs | SLURM's default partition |
| `NEURALREPORT_DEFAULT_SLURM_QOS` | QOS for CPU-only jobs | SLURM's default QOS |
| `NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION` | Partition for jobs that request a GPU | The CPU partition |
| `NEURALREPORT_DEFAULT_SLURM_GPU_QOS` | QOS for jobs that request a GPU | The CPU QOS |
| `NEURALREPORT_DEFAULT_SLURM_ACCOUNT` | Account every job is charged to | Your SLURM default account |
| `NEURALREPORT_TIMELINES_CLUSTER` | Where timelines load: `auto` (SLURM once enough are missing, else the local pool), `local`, `slurm` | `auto` |
| `NEURALREPORT_TIMELINES_SLURM_MIN` | Missing timelines at which `auto` loads them on SLURM | `256` |
| `NEURALREPORT_WORKER_MEM_GB` | Memory budgeted per local pool worker, against the cgroup limit (or available memory with the `resources` extra, `psutil`) | `3` |

```bash
export NEURALSET_STUDY_FOLDER=/path/to/studies
export NEURALREPORT_OUTPUT_DIR=/path/to/shared/neuralreports
export NEURALREPORT_CACHE_DIR=$NEURALREPORT_OUTPUT_DIR/.cache

# Only on a SLURM cluster:
export NEURALREPORT_DEFAULT_CLUSTER=slurm
export NEURALREPORT_DEFAULT_SLURM_PARTITION=cpu        # CPU-only jobs
export NEURALREPORT_DEFAULT_SLURM_QOS=cpu_qos
export NEURALREPORT_DEFAULT_SLURM_GPU_PARTITION=gpu    # jobs requesting a GPU
export NEURALREPORT_DEFAULT_SLURM_GPU_QOS=gpu_qos
export NEURALREPORT_DEFAULT_SLURM_ACCOUNT=my_account   # optional

# Optional dispatch tuning (defaults shown):
# export NEURALREPORT_TIMELINES_CLUSTER=auto     # auto | local | slurm
# export NEURALREPORT_TIMELINES_SLURM_MIN=256    # missing timelines before auto uses SLURM
# export NEURALREPORT_WORKER_MEM_GB=3            # memory budget per local pool worker
```

See "Where work runs" in [Architecture](architecture.md#where-work-runs) for which
stage runs on the driver and which on SLURM.

- **Output and cache.** Point `NEURALREPORT_OUTPUT_DIR` at your report
  directory. By default the cache is `<output-dir>/.cache`; an external cache
  is optional and configured with `--cache-dir` / `NEURALREPORT_CACHE_DIR`.
  Its resources use virtual `_cache/` URLs served by `neuralreport serve`;
  an ordinary static server needs that mapping or a materialized export tree
  (see [Caching](#caching)). Cache paths, team presets, and cluster placement
  belong to the calling application or environment, not this URL mapping.
- **SLURM placement.** Partition, QOS, and account are resolved per job, so
  configs (including routed TOMLs) stay site-agnostic. CPU-only jobs and jobs
  that request a GPU resolve separately, because many clusters keep GPUs in
  dedicated partitions with their own QOS; the router requests a GPU only for
  routes that run a torch model. Clusters that run both on one partition can
  set just the CPU variables. A QOS must be valid for its partition.
- **Overrides.** Every variable has a per-run flag (`--study-folder`,
  `--output-dir`, `--cache-dir`, `--cluster`, `--slurm-partition`,
  `--slurm-qos`, `--slurm-account`); an explicit flag or `[infra]` value
  applies to every job of the run and always wins. `--slurm-gpu-partition` /
  `--slurm-gpu-qos` (or `slurm_gpu_partition` / `slurm_gpu_qos` in `[infra]`)
  override only the jobs that request a GPU, leaving CPU-only jobs on their
  own placement. `--dry-run` prints the placement CPU-only and GPU jobs will
  get.

## How to run a validation

By default the CLI **auto-routes** each study: it builds the study's events,
classifies them (see [Auto-routing](#auto-routing-a-config)), dumps the generated
TOML **next to the report** in the output dir (never into the repo), and runs it.
`validate` is the *implicit* subcommand, so `neuralreport <study>` is shorthand
for `neuralreport validate <study>`. Study names are matched
**case-insensitively**, so both `Grootswagers2022Human` and
`grootswagers2022human` resolve correctly:

```bash
# Activate the environment where NeuralReport is installed before running these examples.

# Auto-route + generate an HTML report (writes <output-dir>/configs/grootswagers2022human.toml):
neuralreport Grootswagers2022Human

# Run a standalone config directly, bypassing routing (e.g. re-run a routed dump):
neuralreport --config my_config.toml

# Batch: run several studies in one go (progress bar over the list):
neuralreport Grootswagers2022Human Allen2022Massive

# Batch: preview the plan without running anything:
neuralreport Grootswagers2022Human Allen2022Massive --dry-run

# Batch in parallel: fan studies out as concurrent `neuralreport validate`
# subprocesses (one crash never aborts the batch), 8 at a time, with a
# per-study log under --log-dir and an ok/empty/failed roll-up at the end:
neuralreport Grootswagers2022Human Allen2022Massive --jobs 8

# Multi-task studies (hand-authored config with [tasks.<name>] tables):
# run every task sequentially ...
neuralreport --config duan2026omniieeg.toml
# ... or run a single named task (handy for parallel dispatch):
neuralreport --config duan2026omniieeg.toml --task hfo

# Serve the output dir over HTTP (rebuilds index.html first by default);
# uses NEURALREPORT_OUTPUT_DIR since it's already set above, or pass
# --output-dir explicitly to serve a different location:
neuralreport serve
neuralreport serve --output-dir /path/to/other/neuralreports --port 8000
```

`neuralreport validate ...` and `python -m neuralreport validate ...` work too.

> Routed configs default to `light` (a subset of subjects). Use `--tier full`
> for all subjects. Routed tiers use `cluster = "auto"`: Slurm when `sbatch`
> is available, otherwise bounded local execution. Explicit placement flags
> take precedence.

> The router selects one task by default. Use `--all-event-types` to route
> multiple event types into a tabbed report, or use `[tasks.<name>]` tables
> in an authored config for explicit task definitions.

The output and cache directories (and SLURM placement) come from the
environment; see [Setup: environment variables](#setup-environment-variables).

### CLI options

`validate` (the implicit subcommand; see [Auto-routing](#auto-routing-a-config))
takes:

| Option | Purpose |
| --- | --- |
| `study` (positional) | One or more study names (case-insensitive). Pass several to run a batch. Omit only with `--config`. |
| `--config` | Path to a standalone validation TOML (with a top-level `study_name`). Runs it directly, bypassing routing (e.g. to re-run a routed dump). Repeatable; mutually exclusive with study names. |
| `--output-dir` | Report output dir. Defaults to `NEURALREPORT_OUTPUT_DIR`; required otherwise. |
| `--cache-dir` | Cache dir. Defaults to `NEURALREPORT_CACHE_DIR`, else `<output-dir>/.cache`. |
| `--study-folder` | Root folder for study data (default: auto-detect via `NEURALSET_STUDY_FOLDER`). |
| `--task` | Run only the named `[tasks.<name>]` task (single-study runs only). When omitted, all tasks run sequentially. |
| `--tier` | Apply a `[tier.<name>]` overlay (e.g. `light`, `full`) from the config. Changes only scope (query) + compute (infra, decoding `time_decimation`), never the science. Omit to use the config's `default_tier` (routed configs: `light`), else the base config. |
| `--query` | Pandas query to pre-filter timelines, e.g. `'subject_index < 1'`. |
| `--cluster` | exca execution backend (`auto`, `slurm`, `local`). Defaults to `NEURALREPORT_DEFAULT_CLUSTER`; with neither, the config's own `cluster` applies (routed tiers: `auto`, see the note above; a config without one runs in-process). Propagates to the neuro/feature extractors and `SlidingWindow`. |
| `--slurm-partition` | SLURM partition (only used with `--cluster slurm`). |
| `--slurm-qos`, `--slurm-account`, `--slurm-gpu-partition`, `--slurm-gpu-qos` | SLURM placement overrides; see [Setup: environment variables](#setup-environment-variables). |
| `--slurm-time-min` | SLURM wall-time in minutes (maps to exca `timeout_min`; only with `--cluster slurm`). |
| `--slurm-gpus-per-node` | GPUs to request per SLURM worker (maps to exca `gpus_per_node`; only with `--cluster slurm`). |
| `--slurm-constraint` | SLURM node feature constraint (e.g. `volta32gb`; only with `--cluster slurm`). |
| `--mode` | Cache mode passed through to exca (`cached` default, `retry`, `force`, `read-only`). `cached` reuses the cache and computes only misses; `retry` recomputes only entries that previously errored (useful after fixing a bug); `force` ignores the cache and recomputes everything; `read-only` never computes and raises on a cache miss. Use `--mode force` after changing study source code. |
| `-j`, `--jobs` | Number of studies to validate concurrently (default `1`, in-process/sequential). With `>1`, each study runs as its own `neuralreport validate` subprocess with a per-study log under `--log-dir` and an ok/empty/failed roll-up; cannot combine with `--config`. |
| `--dry-run` | Print the plan (per study: effective tier and query, resolved compute, output paths; with `--jobs > 1`, also the subprocess commands), then exit without running anything. |
| `--log-dir` | Parallel mode (`--jobs > 1`) only: directory for per-study logs (default: `<output-dir>/logs`). |
| `--build-index` / `--no-build-index` | Rebuild `index.html` once at the end of the batch (on by default). The per-report records are always written, so the index can be regenerated later with `neuralreport index`. |
| `--log-file` | Path for the run log. Defaults to `<output-dir>/logs/validate-<timestamp>.log`. |
| `--no-log-file` | Disable the run log file (console logging still applies). |
| `--all-event-types`, `--projection`, `--mesh`, `--embedding`, `--speech-encoding` | Auto-routing options; see [Auto-routing](auto-routing.md#5-selecting-options-and-overriding-the-router). Not used with `--config`. |
| `--network-atlas` | fMRI encoding network breakdown: `cabnp` (the bare flag) or `yeo17`. Schaefer routes use CAB-NP by default; other routes have none unless selected. |

`validate` also writes one machine-readable `<stem>.summary.json` record next to
every report (verdict, landing-page fields, timings, cache dependency graph);
see [Machine-readable verdict](#machine-readable-verdict-and-the-neural-report-api).

`neuralreport serve --output-dir <dir> [--host HOST] [--port PORT]
[--no-build-index] [--refresh-interval SECONDS]` launches a simple threaded HTTP
server over an existing output dir (rebuilding `index.html` first by default) —
the quickest way to satisfy the "serve over HTTP, not `file://`" requirement
below. While it runs, a background thread watches the per-report
`<stem>.summary.json` records and rebuilds `index.html` / `index.manifest.json` whenever they change
(every `--refresh-interval` seconds, default 5; `0` disables), so an open index
tab picks up newly finished reports without a manual reload (see
[Index page](#index-page)).

### Runtime measurements

The report's **Runtime** section separates driver wall time from worker compute:

- **Invocation elapsed:** each task records `total_s` from entry through
  computation, accounting, rendering, record assembly and any record-lock wait,
  sampled immediately before the atomic record write. `accounted_s` is the phase
  subtotal and `overhead_s` is the unaccounted gap. Routing before task entry,
  the atomic write itself, and the final batch/index rebuild are outside this
  boundary. The report shows the available pre-render snapshot; finalized
  durations are in the record.
- **Pipeline phases and chain steps:** a phase is the inclusive decoding or
  encoding duration. Its steps break that duration into events loading,
  transforms, segmentation, extractor preparation, and scoring dispatch plus
  lazy result wait. Preparation is not an extra phase to add again. Only the
  driver thread contributes; concurrent worker durations are not added to the
  wall-clock breakdown.
- **Extractor preparation:** per-extractor prepare time and disjoint item counts
  for existing cache hits, items another run completed, and items computed by this
  run. Preparation can run concurrently, so these durations need not sum to the
  driver's elapsed time. Concurrent-run wait and SLURM task statistics appear
  when available.
- **SLURM scoring jobs:** execution time and submit-to-start queue wait. Job times
  overlap; their sum is consumed job time, not elapsed wall time.
- **Per-subject compute:** load time and fit/score time summed across CV splits.
  CUDA work is synchronized at each boundary. Measurements and their computation
  dates, unique measurement IDs, effective compute devices and worker counts are
  cached with the scores, so a cache hit shows the original measurement, not
  the cost of reading it. Missing or malformed measurements stay unavailable,
  not zero.
- **Observed extractor call time:** optional, incomplete diagnostics enabled by
  `timing_diagnostics = true` in the validation TOML. Overrides and worker
  processes may not be observed, and nested call durations overlap; this is not
  total feature-extraction elapsed time.

These measurements live in the record's `timings` block (`steps`,
`extractor_prepare`, `slurm_jobs`, `slurm_queue`, and `subject_compute`). Every
invocation writes fresh timing data: requesting `cached` mode does not mean
that nothing was computed. A prior same-config invocation may appear as a dated,
collapsed comparison, never as a replacement for current timings.

`neuralreport.timings.aggregate_timings` aggregates the newest report snapshots
from all requested modes by default; pass `mode="force"` to filter explicitly.
Driver groups have one observation per report. The `subject_compute` group
counts unique cached measurement IDs, not repeated appearances across tiers;
`subject_sampling="appearances"` explicitly weights appearances instead.
Records without a measurement ID are not deduplicated by subject name.
`grouped_timings(..., by="study" | "task" | "tier" | "analysis" | "cluster")`
keeps populations separate; `by="device"` groups only worker measurements by
actual compute device, not EEG/fMRI modality. All durations are validated as
finite and nonnegative; p95 uses the nearest-rank convention. Groups and keys
without measurements are omitted rather than populated with zeros.

The analysis API needs only a report root:

```python
from neuralreport.timings import aggregate_timings, grouped_timings

summary = aggregate_timings(report_root)
summary["total"]["total_s"].p95_s
by_study = grouped_timings(report_root, by="study")
by_device = grouped_timings(report_root, by="device")
```

For instrumentation, use `neuralreport.compute.PhaseTimings`: `phase(name)` around sequential coarse
work and `snapshot()` for one consistent elapsed/accounted/overhead
view. Mark durations measured before the clock started with
`record(name, seconds, external=True)`. Step details refine a phase rather than
increase its total.

### Run logging

Sequential validation writes a timestamped log to
`<output-dir>/logs/validate-<timestamp>.log` unless you redirect it with
`--log-file` or turn it off with `--no-log-file`. Parallel validation writes a
log per study. Each invocation writes its own `validation_summary-<id>.json`
under `<output-dir>/logs` and updates `validation_summary.json` with the latest
published summary. Parallel summaries distinguish scored or connectivity results
(`ok`), valid metadata-only or QC reports (`EMPTY`), and failed or missing results
(`FAIL`). A batch keeps going after a study fails and exits non-zero only if any
study failed. An `ok` status describes output completeness, not the scientific
verdict. Logs and summaries are best-effort.

## What's in a report

A report is an HTML file written into the study's folder as
`<slug>/<slug>[_<task>][_<tier>][_<projection>]_<stamp>_validation.html` (the
projection only for fMRI), where `<stamp>` is
the run's UTC instant (`20261027T130600Z`). Every run is therefore a
**snapshot** that leaves the previous one in place; the index page, `export`
and the tree-shaker's referenced set use only the newest snapshot of each
study/task/tier, and `neuralreport treeshake` proposes the older ones (and any
cache only they used) for quarantine. Its CSS is
inlined, but its JavaScript ships as ES modules served from a small colocated
`_static/` directory (loaded via `<script type="module" src="_static/report.js">`),
and it links to event parquet and figures in the configured cache: direct
relative URLs for the default colocated cache, or virtual `_cache/` URLs for an
explicit external cache. The page
styles itself to match the project's Furo docs, with a sticky table-of-contents
sidebar and a light/dark theme toggle.

Sections render only when their inputs exist (a metadata-only TOML still produces
a valid report). In order:

- **Validation Verdict** — the verdict and the signal checks behind it (see
  [Machine-readable verdict](#machine-readable-verdict-and-the-neural-report-api)).
- **Overview / References** — lead description, key-facts table (modality,
  device/TR, subjects), and BibTeX citations when provided.
- **Data Volume / Study Overview** — examples-per-subject (respecting `--query`)
  and a subject x timeline treemap.
- **Sensor Locations (3D)** — sensor or electrode positions.
- **Events** — an interactive browser: participant/timeline dropdowns driving a
  sortable events table linked to an event-time plot, with type filters and a
  time-range slider. Stimulus `description` and `code` columns appear (as
  filterable categorical chips) when present, so multiclass paradigms (e.g. SSVEP
  frequency labels) are self-describing. Events are read on demand from the
  parquet cache (hyparquet).
- **Evoked** — the group grand-average ERP/ERF beside a selectable participant
  (not for fMRI).
- **Decoding** — an interactive group grand-average plot with per-subject toggles
  (and an optional `reference_metric` overlay), preceded by a Class Balance note
  and followed by a peak-score-per-subject summary. The chance line is drawn at
  `1/C` (`C` classes) for classification — 0.5 only for a genuine binary
  contrast.
- **Participants x Channels: drops** — a drop grid for bad-channel / excluded-
  subject QC.
- **Encoding / TRF** — a comparison widget (grand-average + participant-selectable
  panel sharing one color scale) when an `encoding`/`trf` config produced scores:
  topomaps for EEG/MEG, inflated-surface stat maps (lateral + medial views per
  hemisphere) for fMRI. Every map shows each channel's or vertex's score averaged
  over the analysis window, the same for all modalities. fMRI reports can add a
  **network breakdown** of the grand-average scores (per-network mean bar chart
  beside a matching-color hemisphere map; `--network-atlas`, CAB-NP by default
  for Schaefer routes).
- **Connectivity** — per-subject connectivity matrices for EEG/MEG and an
  optional prediction. Cohort connectivity requires matching channel names and
  types across participants; differences in channel order are aligned, but
  incompatible channels withhold the result rather than dropping participants.
  Matching names and types do not verify sensor locations or anatomical alignment.
  New fMRI reports withhold cohort averages and predictions
  because node identities cannot be verified across recordings and participants.
  This does not restrict fMRI encoding or decoding.
- **Validation Configuration** — the environment versions and the full *effective*
  TOML (defaults merged with task overrides, every step resolved), syntax-
  highlighted with a copy button so it can be lifted verbatim.
- **Runtime** — see [Runtime measurements](#runtime-measurements).

Lazy loading uses `fetch`/dynamic `import`. The report's own interactivity ships
as hand-authored ES modules served from the colocated `_static/` directory; they
register the widget components with [Alpine.js](https://alpinejs.dev/) via
`Alpine.data()` (Alpine loads from a CDN, the same runtime-dependency tier as
Plotly/DataTables/hyparquet). ES modules and the CDN libs both require HTTP — so
view the report over HTTP (e.g. `neuralreport serve --output-dir <output-dir>`), not
as a bare `file://` URL, and with network access to the CDNs. See
[Serving with Node](#serving-with-node) for serving without Python.

## Static-site exports

List the files needed to serve the current reports, including their figures,
events, static assets and index polling manifest:

```bash
neuralreport export --output-dir /reports --cache-dir /cache --json --no-build-index
```

The command returns a manifest; it does not copy or upload files. Preserve each
entry's `rel_path` at the destination. If the index page and polling manifest
are from different builds, wait for the rebuild to finish or run `neuralreport
index` before collecting files again. Keep the source stable while copying the
listed paths. `--no-build-index` leaves the source tree unchanged. Reports still
require access to any external CDN libraries they use.

Build the explorer locally before generating the index and export manifest:

```bash
neuralreport export --output-dir /reports --cache-dir /cache --build-explorer --json
```

Both GitHub documentation and report-site builds use the independent
study-explorer renderer packaged with NeuralFetch. Installed study packages are discovered
through `Study.catalog()`; a `packages` list selects which packages appear.
Use only NeuralFetch for a public catalog, or include installed extension
packages for a broader private catalog. Source URLs and display installation
commands are configured per package; the renderer never imports NeuralReport.
NeuralReport injects its own report-preview UI only for the local export build.

The build reads declared study metadata, never study data or analysis results.
It writes the build-only `_study_explorer.html` fragment and local runtime assets
into the existing output directory. This export embeds the generated HTML
directly from the renderer in the **Studies** pane; **Reports** and **Studies**
share one report-preview dialog. The fragment is application code, not data.
Ordinary index rebuilds ignore the on-disk fragment unless the operator sets
`NEURALREPORT_TRUST_EXPLORER_FRAGMENT=1`. Enable that only when the report root
and fragment are writable solely by trusted publishers; do not use it on a
shared root with untrusted writers. Without that opt-in, use `--build-explorer`
for each publication that needs the Studies pane.
The standard collector exports the index and serving dependencies, not the
build-only fragment. `--explorer-config /path/to/explorer.toml` supplies
presentation settings; `--build-explorer` cannot be combined with
`--no-build-index`. Build failures stop export rather than publishing a stale
index. Copying and uploads remain separate.

## Self-contained exports

Create a standalone copy of each report from its existing cached figures:

```bash
neuralreport export --output-dir /reports --single-file
neuralreport export --output-dir /reports --single-file --layout flat
```

Both write `<report-stem>.single.html` beside the source report. The default
`tabs` layout keeps task tabs for multi-task reports; single-task reports have no
tab bar. `--layout flat` shows all tasks as labeled sections. Exports require no
analysis or plotting: cached static figures are embedded, Events is replaced by
an explanatory note, and unsupported interactive figures are visibly omitted.
Creating a single-file export fetches the pinned Alpine.js script from the CDN
and its MIT notice from GitHub. Both the browser and CLI verify both files and
embed them. Opening the finished file does not require a connection.

Adjacent copies are tracked by existing source summary records, included in the
export manifest without re-conversion, and protected while their source remains
live. Use `--single-file-dir /copies` for an explicit destination; copies outside
the served tree are not tracked there. See
[Self-contained exports](multitask-reports.md#self-contained-exports) for
combined reports and cleanup behavior.

## Index page

Every `validate` run also writes an `index.html` landing page in the output dir
that ties the generated reports together: an interactive **device x task matrix**
(rows = devices MEG/EEG/iEEG/fNIRS/EMG/fMRI, columns = tasks — the stimulus
`event_type`, or `Classification`/`Regression` for connectivity-prediction
studies) plus a collapsible list of all reports grouped by device. The full
scaffold always renders, so the grid shows what exists and what's still missing;
populated cells are clickable and open a modal with two tabs:

- **Overview** — the cell's encoding scores averaged across its studies (a
  topomap for EEG/MEG/fNIRS on a head-normalized grid, an fsaverage surface for
  fMRI on the coarsest mesh present, and for intracranial recordings, 3D
  electrodes pooled from one report per study, preferring the report with the
  most electrode points), beside one decoding time course per study (its
  average across participants). The chart shows one metric at a time.
  Balanced-accuracy curves show raw scores, even when chance levels differ or
  are unknown. Hover over a curve for its peak score and time, plus its verified
  constant chance level and class counts when available. A shared chance line
  appears only if all displayed curves have the same verified baseline.
  Each study weighs the same in the spatial average, whatever its number of
  reports. When spatial scores use different metrics, the overview shows the
  metric shared by the most studies and notes the exclusion. Time courses follow
  the tier switch, verdict filter and per-study tier toggles; the map follows the
  tier switch only. Both read data each report already records: the time course from
  its `<stem>.summary.json`, the map from the encoding section's cached
  `spatial.json`.
- **Studies** — one card per study with its cached preview figure and an **Open
  full report** link.

The averaged maps are the only figures the index draws itself, into
`_overview/` in the output dir, named after their inputs so an unchanged cell is
not redrawn; reports rendered before `spatial.json` existed show no map until
they are re-rendered. To reclaim old overview figures, stop other writers,
servers, and exporters for the output directory and run
`neuralreport index --prune-overview`. It removes only generated maps older than
24 hours that the rebuilt index does not reference. Ordinary rebuilds do not
prune, so open pages and concurrent exports keep their assets.

The matrix, legend, tier switch, modal, and report list are rendered in the
browser by an [Alpine.js](https://alpinejs.dev/) component — served as an ES
module from `_static/` and registered via `Alpine.data()` (Alpine itself loads
from a CDN) — from a JSON payload baked into the page; Python bakes no rendered
rows. The same payload is written alongside `index.html` as
`index.manifest.json`, which the open page re-fetches on an interval
(`meta.poll_interval_ms`, default 5000 ms) using a production polling loop — a
conditional request that skips unchanged manifests, pauses on a hidden tab, and
backs off on errors: when a new report's record lands (e.g. mid-batch, or while
`neuralreport serve` is running with its background rebuild loop), the matrix
updates live without a manual reload.

It is written at the end of every run and can be regenerated on demand without
re-running any study:

```bash
neuralreport index            # uses NEURALREPORT_OUTPUT_DIR / NEURALREPORT_CACHE_DIR
neuralreport index --output-dir /path/to/other/neuralreports
```

`index.html?study=<URL-encoded canonical study name>` filters the report list by
exact name; clearing the study filter restores the normal list.
`index.html?view=studies` opens the Studies pane when the study fragment has been
built. The view toggle preserves report filters and study selection.

Both views use one dialog and CDN-loaded Alpine, read the colocated same-origin
`index.manifest.json` on open or retry, and display cached previews with
independent tier choices. The embedded index and live updates apply the same
local-path and preview-type policy. Missing previews retain report links;
refresh failures retain the last loaded content. Interactive previews run in
fixed-height, opaque-origin frames. This isolates them from the parent page;
it does not authenticate preview files, block every subresource request, or
make top-level reports safe to open from untrusted publishers. Documentation
on another origin links to the study-filtered index rather than loading report data.

Serve the output directory over HTTP to resolve relative report and figure
URLs. `neuralreport serve` is an unauthenticated local preview server. Keep it
bound to loopback and use it only with a trusted report directory: it also serves
ordinary files in that directory, not just the report manifest. Requests to a
virtual `_cache/` path re-read the report record inventory, including historical
snapshots, to check which assets may still be served. For distribution, stage
only the files listed by `neuralreport export` and serve them from a separate,
access-controlled publishing location, not a live report or cache root.

## Machine-readable verdict and the Neural Report API

The HTML report is the human-facing artifact; every `validate` run also writes
a `<stem>.summary.json` record next to each report in its `<slug>/` folder
(one per task, sharing the report's timestamped stem) holding the verdict, so
an automation loop can branch without parsing HTML (see
`neuralreport.verdict`).
Each analysis' scores are reduced over the latency axis to a headline
`grand_peak_r` / `grand_peak_time`, tested for across-subject significance at
that peak, and judged against per-modality/per-metric thresholds into one of:

- `ok` — passes the gate,
- `fail` — mean clearly below chance (sign error / sub-chance),
- `alignment_suspect` — not significant, below the magnitude floor, or
  significant but inconsistent across subjects,
- `leakage_suspect` — headline above the leakage band,
- `latency_suspect` — a healthy peak at the wrong latency, or
- `no_signal_check` — no usable signal verdict (for example, an unknown chance
  level or no supported analysis). Metadata-only output is not a signal-quality
  check. The `data_quality` config flag does not currently add a timeseries QC
  table.

Use `neural_report()` to generate reports from Python. For a validation TOML
with a top-level `study_name`:

```python
from neuralreport import neural_report
from neuralreport.config import load_validation_file

study, validation = load_validation_file("validation.toml")
result = neural_report(study, output_dir="reports", validation=validation)
print(result.verdict)
```

To select the config automatically instead:

```python
from neuralreport import neural_report
from neuralreport.runner import route_study

study = "Grootswagers2022Human"
validation = route_study(study, write=False)
result = neural_report(study, output_dir="reports", validation=validation)
```

`write=False` skips writing a routed TOML file. The API runs validation and
rolls up the task verdicts into a `NeuralReportResult`. Its `passed` property
checks for `ok`. The API also writes an aggregate `<slug>_neural_report.json`
manifest and a `<slug>_summary.txt` text summary.

## Caching

`neuralreport` writes no standalone data/figure files next to the report (its own
JavaScript is the one exception — application code copied once to a colocated
`_static/` directory, not study data). Everything else is produced by
[exca](https://github.com/facebookresearch/exca)-cached steps. The default cache
is `<output-dir>/.cache`; a configured external cache uses the same portable
URL mapping described below. This keeps reports tiny and makes re-runs cheap
(cache hits skip recompute). Cache/source identity checks keep resources tied
to the report that declared them.

### What is cached

- **Per-timeline event parquet** — read directly in the browser by the Events
  browser (hyparquet); no per-event JSON.
- **Analysis results** — the `SlidingWindow`/`Trf` scores and neuro/feature
  extractor data; loaded rather than recomputed on a cache hit. Epoch scores
  use the time-resolved extractor's segment sample grid. Unequal participant
  time grids are refused rather than relabeled. Score keys identify the
  analysis and its sample grid separately from extraction cache keys.
- **Rendered figures** — every SVG / standalone HTML, stored via an exca `FileDir`
  handler and linked by URL.
Not cached: the per-report record `<output>/<slug>/<stem>.summary.json` lives
next to the report, not in the cache. Besides the verdict it holds the index
fields `index.html` is built from (so it regenerates without re-running
studies), the timings, and the cache dependency graph with its ownership record
(`cache_deps`).

### Optional CAB-NP atlas

Selecting CAB-NP for an fMRI network plot or connectivity analysis downloads
pinned atlas labels and registration spheres from ColeLab and the Human
Connectome Project, and obtains the target `fsaverage` mesh through Nilearn.
NeuralReport verifies the pinned inputs, then caches the derived labels per
mesh in `$XDG_CACHE_HOME/neuralreport/atlases` (default:
`~/.cache/neuralreport/atlases`). A cache hit needs no network access. The
atlas cache is separate from the served report cache.

### Colocation and servability

The cache root is selected by an explicit `--cache-dir`, then
`NEURALREPORT_CACHE_DIR`, otherwise `<output-dir>/.cache`. Colocated resources
use direct relative URLs. A configured external cache is exposed through virtual
`_cache/` URLs by `neuralreport serve`. Only current reports' dependency roots
and export-supported `.svg`, `.html`, and `.parquet` files are served; reads use
pinned no-follow directory handles. Listings and build-only files are refused.
`export` maps external-cache files into `_cache/` in its manifest, so a copied
export tree is ordinary static content. Always serve live reports over HTTP.

### Serving with Node

An ordinary static server can host colocated reports or a materialized export
containing the manifest's `_cache/` files. Live reports using an external cache
need the virtual mapping provided by `neuralreport serve` or an equivalent safe
mapping in the hosting server. The reports need no build step — their own
JavaScript is hand-authored ES modules served from `_static/`, and
Alpine/Plotly/DataTables/hyparquet load from CDNs at runtime. Three requirements
the static server **must** satisfy:

- **Serve dotfiles for a colocated cache.** The default
  `<output-dir>/.cache` places report and preview assets in a dot-directory.
  Servers built on
  `serve-static` / `express.static` default to `dotfiles: 'ignore'` and will
  `404` on `.cache/...`; you must opt in. Minimal Express example:

  ```js
  const express = require("express");
  const app = express();
  // dotfiles: "allow" is load-bearing — without it every .cache/ asset 404s.
  app.use(express.static("<output-dir>", { dotfiles: "allow" }));
  app.listen(8000, () => console.log("http://127.0.0.1:8000/"));
  ```

  Zero-config CLIs work too as long as they pass dotfiles through — e.g.
  [`sirv-cli`](https://github.com/lukeed/sirv) serves dotfiles by default
  (`npx sirv-cli <output-dir> --port 8000`). Verify with
  `curl -I http://127.0.0.1:8000/.cache/` before relying on it; the popular
  `serve` package hides dotfiles unless configured.

- **Support HTTP Range requests.** The Events browser reads the event parquet in
  the browser via hyparquet, which issues ranged reads (`Range` → `206 Partial
  Content`). `neuralreport serve` supports single byte ranges for authorized
  external-cache resources and contained Parquet files (including colocated
  caches and materialized exports). Python's plain `python -m http.server`
  does **not** support Range requests. Standard Node static-file packages
  (`express.static`, `sirv`, `serve`) support ranges; prefer an established
  package over a hand-rolled server. (`.parquet` has no registered MIME type;
  falling back to `application/octet-stream` is expected and harmless — hyparquet
  only needs the bytes.)

- **Serve `.js` with a JavaScript MIME type.** The report/index interactivity
  loads as ES modules (`<script type="module" src="_static/...">`), and browsers
  enforce a strict MIME check: a module served as anything other than a
  JavaScript type (`text/javascript`) is refused. Python's `http.server` and the
  standard Node static packages (`express.static`, `sirv`, `serve`) already set
  this for `.js`; only a hand-rolled server needs to send the header itself. The
  `_static/` directory is an ordinary (non-dot) folder, so it serves without the
  dotfile opt-in above.

Finally, `neuralreport serve`'s rebuild-before-serving and its background
record-poll loop (which keep `index.html` / `index.manifest.json` fresh) are
Python-only conveniences. When serving via Node, run `neuralreport index`
whenever reports change (or run `neuralreport serve` alongside purely as the
index rebuilder) to keep the landing page current.

### Versioning and sharing

Figure steps embed their upstream exca objects as config, so any config change —
including a nested `infra.version` bump — changes the figure cache id and triggers
a re-render (cache location and execution backend never affect identity). Because
cache ids exclude `folder`/`path`, a cache populated in one location is reused from
another: point `NEURALREPORT_CACHE_DIR` at a shared `.cache` and re-runs recompute
only what changed.

### Group sharing

By default everything neuralreport writes (reports, the exca cache) is owned by
you and writable only by you, as your umask dictates. neuralreport never changes
permissions itself. To share an output/cache tree with a team:

1. **Pick the group** every collaborator belongs to (`id -Gn` lists yours).
2. **Set up the shared root once**, as its owner:

   ```bash
   python -c "from exca.utils import setup_shared_folder; \
       setup_shared_folder('/path/to/shared/neuralreports', group='my_team')"
   ```

   This gives the tree to the group, makes it group-writable, and sets the
   setgid bit on every folder so new files and folders inherit the group. Where
   the filesystem supports ACLs (`setfacl` is available), it also adds default
   ACLs that keep future files group-writable regardless of anyone's umask; it
   warns when it cannot.
3. **For neuralreport, nothing more is needed.** When its output or cache folder
   is group-writable and setgid, neuralreport clears the group bits from its own
   umask while it writes (its pool workers and SLURM jobs inherit it; the
   previous umask is restored afterwards), so what it
   writes there stays group-writable; private folders are left alone. Other tools
   writing into the tree still follow each user's umask: set `umask 002` (in
   `~/.zshrc` or `~/.bashrc`) for those, unless step 2 installed default ACLs.
   022, the usual default, gives owner-only `rw-r--r--`; 002 gives `rw-rw-r--`.
4. **Point everyone at the same tree** with `NEURALREPORT_OUTPUT_DIR` (and
   `NEURALREPORT_CACHE_DIR` if the cache lives elsewhere).

A umask set in your shell profile applies to every file you create, not only
what goes into the shared tree. That is harmless where each user's primary group is private to
them (the common default; check with `id -gn`). Where users share a primary group,
prefer the default ACLs from step 2, or set `umask 002` only in the job or
wrapper that writes to the shared tree.

A folder that is group-writable but not setgid was not set up this way:
neuralreport leaves the umask alone there and warns.

The setgid bit is what `setup_shared_folder` sets on each folder (by hand:
`chmod g+s <folder>`, as its owner). `ls -ld` shows it as an `s` in the group's
execute position, e.g. `drwxrwsr-x`; new subfolders inherit it.

## Editable report wording

Presentation text is packaged in `neuralreport/report/`:

- `descriptions.toml`: plain `[sections]` section-title → description-text pairs.
- `export.toml`: plain messages shared by browser and server exports.
- `verdict.toml`: verdict labels/descriptions and validated `[criteria]` tables.

Dynamic sentence and HTML templates, including all Runtime wording, live in
Python. Fixed TOML wording is HTML-escaped before rendering. Keep the section
titles and message keys unchanged when editing wording. Restart a long-lived
process and rebuild report HTML to see wording changes.

Verdict criteria include correlation/classification effect, leakage, significance
and consistency thresholds; encoding degeneracy thresholds; expected latency
bands (seconds); modality/metric mappings; minimum participant count; flag
priority/mapping; and aggregation severity.
Types, finite ranges, ordered bands and required identifiers are validated; bad
criteria raise an error rather than reverting to defaults. Editing criteria can
change scientific verdicts: restart the process and rerun validation, not just
copy an old HTML report. Each summary records the criteria used. Statistical
formulas, comparisons and data-field identities remain in Python.

## Validation configuration

Whether generated by the router or hand-authored, a config is a TOML file parsed
into a `neuralreport.StudyValidation`. This is the schema the router emits and that
`--config` accepts. A minimal example:

```toml
study_name = "MyStudy2025"
description = "Decode word embeddings from MEG"
event_type  = "Word"
start = -0.1
stop  = 1.0

[neuro]
name      = "MegExtractor"
frequency = 100

[extractor]
name        = "WordLength"
aggregation = "trigger"

[model.estimator]
name = "RidgeCV"

[cv]
name     = "Cv"
n_splits = 5

[scoring]
name = "corr"
```

The key fields are:

- **neuro / extractor / model / cv / scoring** — passed directly to
  `SlidingWindow`. Metric names accept either the class name
  (`Correlation`, `SpearmanR`, `Accuracy`) or the short alias (`corr`,
  `spearmanr`, `acc`), which resolve to the same metric.
- **encoding** — optional TOML table parsed into `neuralreport.EncodingConfig`.
  `method = "stepwise_ridge"` (default) uses epoch-locked encoding,
  `"stepwise_mapper"` scans independent lags, and `"trf"` fits a joint temporal
  response function over a continuous feature stream. For TRF encoding:

  ```{literalinclude} ../../neuralreport-repo/examples/trf.toml
  :language: toml
  ```

  - `tmin` / `tmax` — TRF lag window in seconds.
  - `aggregation` — how features enter the continuous stream: `"sum"` places
    features at trigger onsets; `"mean"` averages overlapping features. If the
    feature extractor also sets `aggregation`, the values must agree.

  TRF and lag-scanning encoding with correlation scoring use an allocated GPU
  when `[infra]` sets `gpus_per_node >= 1`; without a visible GPU they warn and
  use numpy. Other scoring metrics, target `RobustScaler` (or input
  `RobustScaler` in the lag scan), and non-SVD per-target alpha-selection
  configurations stay on numpy. CPU-only configs
  remain on numpy, and the compute device does not change cache identity.
  Importing neuralreport enables SciPy Array API
  support by default. If a Python script imports SciPy, sklearn, or MNE first,
  export `SCIPY_ARRAY_API=1` before starting it. An explicit `SCIPY_ARRAY_API=0`
  keeps automatic scoring on numpy and disables torch dispatch.

- **connectivity** — optional TOML table enabling a connectivity analysis
  (matrix kind defaults to correlation for fMRI, covariance for EEG/MEG).
- **infra** — optional TOML table of default resource parameters so the exact
  command needed to reproduce the run is self-documenting. CLI flags always
  override these defaults.

  ```toml
  [infra]
  cluster         = "slurm"
  timeout_min     = 480
  mem_gb          = 128
  cpus_per_task   = 10
  # slurm_partition / slurm_qos / slurm_account pin every job; leave them out
  # to use the site defaults (see Setup).
  ```

  Partition, QOS, and account default per job from the
  `NEURALREPORT_DEFAULT_SLURM_*` variables; see
  [Setup: environment variables](#setup-environment-variables).

- **tasks** — multi-task studies define one `[tasks.<name>]` table per task; each
  is merged over the top-level config to form the effective config for that task.

### RidgeCV backend

RidgeCV regression defaults to the **blockwise** backend. It accumulates
feature covariance and feature–target cross-products in replayable row blocks,
then fits one global ridge model. Alpha selection uses exact training-internal
leave-one-out MSE, with joint or per-target regularization.
Validation uses held-out folds independently of the training-internal alpha selection.

The same backend is used by epoch-locked `stepwise_ridge` (SlidingWindow),
continuous `stepwise_mapper`, Mapper, TimeGen and TRF. TRF also generates delayed
rows blockwise instead of materializing the full samples × features × lags
matrix. The solver inherits the estimator's resolved device; NumPy/default runs
use CPU, and an explicitly requested CUDA solver never falls back to CPU.

Configure a regression head in a validation TOML:

```toml
[model.estimator]
name = "RidgeCV"
backend = "blockwise"
block_size = 4096
```

`backend` can be omitted to use the blockwise default. To use sklearn instead:

```toml
[model.estimator]
name = "RidgeCV"
backend = "sklearn"
```

The backend accepts dense float32/float64 inputs. The explicit sklearn backend
is required for two-fold alpha selection (`cv_alpha = true`) or an explicit
`solver`. Unsupported blockwise options and
nonfinite/ill-conditioned fit statistics raise rather than silently changing
backend or alpha-selection semantics. RidgeClassifierCV and DummyClassifier
remain sklearn models.

Solver memory scales as `O(p² + p × targets + alphas × targets +
block_size × (p + targets))`, plus eigensolver workspace, where `p` is the input
feature count (features × lags for TRF). Wide feature covariance can still be
large. Caller-owned recordings, epoch tensors, scaler copies, targets and
predictions are not made streaming by this backend; lower solver memory is not
a guarantee that a particular study fits its worker allocation.

Blockwise and sklearn have distinct scoring-cache identities, including when
blockwise is selected implicitly. Preprocessing caches are unaffected. Cache
identities and metadata use the API's `model.estimator` field; no alternative
input spelling or cache-read fallback is provided.

Numerical parity is not bitwise identity, particularly for near alpha ties or
ill-conditioned designs.

## Auto-routing a config

Routing is the CLI default: `neuralreport <study>` builds the study's events,
classifies them, **dumps the generated TOML into a `configs/` subfolder of the
output dir** as `<output-dir>/configs/<slug>.toml` (stamped with an
`# AUTO-GENERATED` header), and runs it. The router **never writes into a
version-controlled package**, so a committed config can't drift from the
codebase — routed configs are regenerated from scratch on every run and live
with the report, not in git. There is no discovery registry: every run either
auto-routes or loads an explicit `--config <file.toml>`.

To keep a routed config, copy its dump and edit it, then run it with `--config
<file.toml>`. Hand-author a config the same way to pin/curate a study the
router can't (yet) produce on its own (e.g. a multi-task study like
`Duan2026OmniIeeg` above). The router is also a library:

```python
from neuralreport import (
    build_validation, to_validation_toml, select, select_data_config, classify
)

# From an explicit (device, task):
cfg  = build_validation("MyStudy2025", "eeg", "image")      # -> StudyValidation
toml = to_validation_toml("MyStudy2025", "eeg", "image")    # -> TOML text

# Or from a built events DataFrame (study.build()):
cfg   = select(events, "MyStudy2025")              # classify + route -> StudyValidation
data  = select_data_config(events, "MyStudy2025")  # same, as a TOML-ready dict
route = classify(events)                           # just the decision, no config emitted
```

Routing has two independent axes: the **analysis head** (what to predict) and
the **device front-end** (how to read the neuro signal). The same head runs over
either front-end, so e.g. image decoding works identically for EEG and fMRI.

For the supported analysis heads, modality-specific front ends, and feature
presets, see [Auto-routing](auto-routing.md).
