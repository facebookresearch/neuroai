---
myst:
  heading_anchors: 3
---

# NeuralReport architecture

NeuralReport checks data quality and event alignment and evaluates basic linear
decoding and encoding of stimuli. It summarizes the results in an HTML report
and a machine-readable record. See the [usage guide](usage.md) and
[contributor guide](contributing.md) for development setup and checks.

## Follow a validation run

1. **Resolve the configuration.** `cli/__init__.py` dispatches commands;
   `neural_report.py` exposes the Python entry point. Both validation paths use
   `runner.validate_study()`. The input is a `StudyValidation` from an authored
   TOML file or the router, which classifies the device and task and assembles
   defaults and overrides. The runner resolves the tier and query.
2. **Build and run the chains.** `builders.py` constructs extraction,
   segmentation, fitting, and held-out scoring steps. `_placement.py` resolves
   backends, resource requests, worker limits, and cache modes. The steps
   apply the configured splits and gather per-subject scores.
3. **Judge and render.** `verdict.py` applies diagnostic policy to scores;
   `_verdict_stats.py` computes across-subject statistics. For time-resolved
   scores, the across-subject test evaluates each subject at a peak selected
   from the other subjects. Encoding searches spatial positions as well as
   latency. `report/_assemble.py` orders sections and manages shared context
   and timing. `figures/` caches visualizations built by `plots/`. A report
   can withhold an unverified map while retaining valid scores.
4. **Write and reuse outputs.** The runner writes the HTML report and its
   `.summary.json` record, which includes the verdict, index entry, timings,
   and cache dependencies. Indexing, composition, export, and cache maintenance
   use existing records and artifacts rather than refitting models.

## Module map

| Area | Where to look |
| --- | --- |
| Commands | `cli/__init__.py` dispatches commands and handles validation. `cli/orchestrate.py` manages batches, `cli/serve.py` serves reports, and `cli/_export.py` handles the export command. |
| Configuration and routing | `config.py`, `router/classify.py`, and `router/build.py`. `neuralreport/router/defaults/` select shared preset IDs defined in `neuralset/presets/presets.yaml`; the [device preset table](auto-routing.md#3c-device-presets) maps routes to IDs. `router/_fmri_source.py` resolves atlas and parcel order for routing and rendering. |
| Analysis | `builders.py` constructs the steps; `_analysis/` owns the vendored estimators, metrics, and splits. Rendering code uses `analysis.py` rather than reaching into the vendored pipeline. |
| Verdicts | `verdict.py` applies policy and builds the summary; `_verdict_stats.py` computes statistics; `_verdict_config.py` validates criteria from `report/verdict.toml`. Verdicts are diagnostics, not proof of scientific validity. |
| Presentation | `report/_results.py` builds result sections; `template.py` supplies the HTML shell. `figures/` owns cached figure artifacts and `plots/` owns visualization code. `static/` contains browser assets; `report/*.toml` contains fixed wording and verdict criteria. |
| Serving and export | `index.py` builds the cross-study index and manifest. `combine.py` composes task reports; `single_file.py` converts reports for offline use. `export.collect_export_files()` is the authoritative read-only serving inventory. See [multi-task and offline reports](multitask-reports.md). |
| Cache inventory and maintenance | `_timeline_cache.py` builds Events URLs, `_snapshots.py` resolves snapshot dependencies, and `cache_graph.py` records cache use and ownership. `treeshake.py` inventories and plans; `_quarantine.py` validates destinations and moves eligible candidates. |

## Where work runs

The validation driver resolves configuration and gathers results. Timeline
loading, extractor preparation, and per-subject scoring can use distinct
backends. Explicit placement takes precedence; `auto` selects Slurm where
available and otherwise uses bounded local execution. CLI `--jobs` controls
concurrent study runs, not the worker count inside each run. Requested resources
are not evidence of where cached work ran; see [Runtime measurements](usage.md#runtime-measurements).

## Cache and report contracts

- **Identity and reuse.** Exca cache keys use configuration and scientific
  inputs, not cache location or execution placement. Per-subject scores can
  be reused across tiers only when the subject's result is independent of the
  other selected subjects. Figure keys track upstream configurations; computed
  results can be passed to the renderer without recomputing scores.
- **Snapshots and serving.** The index shows the newest snapshot per key; a
  combined presentation retains its exact sources without making them index
  entries. The default cache is `<output-dir>/.cache`. A configured external
  cache is served through `_cache/` only for authorized resources. Export and
  offline rendering preserve the source record's resource scope.
- **References are not ownership.** `cache_deps` records the cache root and
  references for a run. An ownership claim records items dispatched after
  winning an Exca write claim; reading a cache entry does not claim it. The
  reclaim unit is the outermost per-subject scatter branch, not an individual
  item or a top-level cache directory. Incomplete graphs or unreadable records
  do not authorize reclamation.
- **Record writes and quarantine.** `_persist_task_record()` locks the previous
  record when carrying forward claims, since quarantine can prune that record.
  It atomically writes the new record; a bounded revision check is used if
  locking is unavailable, and an unstable record is not carried forward.
  Maintenance is a dry run by default. Execution checks the whole plan, then
  rechecks eligibility and the mirrored destination before each move. Branch
  moves require stopped writers; the acknowledgment is not a lock. The tool
  quarantines rather than deleting.

### Exca API surface

Prefer public Exca APIs. Recheck these contracts on dependency upgrades; the
`tests/test_exca_internals.py` cover key private
interfaces.

| Contract | Consumer |
| --- | --- |
| `Step._run` and scatter branch exclusions | `_analysis/analysis.py`, `figures/_steps.py`, `transforms.py` |
| Scatter branch keys, materialized UIDs, and lookup runners | `_timeline_cache.py` |
| `CacheDict._key_info` and step-folder `uid.yaml`/JSONL indexes | `cache_urls.py`, `cache_graph.py`, `treeshake.py` |
| Cache access and `CacheDispatch._recheck` write claims | `cache_graph.py` |
| Lazy scatter gathering and nested steps | `_step_timing.py` |
| MapInfra lookups and `InflightClaim.record_liveness` | `_extractor_timing.py` |
| Temporary-save paths for custom cache handlers | `_analysis/cache.py`, `figures/_filedir.py` |
