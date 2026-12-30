---
myst:
  heading_anchors: 3
---

# Cached multi-task reports

`neuralreport validate <Study> --all-event-types` creates a tabbed study
report automatically after its individual task reports complete. The latter
remain available for provenance. A targeted `--task` or a
single routable event type still produces one normal report. Discovery uses
all events in the requested cohort, even if the subsequent analysis uses the
light tier; `--query` narrows both discovery and analysis when needed.

`neuralreport combine` creates one study page with native task tabs from existing
per-task HTML reports and their `.summary.json` sidecars. Task-local baseline,
filtering and analysis rates may differ; study, snapshot, source stream,
projection and cohort must agree. It **does not route a
study, load recordings, extract features, refit models, or rebuild figures**.
The original scientific reports and caches remain unchanged.

```bash
python -m neuralreport combine \
  /reports/study/study_video_light_schaefer1000_<stamp>_validation.html \
  /reports/study/study_action_light_schaefer1000_<stamp>_validation.html \
  --served-root /reports \
  --output /reports/study/study_all_tasks_light_schaefer1000_<stamp>_validation.html
```

Use concrete paths, not the literal `<stamp>`. Inputs must be from the **same
scientific snapshot**, study, cohort/tier query, neural preprocessing and
projection. Mixing projections or dates is rejected. Inputs must also carry the
same recorded invocation ID and full effective caller/tier/task query; display
timestamps alone do not establish cohort identity. Source HTML and sidecars
must be regular files; each sidecar must identify its supplied report. Linked
or mismatched sidecars are rejected before composition. Missing inputs or
figures for scored decoding results are errors, never a trigger to compute;
unavailable analyses remain visible without a figure requirement. The output must not
replace an input report or sidecar. Use `<served-root>/<study>/*_validation.html`
(one nonhidden study directory) so the index, export and cleanup discover it.
Combined publication requires no-follow directory handles (supported on POSIX
platforms); unsupported platforms fail before writing rather than use an unsafe
fallback. Asset directories must not be symlinks. Existing final HTML/record
symlinks are replaced as entries, never followed to their targets. Copied source
fragments are sanitized: active markup and arbitrary handlers are removed, only
validated packaged widgets are retained. Cached HTML frames never run source
scripts: their contained static twins or embedded SVGs become sanitized data
images, otherwise an explicit omission note is shown. HTML-only participant
switching and interactive decoding frames become static snapshots; image/SVG
widgets remain. Script-dependent source plots use cached static twins or
omission notes; the inline Study Overview has no recorded static twin.

## Interface

Each enabled section starts with a concise description of what is computed or
shown. Analysis descriptions use the effective feature model, estimator, and
metric. Evoked describes trial averaging and global field power (GFP); Pearson
correlation decoding identifies predicted versus actual feature values across
held-out examples and whether dimensions are averaged. Classification uses
label wording, not feature-correlation wording. Captions remain in tabbed, flat,
and self-contained reports without adding interpretation/advice blocks. Plain
section descriptions live in `neuralreport/report/descriptions.toml`; verdict
labels/explanations and validated criteria live in `verdict.toml`. Shared plain
export messages live in `export.toml`. Dynamic sentence/HTML templates and all
Runtime wording remain in Python. Criteria tables define thresholds, bands, mappings, and priorities.
Summaries record the criteria used. Changing
criteria requires rerunning validation and can change verdicts; wording changes
do not change computations or resource safety.

- One shared study-scope Events browser, before each task's filtering and
  segmentation, plus references and study timeline overview.
- Task tabs under **Results**, with each task's metrics, scientific warning
  verdict, configuration, sample counts, encoding/decoding plots and runtime.
- Availability labels distinguish **Scored**, **Partial** and **Unavailable**.
  “Scored” is neutral: it does not mean an alignment/leakage check passed.
  An analysis deliberately absent from the config says **Not configured**.
- The overall verdict is shared by the page header, presentation record and
  index. It uses the worst source-task verdict; missing verdicts or partial
  configured results prevent an otherwise-OK aggregate.
- Arrow keys/Home/End move tab focus; Enter/Space activates. Task/section hashes
  support direct links and Back/Forward. Visited participant selections persist.
- Inactive task images/iframes are loaded only on first activation. Cached
  standalone decoding plots avoid reinserting Plotly code into the parent page.
- Namespaced anchors and copy targets prevent task-widget ID collisions.

The served page retains interactive participant controls and Events. Its assets
live in a report-specific `.assets/_static` directory, so another scientific run
cannot replace them; the export manifest includes those isolated assets. The
combined record references every source cache dependency but claims ownership
of **no** newly computed analysis entries. Export fails visibly if the recorded
presentation bundle or any required module is missing or unsafe. Superseded
presentation-specific asset trees are quarantined with their reports only when
no retained snapshot references them; shared and live/source asset trees remain
protected.

## fMRI metadata

The shared overview explicitly shows **fMRI TR**, **BOLD source space** and
**Projection**. Schaefer is labelled, for example, **Schaefer-2018 (1000 cortical
parcels)**; a surface projection is **fsaverage5 (20,484 vertices)**. A separate
**Display surface** row explains that painting parcel scores onto a surface is
only visualization, not a vertex-level analysis. The observed acquisition TR
is kept separate from any resampled BOLD analysis rate. Video frame rate,
audio sample rate and feature sampling rate, when available, stay task-local.
These acquisition/projection labels apply only to fMRI; other modalities retain
their existing sampling-rate and sensor metadata.

## Stimulus and Action labels

Each relevant task's overview includes **Event labels and analysis**: source
event type, total occurrences, distinct label-category count, selected field
(and fields actually used when fallbacks apply), and a plain-language analysis
purpose. Always list the **10 most frequent labels** (or all labels if there are
fewer), with occurrence counts. Rank by descending frequency, then alphabetically
for ties; retain the full distinct-category count and label larger lists
**Top 10 of N labels**, with remaining categories available in the Events
browser. Counts describe the selected source-event cohort, before task
transforms, onset deduplication and epoch exclusions—not final scored samples.
Description labels are shown after the configured text normalization and are
explicitly identified as embeddings, not classification or presented words.
For `LabelEncoder` classification, summarize the encoded field/field combinations
rather than unrelated display descriptions. These summaries are task-local
for all modalities; the shared study overview does not borrow one task's target.

## Self-contained exports

Use the same single-file export for individual and combined reports:

```bash
python -m neuralreport export --output-dir /reports --single-file
python -m neuralreport export --output-dir /reports --single-file --layout flat
```

Both layouts write `<report-stem>.single.html`. The default `tabs` layout keeps
native task tabs when a report has multiple tasks; a single-task report has no
tab bar. `--layout flat` shows every task as a labeled visible section.
The report's **Export** control uses the same self-contained representation.

Exports reuse cached static plots, including SVGs embedded in surface-figure
HTML, without loading recordings, fitting models or plotting again. They retain
scientific metrics and configuration. The Events browser becomes an explanatory
note, participant dropdowns become static captions, and unsupported interactive
figures become explicit omission notes. The sidebar Home link is omitted.
Creating the export requires access to the Alpine.js CDN and the upstream MIT
notice on GitHub. Both files are verified and embedded. The finished report
makes no automatic external requests when opened; links still work on demand.

Combine and export are for NeuralReport-generated snapshots and their generated
assets, not arbitrary HTML or SVG. Both single-file exporters replace source
stylesheets and scripts with package assets and the verified Alpine script, and
keep only supported inline layout styles. The browser Export control must run the package-generated `_static/`
bundle from a trusted publisher on the report's origin; keep that bundle under
the publisher's control, not under the control of report or cache writers.

An adjacent single-file copy is recorded as `single_file_report` when the source
has a summary record that identifies the exact source HTML; a stale/mismatched
sidecar is rejected before writing either output. Inferred asset-root hints are
bounded to the report's own directory. Nested/upward asset layouts must pass an
explicit trusted `served_root`; HTML hints cannot expand read authority. Resource
reads use pinned no-follow directory/file handles and require regular files.
Export includes tracked copies without converting them
again or promoting them into the index. Superseded cleanup can retire them with
their source snapshot; latest, source-reachable and shared copies remain protected.
`--single-file-dir` preserves each report's directory relative to the served
root beneath the explicit destination, preventing equal basenames from
colliding. Copies outside the served tree are not tracked in the source record.
Filenames are never inferred.

## Branch validation

Assembly tests guard against calling routing/scoring/extractor/figure builders,
changing source reports, overwriting sources, mixing snapshots, escaping the
served tree, missing caches and dropping isolated assets during export. Browser
checks cover task selection, plots, unique IDs, lazy loading,
keyboard/history state, narrow layouts and all-task export. Composition and
switching tabs are presentation-only; they do not run scientific computation.
