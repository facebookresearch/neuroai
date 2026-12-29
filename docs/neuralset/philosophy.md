# Philosophy

Design principles behind NeuralSet.

## Pydantic Everywhere

NeuralSet uses [pydantic](https://docs.pydantic.dev/) as the backbone for
every configurable object: Events, Studies, Extractors, Segmenters, and
Transforms are all `BaseModel` subclasses.

This gives you:

- **Typed configs** — every parameter is annotated; your IDE auto-completes
  and type-checks.
- **Validation** — pydantic validates inputs at construction time. A wrong
  type or an unknown parameter raises a clear error, not a silent bug
  downstream.
- **Serialization** — any config can round-trip to/from a dictionary, JSON,
  or YAML. This makes experiment configs easy to log, reproduce, and share.

Because Events are pydantic models, you can create them from dicts
(`Event.from_dict(d)`), convert back (`event.to_dict()`), and store them
in a pandas DataFrame where each row is a validated event.

## exca — Caching and Infrastructure

NeuralSet relies on [`exca`](https://facebookresearch.github.io/exca/) for
caching expensive computation and for submitting work to compute clusters.

**What caching does.** An extractor's `prepare(events)` runs its
`_get_data()` on every matching event; with `infra.folder` set, results are
stored on disk and later calls read them back instead of recomputing. This
matters for large datasets, where feature extraction (e.g. a HuggingFace
model on every image) would otherwise dominate wall-clock time.

**Who calls `prepare()`.** `dataset.prepare()`, on the dataset returned by
`Segmenter.apply()`, prepares all its extractors on its segments. You can
also call `prepare()` on an individual extractor.

**Infrastructure configs.** The `infra` parameter controls *where* results
are cached and *where* computation runs. Studies, transforms and chains take
an exca `Backend`, extractors an exca `MapInfra`:

- `folder` — where cached results are stored on disk.
- `keep_in_ram` — whether to also keep results in memory for fast access.
- `backend` (studies, transforms, chains) — `"Cached"` (in-process),
  `"LocalProcess"` (subprocess), `"Slurm"`, …
- `cluster` (extractors) — `None` (in-process), `"local"` (subprocess),
  `"slurm"`, `"processpool"`, …

See [Caching & Cluster Execution](caching_and_cluster.rst) for
configuration details and examples, or the
[exca documentation](https://facebookresearch.github.io/exca/) for the
full API reference.

## Lazy Loading

NeuralSet keeps everything **lightweight** until you actually need the data:

- A Study's `run()` returns a pandas DataFrame of event metadata — no
  raw signals are loaded.
- Transforms modify this DataFrame (adding columns, filtering rows) without
  touching raw data.
- The Segmenter defines time windows and assigns extractors, but still
  doesn't load data.
- Actual data loading and feature extraction happen lazily in
  `dataset.__getitem__()` — i.e. when you iterate through a DataLoader or
  call `dataset[i]`.

This means you can configure a full pipeline, inspect events, filter
segments, and validate shapes without waiting for heavy I/O or GPU
computation. When you're ready, `dataset.prepare()` precomputes all
extractors in one pass.

## Modularity

The NeuralSet pipeline is built from four composable building blocks:

| Component | Role |
|-----------|------|
| **Study** | Interface to an external dataset: download, iterate timelines, produce events |
| **Transform** | Modifies the events DataFrame (filter, split, enrich) |
| **Extractor** | Converts events in a time window into a tensor |
| **Segmenter** | Creates time-locked segments and wires extractors to a Dataset |

Each component can be used independently — you can call an extractor on its
own without a Segmenter, or apply a transform without a Chain. When
composed, they form a reproducible pipeline where each step is
independently cacheable and configurable.
