# Publishing reports

`export` lists the files needed to serve existing reports; its shared collector
does not copy files or run analyses. The CLI rebuilds the index by default.
Use `--no-build-index` for a read-only file manifest:

```bash
neuralreport export --output-dir /reports --cache-dir /analysis-cache --no-build-index --json
neuralreport publish --output-dir /reports --cache-dir /analysis-cache --to file:///srv/reports --dry-run
```

`publish` selects snapshots once, renders the index and collects resources from
that same selection, then uploads only new or changed files. `--to` defaults to
`NEURALREPORT_PUBLISH_TO`; `{stamp}` in a destination expands to a UTC timestamp.
Built-in destinations are `file://` and `s3://` (install `neuralreport[s3]`).
Other backends use `neuralreport.publish.register_destination` or the
`neuralreport.publish_destinations` entry-point group.

These stores have different roles:

- **Analysis cache:** `--cache-dir` / `NEURALREPORT_CACHE_DIR`, otherwise
  `<output-dir>/.cache`. It holds computation artifacts, but export/publish
  collect only referenced report figures, events and serving assets—not all
  intermediate data or download/model caches.
- **Local publish hash memo:** `~/.cache/neuralreport/publish-hashes.json`, or
  `NEURALREPORT_PUBLISH_HASH_CACHE`. It speeds file hashing using size/mtime and
  stores no analysis results.
- **Destination publish state:** `publish-state.json` holds uploaded hashes and
  sizes, never local paths. It drives incremental uploads and `--prune`, which
  removes only previously managed keys. Unmanaged destination files are retained.

Repeat `--resource-root ROOT_ID=PATH` to bind additional or relocated analysis
caches using a report summary's `cache_deps.cache_root` (16 lowercase hex digits):

```bash
neuralreport export --output-dir /reports --cache-dir /analysis-cache --resource-root 0123456789abcdef=/relocated/cache --no-build-index --json
```

The ID hashes the original resolved directory path, not its contents; it cannot
locate a directory automatically. Bindings are an explicit operator assertion
of corresponding resource provenance. They do not change computation defaults
or live `serve` routing. Existing report URLs are preserved; namespaces and
no-follow containment are checked. Identical files at one destination key are
coalesced, while conflicting bytes, unsafe paths and unresolved resources block
publishing. Index overviews use each report's matching root.

Uploads use private staged copies and save state after each batch (`--batch-size`,
default 2000), so interrupted publishes can resume. The index manifest and page
are uploaded last and read back; verification does not re-read every object.
Keep source files stable and use one publisher per destination. Destination state
is trusted: files changed or deleted behind the publisher's back are not detected
until their sources change. `--dry-run` writes neither the report tree, destination
nor hash memo.

Single-file generation stays in `export --single-file`, not `publish`. Creating
those copies requires the Alpine.js CDN and its upstream MIT notice; opening
them does not. The offline writer still uses one analysis-cache root, so
`--single-file` cannot be combined with `--resource-root`. The
[usage guide](https://facebookresearch.github.io/neuroai/neuralreport/usage.html)
covers the remaining export and explorer options.
