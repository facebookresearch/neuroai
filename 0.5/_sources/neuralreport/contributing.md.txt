# Contributing to NeuralReport

Use this guide to set up a checkout and verify a change. See the
[architecture reference](architecture.md) for the validation pipeline,
module responsibilities, and cache and report contracts.

## Set up a development checkout

Use Python 3.12 or newer. Follow the [source installation instructions](install.md)
from `neuralreport-repo/` and use a dedicated development environment with
matching NeuralSet and NeuralFetch sources. Install `pytest`, `pytest-mock`,
`mypy`, and `ruff` in that environment. Verify that `neuralreport` imports from
the checkout you are testing rather than an older installed copy.

Installing the package registers the `neuralreport` console command through
`[project.scripts]` in [`pyproject.toml`](https://github.com/facebookresearch/neuroai/blob/main/neuralreport-repo/pyproject.toml). The CLI is the
simplest way to [generate a report](usage.md#how-to-run-a-validation).
Python callers can generate reports with `neural_report()`. See the
[Python API examples](usage.md#machine-readable-verdict-and-the-neural-report-api)
for loading a TOML config, routing a study, and reading the returned verdict.

## Check a change

Run the Python checks from `neuralreport-repo/`:

```bash
python -m pytest tests neuralreport/_analysis
python -m mypy neuralreport
ruff check neuralreport tests
```

Use small synthetic fixtures with disposable report and cache directories.
Reuse fixture setup where it helps, but keep separate cases for distinct
failure paths. Check the observable behavior that the change could affect:

- **Routing:** effective TOML, override precedence, and cache identities.
- **Analysis and verdicts:** values, coordinate labels, missing results, and
  verdict flags. For shared algorithm changes, fix Neuralyze first when
  possible and port with parity checks; preserve intentional differences in
  the vendored `_analysis/` code.
- **Rendering, export, and cache maintenance:** report sections, manifests,
  access decisions, and handling of incomplete or unreadable records.

Run the JavaScript tests with Node.js 22's built-in test runner:

```bash
node --test tests/*.mjs
```

Run a browser check when changing report interactions or offline behavior.
Synthetic checks verify the code path; they do not establish scientific
acceptance for a real study.
