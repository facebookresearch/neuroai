<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralreport-repo/assets/logo-on-dark.svg">
    <img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralreport-repo/assets/logo-on-light.svg" alt="neuralreport" height="80">
  </picture>
</p>

NeuralReport checks data quality and event alignment and evaluates basic linear
decoding and encoding of stimuli. It produces an interactive HTML report and
a machine-readable record. It is not a replication of a study's analysis.

## Install

NeuralReport is a source preview: it is not on PyPI. From `neuralreport-repo/`
in a fresh Python 3.12+ environment:

```bash
python -m pip install -r requirements-source.txt .
python -m pip check
neuralreport --help
```

## Quickstart

With study data already available locally, generate and serve a report:

```bash
neuralreport validate Grootswagers2022Human --study-folder /path/to/studies --output-dir ./reports --tier light --cluster local
neuralreport serve --output-dir ./reports
```

Open the local address printed by `serve`. The
[usage guide](https://facebookresearch.github.io/neuroai/neuralreport/usage.html) covers configuration, the Python API,
serving, and self-contained exports. See the [full documentation](https://facebookresearch.github.io/neuroai/neuralreport/)
and [contributing guide](CONTRIBUTING.md) for more.

## License

See [LICENSE](LICENSE).
