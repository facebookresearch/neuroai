<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralreport-on-dark.svg">
    <img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralreport-on-light.svg" alt="neuralreport" height="80">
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

Validate `Fake2025Meg`, a test study built on the MNE sample data (downloaded
on first run), and serve its report:

```bash
neuralreport validate Fake2025Meg --study-folder data --output-dir reports
neuralreport serve --output-dir reports
```

Open the local address printed by `serve`. The
[usage guide](https://facebookresearch.github.io/neuroai/neuralreport/usage.html) covers configuration, the Python API,
serving, and self-contained exports. See the [full documentation](https://facebookresearch.github.io/neuroai/neuralreport/)
and [contributing guide](CONTRIBUTING.md) for more.

## License

See [LICENSE](LICENSE).
