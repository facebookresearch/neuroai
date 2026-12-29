# Installation

## Source preview

NeuralReport is not on PyPI. From `neuralreport-repo/` in the NeuroAI checkout,
use a fresh Python 3.12+ Linux environment:

```bash
python -m pip install -r requirements-source.txt .
python -m pip check
```

The requirements file pins NeuralSet and NeuralFetch to the same public
commit. It does not lock transitive dependencies.

Verify the console command with `neuralreport --help`, then see [Usage](usage.md).
