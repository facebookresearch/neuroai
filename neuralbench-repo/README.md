<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralbench-repo/assets/logo-on-dark.svg">
    <img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralbench-repo/assets/logo-on-light.svg" alt="neuralbench" height="80">
  </picture>
</p>

<p align="center"><strong>Benchmarking NeuroAI models</strong></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralbench-repo/assets/neuralbench_at_a_glance.png" alt="NeuralBench at a glance: the five recording devices and the task categories they cover, and every model's NeuralBench score (0 = Dummy, 100 = perfect) on each device" width="100%">
</p>

`neuralbench` evaluates NeuroAI models (foundation models, task-specific architectures and handcrafted baselines) with one protocol on the downstream tasks of five device benchmarks: **EEG**, **MEG**, **iEEG**, **fMRI** and **fNIRS**. It evaluates models; it does not pretrain them.

**[Documentation](https://facebookresearch.github.io/neuroai/stable/neuralbench/)** · **[Paper](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf)** · **[Models](https://facebookresearch.github.io/neuroai/stable/neuralbench/models/models.html)**

## Install

```console
pip install neuralbench
```

Python 3.12+, and a CUDA GPU for foundation models and whole suites (the quick start's `--debug` step also runs on a CPU). See [Installation](https://facebookresearch.github.io/neuroai/stable/neuralbench/install.html) for uv, source installs, optional dependencies and SLURM.

## Quick start

```console
neuralbench eeg audiovisual_stimulus --download                    # MNE sample dataset, ~1.5 GB
neuralbench eeg audiovisual_stimulus --debug                       # quick local check
neuralbench eeg audiovisual_stimulus -m reve dummy                 # three seeds each
neuralbench eeg audiovisual_stimulus -m reve dummy --plot-cached   # figures and tables
```

The first run asks where to keep data, caches and results; figures and tables go to `SAVE_DIR/outputs/eeg/`. `--plot-cached` reads the runs of the same selection, and scores are normalized against the Dummy baseline. Swap the device and task for any other; `neuralbench <device> all` runs a whole benchmark and `neuralbench <device> lite` its Lite suite (EEG, MEG, iEEG and fMRI). On a SLURM cluster, set the partition first ([execution backend](https://facebookresearch.github.io/neuroai/stable/neuralbench/install.html#execution-backend)).

To evaluate a PyTorch model of your own, with no config in this repository:

```python
from neuralbench import check_model, evaluate_model

print(check_model(my_model, "eeg", "motor_imagery"))  # shapes only, no data
scores = evaluate_model(my_model, "eeg", "audiovisual_stimulus", name="my-model")  # a DataFrame
```

Pass `"lite"` for the Lite suite: three of its seven EEG datasets need a [one-time manual step](https://facebookresearch.github.io/neuroai/stable/neuralbench/run_benchmark.html#manual-download-datasets) first, and four need [optional packages](https://facebookresearch.github.io/neuroai/stable/neuralbench/install.html#optional-dependencies). To compare its scores with the published leaderboards, see [Scoring a new model](https://facebookresearch.github.io/neuroai/stable/neuralbench/run_benchmark.html#release-bundle). The [quickstart tutorials](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/quickstart/index.html) cover the CLI, the Python API and your own model.

## Benchmarks

Each device benchmark is **NeuralBench** (one dataset per task: `neuralbench eeg all`); EEG, MEG, iEEG and fMRI also have a **Lite** suite (a few datasets whose scores track the Extended benchmark, to screen models quickly: `neuralbench eeg lite`). EEG also ships **Extended** in full (every dataset of every task: `neuralbench eeg extended`); on the other devices, `extended` runs the datasets that ship. Report results with the suite and its version, e.g. `NeuralBench-EEG v2.0` or `NeuralBench-EEG-Lite v2.0`. Suites, scores and the evaluation protocol are described in [The benchmark](https://facebookresearch.github.io/neuroai/stable/neuralbench/benchmark.html).

Tasks, one page each: [EEG](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/eeg/index.html) · [MEG](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/meg/index.html) · [iEEG](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/ieeg/index.html) · [fMRI](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/fmri/index.html) · [fNIRS](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/fnirs/index.html) · [EMG](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/emg/index.html) · [ECG](https://facebookresearch.github.io/neuroai/stable/neuralbench/tasks/ecg/index.html) (EMG and ECG tasks belong to no suite).

## Citing

If you use NeuralBench, please cite the [technical report](https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf) of this release and the NeuralBench white paper:

```bibtex
@article{banville2026universal,
  title  = {Universal Brain Model: A unified and scalable architecture for human brain activity},
  author = {Banville, Hubert and d'Ascoli, St{\'e}phane and Dahan, Simon and Gadonneix, Julien and Aristimunha, Bruno and others},
  year   = {2026},
  url    = {https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf},
}

@article{banville2026neuralbench,
  title   = {NeuralBench: A Unifying Framework to Benchmark NeuroAI Models},
  author  = {Banville, Hubert and d'Ascoli, St{\'e}phane and Dahan, Simon and Rapin, J{\'e}r{\'e}my and Careil, Marl{\`e}ne and Benchetrit, Yohann and L{\'e}vy, Jarod and Panchavati, Saarang and Ratouchniak, Antoine and Zhang, Mingfang and Cascardi, Elisa and Begany, Katelyn and Brooks, Teon and King, Jean-R{\'e}mi},
  year    = {2026},
  journal = {arXiv preprint arXiv:2605.08495},
  url     = {https://arxiv.org/abs/2605.08495},
}
```

## Contributing

To add a task or a model, see the [tutorials](https://facebookresearch.github.io/neuroai/stable/neuralbench/auto_examples/guides/02_add_task.html); for the rest, the [contributing guide](https://github.com/facebookresearch/neuroai/blob/main/neuralbench-repo/.github/CONTRIBUTING.md).

## Third-party content

Third party content pulled from other locations are subject to their own licenses and you may have other legal obligations or restrictions that govern your use of that content. In particular, `neuraltrain` and `neuralbench` include code adapted from, and download pretrained models from, third-party projects, which remain under their original licenses at their original repositories, where they can be obtained under those licenses. [`THIRD_PARTY.md`](https://github.com/facebookresearch/neuroai/blob/main/neuraltrain-repo/THIRD_PARTY.md) credits each project and links its governing license.

## License

`neuralbench` is MIT licensed, as found in the LICENSE file.
Also check-out Meta Open Source [Terms of Use](https://opensource.fb.com/legal/terms) and [Privacy Policy](https://opensource.fb.com/legal/privacy).
