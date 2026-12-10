# Installation

```bash
pip install neuralbench
```

NeuralBench needs Python 3.12 or newer, and a CUDA GPU for foundation models and
whole suites. Without one, training runs on the CPU, which is enough for
`--debug` and for `evaluate_model` on a small model. `--download` and
`--plot-cached` need no GPU, nor does `--prepare` unless the task's targets come
from a vision or audio model (as `eeg image`). The install takes about 6.5 GB,
mostly the CUDA libraries of `torch`: without a GPU, install the CPU build of
`torch` first (`--index-url https://download.pytorch.org/whl/cpu`, or
`--torch-backend=cpu` with uv).

## GPU drivers

`pip` installs the default PyPI `torch`, built for the newest CUDA release. If
`python -c "import torch; print(torch.cuda.get_device_capability(0))"` fails
(typically `The NVIDIA driver on your system is too old`), install a build that
matches your driver, for example CUDA 12.6:

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

## Install with uv

[uv](https://docs.astral.sh/uv/) works as a drop-in replacement for `pip`, and
fetches its own Python if the system one is older than 3.12:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install neuralbench
```

`uv venv` installs no `pip`: run the `pip` commands of this page as `uv pip`.
For a driver-matched `torch`, use `--torch-backend=cu126` (or `auto`) rather
than `--index-url`, which in uv replaces PyPI for every dependency. uv does not
read `pip.conf`: pass an internal mirror with `--extra-index-url`.

(developer-install)=
## Install from source

From the repository root, in editable mode with the development tools
(`pytest`, `ruff`, `mypy`, `pre-commit`). Install the four packages together, or
pip takes the released `neuralset`, `neuraltrain` and `neuralfetch` from PyPI:

```bash
pip install -e neuralset-repo -e neuraltrain-repo -e neuralfetch-repo -e 'neuralbench-repo/.[dev]'
pre-commit install
```

(optional-dependencies)=
## Optional dependencies

Some datasets need a package that `neuralbench` does not install; the error
names it, with its `pip install` command. The most common:

| Package | Needed by |
| --- | --- |
| `moabb>=1.7.1` | MOABB datasets, including the `eeg motor_imagery` and `eeg p3` defaults |
| `eegdash>=0.8.2` | EEG-Dash datasets, including `emg pose` |
| `pyicu`, `polyglot`, `pycld2`, `morfessor` | `eeg typing` (Lite) |
| `moviepy>=2.2.1` | video datasets, including `eeg video` (Lite) |
| `python-calamine` | `eeg emotion` (Lite) |

Two need a system program too: DataLad datasets (THINGS-MEG, THINGS-fMRI, WAND)
need `git-annex`, and `pyicu` (`eeg typing`) builds against the ICU library
(`libicu-dev` and `pkg-config` on Debian or Ubuntu).

`pip install 'neuralbench[fmri]'` adds what the fMRI tasks need: `pybids` for the
BIDS fMRI datasets (e.g. NSD), `nilearn` and `templateflow` for the spaces.
`pip install 'neuralbench[wandb]'` adds Weights & Biases logging.

(pretrained-weights)=
## Pretrained model weights

Foundation-model checkpoints are downloaded from the HuggingFace Hub the first
time a model is built, then read from the local cache. Where compute nodes have
no network, build each model once on a machine that has it, with `HF_HOME` on
a filesystem the jobs can read.

(first-run-configuration)=
## Configuration

The first run asks for three folders (Enter keeps the default, under
`~/neuralbench/`) and an optional W&B server, and saves them to
`~/.neuralbench/config.json`:

- **`CACHE_DIR`**: preprocessed data and targets.
- **`SAVE_DIR`**: results.
- **`DATA_DIR`**: downloaded datasets.

The prompt needs a terminal. In a batch job, CI or a notebook, write the file
first. It needs these six keys (`USER`, `ENTITY_NAME` and `PROJECT_NAME` only
label runs):

```json
{
  "USER": "your-username",
  "ENTITY_NAME": "your-username",
  "PROJECT_NAME": "neuralbench",
  "DATA_DIR": "/path/to/data",
  "CACHE_DIR": "/path/to/cache",
  "SAVE_DIR": "/path/to/results"
}
```

The other keys are optional: `CLUSTER`, `N_CPUS`, `WANDB_HOST` and the SLURM
keys below.

(execution-backend)=
### Execution backend

`CLUSTER` decides where `--prepare` and training jobs run:

- **`"auto"`** (default): on SLURM when it is detected, otherwise in-process,
  as `null`. Training on SLURM goes to `SLURM_PARTITION`, or to the cluster's
  default partition when it is empty.
- **`null`**: locally, in-process, with the full config (unlike `--debug`,
  which subsamples the data and trains for 2 epochs of 5 batches).
- **`"slurm"`**: always on SLURM.

`SLURM_ACCOUNT` applies to every job and `SLURM_QOS` to training jobs; cache
jobs use
`SLURM_EXTRACTOR_QOS`, or `SLURM_CPU_PARTITION` and `SLURM_CPU_QOS` when they
need no GPU; `SLURM_CONSTRAINT` restricts the nodes. Set them in the config:
jobs go through submitit, which ignores `SBATCH_*` variables.

### Weights & Biases

Logging is off unless `WANDB_HOST` is set (with the `wandb` extra and
`WANDB_API_KEY` exported). Results go to `SAVE_DIR` either way.

### Custom config location

`NEURALBENCH_CONFIG` points `neuralbench` at another config file, read at every
start:

```bash
export NEURALBENCH_CONFIG=/path/to/my/neuralbench-config.json
```
