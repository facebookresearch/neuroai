# Benchmark suites

`eeg_lite.yaml` (NeuralBench-EEG-Lite), `meg_lite.yaml` (NeuralBench-MEG-Lite),
`ieeg_lite.yaml` (NeuralBench-iEEG-Lite) and `fmri_lite.yaml` (NeuralBench-fMRI-Lite) are named
lists of `(task, dataset)` evaluations. neuralbench finds the `<device>_<suite>.yaml` files here,
and in the `defaults/suites/` folder of a plugin, and runs them by name (`neuralbench meg lite`).

Lite suites take one default dataset per task category, selected with
`python -m neuralbench.lite --default-datasets`; the method, its checks and when to reselect are in the
"Selecting a Lite suite" section of `docs/neuralbench/benchmark.rst`. NeuralBench-fNIRS has no
Lite suite: no selection beat random suites of default datasets on held-out models, and
NeuralBench-fNIRS (`neuralbench fnirs all`) is cheap.
