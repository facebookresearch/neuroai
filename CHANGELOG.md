# Changelog

Only what users notice: breaking changes (with what to change), notable features, and fixes that change results or performance. One entry per change with its PR, by package, breaking first.

## [Unreleased]

### neuralset

- **Breaking:** Samples are half-open bins `[start + k/f, start + (k+1)/f)` filled by midpoint: outputs can move by one sample at window edges (#470, 473).
- Audio features are resampled with torchaudio (less memory at drift-corrected rates); their caches are recomputed (#499).
- `CrossValidationSplit` materializes one fold of a cross-validation as the `split` column: leave-one-group-out or (stratified) k-fold over the values of `split_by`, optionally within groups of other columns (`within`), with validation drawn from the training values, `valid_split_ratio` being a ratio of the fold's group as in `SklearnSplit` (#356).

### neuralbench

- AXON, an EEG foundation model (`-m axon`, `neuraltrain.models.axon.NtAxon`); `-m all` doesn't include it (#491).
- `--cv {cross_subject,cross_session,within_session}` (`run_benchmark(cv=...)`) evaluates on the folds of MOABB's cross-subject, cross-session or within-session splitters instead of the task's split, as `CrossValidationSplit` presets: the folds are counted on each dataset's events when the configs are built, each runs once on the first grid seed, results carry a `fold` column and tables report the spread across folds (#356).

### neuralfetch

- `Bel2026PetitListen`: audio and stimulus events follow the MEG clock (they drifted by up to 1.7 s); cached events are recomputed (#498).

## [0.5.0] - 2026-12-09

### All packages

- **Breaking:** Study folders, downloads and caches follow the process umask instead of being made world-writable: set up a shared folder once with `exca.utils.setup_shared_folder(root)` and write with `umask 002` (#327, #370, #399).

### neuralset

- **Breaking:** Text features: `HuggingFaceText` embeds the words of `AlignedText` events (`AddAlignedTexts`) in context windows, and `HuggingFaceWord` / `HuggingFaceSentence` embed single events. `AddContextToWords`, `AddConcatenationContext` and `AssignWordSplitAndContext` are removed; their errors name the replacement (#376, #378).
- **Breaking:** Audio and video extractors embed long events in overlapping windows (`context=ContextWindow(...)`: 30 s for HuggingFace audio models, 8 s for video) instead of relying on `ChunkEvents`; audio caches are recomputed (#336, #349, #376).
- **Breaking:** Padding is a per-extractor `batch_transform` (experimental: its form will evolve); `Segmenter(padding=...)` and `SegmentDataset(pad_duration=...)` are removed (#384).
- **Breaking:** `MneRaw.reference` (`BipolarReference`, `CommonAverageReference`, or a list of them) replaces `bipolar_ref` and `IeegExtractor(reference="bipolar")` (#321).
- **Breaking:** `CiftiRoiProjector` is renamed `CiftiProjector` (#407).
- `neuralset.presets`: shared extractor and study configurations (#376).
- Datasets keep their windows as arrays on a shared event store, so small strides over large corpora fit in memory (#395).

### neuralfetch

- Study loaders for the MEG, iEEG, fMRI and fNIRS benchmarks (#435).
- EEG channel positions: about 15 studies whose files hold a cap layout take their positions from a realistic head template, and bipolar channels (e.g. `Fp1-F7`), which had none, sit at their first electrode, so position-based models (`ChannelMerger`, REVE) see different inputs (#353, #389).

### neuraltrain

- **Breaking:** `neuraltrain.augmentations` is removed: use neuralset's `BraindecodeAugmentation` batch transform (#384).
- **Breaking:** `ChannelMerger(subject_layer=...)` replaces `per_subject` / `n_subjects` (#388).
- Foundation models of the benchmark in `neuraltrain.models` (EEG, MEG, iEEG, fMRI and fNIRS), behind the `models` extra (`brainjepa` and `neurostorm` extras for those two), and the Universal Brain Model (`neuraltrain.models.universal_brain`, `neuraltrain.pretrain`) (#435).

### neuralbench

- **Breaking:** NeuralBench covers five recording devices with one task taxonomy (seven categories): NeuralBench-EEG v2.0 and NeuralBench-MEG, -iEEG, -fMRI and -fNIRS v1.0. `neuralbench <device> all` runs NeuralBench (one dataset per task, formerly "Core"), `neuralbench <device> extended` runs NeuralBench-Extended (every validated dataset, formerly `full`), and `neuralbench <device> lite` runs NeuralBench-Lite (EEG, MEG, iEEG and fMRI). `neuralbench --version` prints the suite versions: report results with the suite and its version, e.g. `NeuralBench-EEG v2.0` (#435).
- **Breaking:** Tasks whose scores don't rank models reproducibly across seeds (ICC(1,k) < 0.75) leave the suites; they still run when named, with a leading underscore (e.g. `eeg _parkinsons_diagnosis`) (#435).
- **Breaking:** Participant-level tasks (age, sex, diagnoses) are scored per recording, by majority vote over its windows (#435).
- **Breaking:** Model classes live in `neuraltrain.models`; `neuralbench` keeps the model configs, so `-m <model>` is unchanged (#435).
- **Breaking:** BIOT and REVE preprocessing match their reference implementations, so their scores are not comparable with earlier runs (#334, #403).
- MEG, iEEG, fMRI and fNIRS tasks, models and Lite suites; foundation models for each device, and the Universal Brain Model (`-m universal_brain_<device>`) (#435).
- A run that needs a dataset whose loader is not public yet says so, and multi-task runs skip it with a warning (#435).
- `neuralbench[fmri]` installs what the fMRI tasks read (pybids, nilearn, templateflow) (#435).
- `scripts/release_bundle.py` exports split membership, reference results and per-item floors, to score a new model against the published results (#435).

## [0.4.0] - 2026-10-10

### neuralset

- **Breaking:** An `MneRaw` filter whose FIR design outlasts the recording raises, unless `on_filter_too_long="drop"` (#302, #310).

### neuralfetch

- **Breaking:** `Xu2024Alljoined` and `Xu2025Alljoined` download from NEMAR and ignore OSF / Hugging Face copies: re-run with `--download` (#279).
- `Zyma2019Electroencephalograms` reads all 36 subjects; a study cache written before the fix still holds 35 and is reused: delete `<CACHE_DIR>/name=Zyma2019Electroencephalograms-*` (#289).

### neuraltrain

- LoRA adapters reach braindecode's fused-qkv attention layers, which they bypassed (#302).

### neuralbench

- **Breaking:** `neuralbench.defaults.metrics` moves to `neuralbench.metric_configs`, and each device's defaults live in `defaults/<device>/config.yaml` (#308).
- **Breaking:** Retrieval tasks report and select checkpoints on the retrieval AUC (`inv_norm_rank_mean`) rather than Top-5 accuracy (#302).
- **Breaking:** Scores are not comparable with earlier runs for retrieval tasks, the stream tasks, `emg pose`, `eeg mental_arithmetic`, `clinical_event` and two `p3` variants (#289, #296, #301, #302, #310).
- EEG/EMG Foundation Challenge 2026 stream tasks, `_motor_imagery_stream` and `_sleep_onset_stream`, scored one window at a time per stream, on the new `Dreyer2026Proteus` and `Interaxon2026Muse` studies (#283, #294, #299, #301).
- `--space`: data-representation variants of a task, e.g. MNI and fsaverage for fMRI `image` (#306).
- LP-FT and attentive adaptation presets for foundation models (#305).
- Fixed BENDR and CBraMod LoRA runs, which trained no adapter (#302).
- Fixed `emg pose`, which fed volts too small for `VEMG2Pose` to fit (#296).

## [0.3.1] - 2026-09-10

### neuralbench

- Fixed the adaptation wrappers (`-w`), which skipped models outside the published foundation models, so a locally pretrained `mae` encoder was fine-tuned end to end instead of linear-probed (#249).

## [0.3.0] - 2026-09-09

### neuralset

- A `Study` inside a `Chain` keeps its per-timeline backend; it loaded timelines sequentially and uncached (#240).

### neuralfetch

- **Breaking:** MOABB `>=1.7.1` changes the data of `Haufe2011Eeg`, `Cattan2019Passive`, `MartinezCagigal2023*` and `Lee2019Eeg*`: delete their `timelines.csv` (#226).
- Fixed `Shirazi2024Hbn` reaction times and correctness, taken from the last button press rather than the first (~8% of trials): delete the `name=Shirazi2024Hbn*` cache folders (#234).

### neuraltrain

- `ssl_example`: an MAE pretraining project, the starter kit of the EEG/EMG Foundation Challenge 2026 (#237).

### neuralbench

- **Breaking:** the EEG `reaction_time` task triggers on the contrast-change stimulus rather than the key press, so its scores are not comparable with earlier runs (#234).
- Adaptation strategies for foundation models: linear probe, attentive probe, LoRA and full fine-tuning (#230).
- Bring-Your-Own-Model evaluation API (#241), and `get_default_dataloaders` for a task's dataloaders without an experiment (#209, #228).
- New `emg pose` task: hand-joint angle regression on EMG2Pose (#229).

## [0.2.3] - 2026-07-31

### neuralset

- **Breaking:** `infra_timelines` becomes `timelines.infra` (Step syntax, `ProcessPool` by default) and `Study.version` a top-level field; requires `exca>=0.5.27` (#194).
- fMRI ROI support: `CiftiRoiProjector` for cortical Glasser and subcortical ROIs (#185, #210, #211, #215).

### neuralfetch

- **Breaking:** the THINGS fMRI and MEG studies are combined into `hebart2023things` (#131); NSD downloads require `NSD_ACCEPT_LICENCE` (#105).

### neuralbench

- New EMG `qwerty` keystroke-decoding task (#50).

## [0.2.2] - 2026-05-26

### neuralbench

- New sleep-onset prediction task (#89).

## [0.2.1] - 2026-05-13

Bug fixes only.

## [0.2.0] - 2026-05-06

### neuralfetch

- 116 new public datasets (TUH EEG, ZuCo, ThingsMEG, EEG2Video, HBN, the MOABB collection, ...) (#41).

### neuralbench

- New package: a benchmark for NeuroAI models, with EEG / MEG / fMRI tasks, baseline and foundation-model wrappers, plotting, CLI and tutorials (#42).

## [0.1.1] - 2026-05-05

Bug fixes only.

## [0.1.0] - 2026-04-19

- Initial release.
