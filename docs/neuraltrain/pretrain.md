# Pretraining

`neuraltrain.pretrain` trains a transformer by masked reconstruction on any set of
*modalities*: brain recordings of one or several devices, stimulus features
(text, audio, images, video), labels. Each modality is cut into patches and
projected to tokens, the tokens of all modalities form one sequence, and the model
reconstructs the tokens a masking strategy hides from it. The strategy sets the
objective: hidden brain patches give self-supervised pretraining, a hidden stimulus
gives decoding, a hidden brain recording gives encoding, and one model can train on
all three. The Universal Brain Model and TRIBE v2 are trained with it.

```bash
pip install 'neuraltrain[pretrain]'
```

The {doc}`auto_examples/plot_04_pretraining` tutorial runs a small experiment end to
end.

## A training step

1. **Data.** A NeuralSet segmenter cuts windows; a batch holds one tensor per
   extractor, e.g. `(batch, channels, time)` for EEG.
2. **Tokenize.** Each modality's tokenizer patchifies its tensor along named
   position dims (e.g. `space` and `time`), flattens each patch, projects it to the
   model width and adds an embedding per position dim and, optionally, a modality
   embedding.
3. **Mask.** The masking strategy samples a boolean mask over each modality's
   positions. Hidden tokens are replaced by a learned mask token or, with a decoder,
   removed from the encoder's input.
4. **Encode.** The tokens of all modalities, and optional register tokens, form one
   sequence for the encoder, a {py:class}`~neuraltrain.models.transformer.TitanTransformer`
   that attends over the valid tokens only (padded channels and missing modalities
   are left out).
5. **Reconstruct.** An optional decoder receives the encoded tokens with mask tokens
   put back at the hidden positions; each tokenizer projects the hidden positions
   back to patches, and its loss and metrics compare them to the targets.

## An experiment

{py:class}`~neuraltrain.pretrain.main.PretrainingExperiment` holds a run. Projects
write it in YAML; this one pretrains on EEG with channel × time tokens and an MAE
decoder:

```yaml
infra:
  folder: /path/to/results
  cluster: auto  # Slurm when available, else local
  gpus_per_node: 8
  cpus_per_task: 64
data:
  study:
    - {name: Mne2013SampleEeg, path: /path/to/data}
    - {name: SplitEvents, split_by: subject, ratios: {train: 0.8, val: 0.1, test: 0.1}}
  segmenter:
    trigger_query: type == 'Eeg'  # the recordings themselves: windows tile them
    duration: 8.0
    stride: 8.0
    extractors: {}  # filled from the tokenizers
  batch_size: 64  # per GPU
  num_workers: 8
  include_test: true
brain_model_config:
  encoder: {depth: 12, heads: 8, pos_embed: none}  # the tokenizers embed positions
  encoder_dim: 512
  decoder: {depth: 4, heads: 8, pos_embed: none}
  decoder_dim: 256
  n_register_tokens: 4
  tokenizers:
    eeg:
      extractor: &eeg
        name: EegExtractor
        frequency: 200.0
        filter: [0.5, 75.0]
        scaler: RobustScaler
        clamp: 20.0
      patchifiers:
        space:  # one token per channel...
          name: NonOverlapping
          dim: 1
          num_patches: all
          position_extractor: {name: ChannelPositions, neuro: *eeg, n_spatial_dims: 3}
          pos_embed: {name: ChannelPositionEmbeddings}
        time:  # ...and per 0.5 s
          name: NonOverlapping
          dim: -1
          patch_size: 100
          pos_embed: {name: TimeInSeconds}
      targets:
        patch:
          name: Reconstruction
          normalization: true
          loss: {name: MSELoss}
          metrics: [{name: OnlinePearsonCorr, log_name: pearson, dim: 0}]
  train_masking: {name: RandomMask, mask_ratio: 0.75, exact_ratio: true}
  validation_masking:
    random: {name: RandomMask, mask_ratio: 0.75, exact_ratio: true}
    forecasting: {name: ForecastingMask, dim_name: time}
optim:
  name: LightningOptimizer
  optimizer: {name: AdamW, lr: 1.0e-4, kwargs: {weight_decay: 0.02}}
  scheduler: {name: OneCycleLR, kwargs: {max_lr: 1.0e-4, pct_start: 0.1}}
n_epochs: 30
precision: bf16-mixed
gradient_clip_val: 1.0
```

```python
from pathlib import Path

import yaml

from neuraltrain.pretrain import PretrainingExperiment

config = yaml.safe_load(Path("config.yaml").read_text())
experiment = PretrainingExperiment.model_validate(config)
experiment.run()
```

The experiment adds each tokenizer's extractor to the segmenter under the modality's
name, and each patchifier's position extractor under `<modality>_<dim>_positions`.

## Tokenizers

A {py:class}`~neuraltrain.pretrain.tokenizer.Tokenizer` turns one extractor's output
into tokens and back:

| Field | Role |
| --- | --- |
| `extractor` | the NeuralSet extractor of the modality |
| `patchifiers` | how its tensor becomes token positions (below); none gives a single token |
| `feature_encoder` | optional brain model applied to the extractor's tensor before patching, e.g. a `SimplerConv`, shared by the encoder's input and the targets |
| `input_proj` | projection from a flattened patch to the model width: `Mlp` (default), {py:class}`~neuraltrain.pretrain.projections.StridedPatchCnn`, {py:class}`~neuraltrain.pretrain.projections.ConvStackPatchCnn`, `SubjectLayers` (reads the batch's `subject_id`), `ChannelMerger` (reads `channel_positions`; `adapter: true` adds a linear map when its virtual channels don't match the width) or `PatchLayers` |
| `targets` | what is predicted of the patches, by name ({py:class}`~neuraltrain.pretrain.targets.Target`), each through its `head` (the same projections, from the model width) with its loss, `weight` and logged `metrics`: `Reconstruction` (the patch, normalized per patch (MAE-style) with `normalization`; `ignore_zeros` leaves exactly-zero members, e.g. padding or the fMRI medial wall, out of the normalization, the loss and the metrics), `BandEqualizedReconstruction` (a `Reconstruction` of a `(channels, time)` signal patched along time, whose loss weighs the bands of `edges` equally in the fully masked windows' residual, with gains set on each batch so that every band holds the same share of the targets' power), `Codes` (the codes of an online residual vector quantizer instead, {py:class}`~neuraltrain.pretrain.quantization.ResidualQuantizer`, trained with `CodeCrossEntropyLoss`; `noise_tolerance` down-weights patches that look like noise), `Classes` (the class of a categorical patch, as logits) or `PatchStats` (each patch's `mean` and `log_std`, which normalization removes); none for a modality that is only an input |

Extractors whose output is categorical (`LabelEncoder`) are predicted by a `Classes`
target: its loss takes logits, and classification metrics get `task` and
`num_classes` from the data. Every other modality is continuous.

## Patchifiers

`patchifiers` maps each output position dim to a
{py:class}`~neuraltrain.pretrain.patching.Patchifier`; `dim` selects the input axis
it patches. Axes no patchifier names are folded into the patch, so
`{"time": NonOverlapping(dim=-1, patch_size=10)}` on `(batch, channels, time)`
gives one token per 10 samples of all channels. Every patch of a dim has the same
size.

| Patchifier | Patches |
| --- | --- |
| {py:class}`~neuraltrain.pretrain.patching.NonOverlapping` | consecutive chunks of `patch_size`, or `num_patches` chunks (`"all"`: one per index) |
| {py:class}`~neuraltrain.pretrain.patching.NonOverlappingSpatial` | groups of `patch_size` nearby channels, from each example's channel positions |
| {py:class}`~neuraltrain.pretrain.device_patching.FsaveragePatches`, {py:class}`~neuraltrain.pretrain.device_patching.FsLRPatches` | patches of the fsaverage or fs_LR cortical surface (fMRI) |
| {py:class}`~neuraltrain.pretrain.device_patching.SourceDetectorPairs` | fNIRS source-detector pairs with both hemoglobin channels |

Every patchifier also has:

- `position_extractor`: an extractor of the coordinates of each index of the dim,
  e.g. `ChannelPositions` (padded channels are then invalid tokens) or
  `SampleTimes`;
- `pos_embed`: the embedding of the dim's positions (below), `None` for none;
- `num_sampled_patches`: keep that many random valid patches per example for the
  pretraining objective, e.g. 64 of a montage's channels, to bound the sequence
  length; {py:meth}`~neuraltrain.pretrain.model.PretrainedModule.encode` keeps all.

## Positional embeddings

| Embedding | Encodes |
| --- | --- |
| {py:class}`~neuraltrain.pretrain.pos_embedding.AbsoluteEmbeddings` | the index, learned (default) |
| {py:class}`~neuraltrain.pretrain.pos_embedding.SinusoidalEmbeddings` | the index, fixed |
| {py:class}`~neuraltrain.pretrain.pos_embedding.TimeInSeconds` | the time of each token in seconds, so that modalities of different rates align |
| {py:class}`~neuraltrain.pretrain.pos_embedding.ChannelPositionEmbeddings` | 3D channel positions from the `position_extractor`, as Fourier features |
| {py:class}`~neuraltrain.pretrain.device_pos_embedding.MegSensorEmbeddings` | MEG sensor position, orientation and coil type, or name |
| {py:class}`~neuraltrain.pretrain.device_pos_embedding.ChannelFeatureEmbeddings` | iEEG and fNIRS channel position, brain region and type |

Since tokenizers embed positions, the transformers usually take
`pos_embed: none`: their default rotary embedding would number the tokens of the
concatenated sequence.

## The model

{py:class}`~neuraltrain.pretrain.model.PretrainedModel` holds the tokenizers and:

| Field | Role |
| --- | --- |
| `encoder`, `encoder_dim` | the encoder and the token width |
| `decoder`, `decoder_dim` | optional MAE decoder: hidden tokens skip the encoder and are restored before the decoder |
| `decoders` | per-modality decoders, overriding `decoder` |
| `n_register_tokens` | learned tokens appended to the sequence |
| `modality_embedding` | add a learned embedding per modality |
| `modality_dropout` | probability of dropping each modality from a training batch's input |
| `tied_modalities` | groups of modalities with the same positions (e.g. two preprocessings of the same channels) that share their sampled patches and masks |
| `train_masking`, `validation_masking` | the masking strategies (below) |

Modalities absent from the data are skipped when the model is built.

## Masking

| Strategy | Hides |
| --- | --- |
| {py:class}`~neuraltrain.pretrain.masking.RandomMask` | a fraction of every modality's tokens (`exact_ratio`: exactly that fraction of each example's valid tokens) |
| {py:class}`~neuraltrain.pretrain.masking.SpatialBlockMask` | random tokens with their nearest channels, and optionally neighboring time patches |
| {py:class}`~neuraltrain.pretrain.masking.DimensionMask` | whole slices along a dim, e.g. time steps or channels |
| {py:class}`~neuraltrain.pretrain.masking.ForecastingMask` | everything past a random cutoff along a dim |
| {py:class}`~neuraltrain.pretrain.masking.ModalityMask` | every token of one modality |
| {py:class}`~neuraltrain.pretrain.masking.CombinedMask` | the union of several strategies' masks |
| {py:class}`~neuraltrain.pretrain.masking.MultiMask` | one of several strategies, drawn per step (`weights`) |
| {py:class}`~neuraltrain.pretrain.masking.SubsampledMask` | one strategy's tokens for reconstruction, and removes another's from the input |

`modality` restricts any strategy to one modality, e.g. `RandomMask(modality="eeg")`.
Padded positions are never hidden, hence never targets.

`train_masking` is one strategy, one encoder pass per step: use `MultiMask` to train
on several objectives. `validation_masking` maps labels to strategies, each scored
in its own pass, so a model trained on random masks can be validated as an encoder
and a decoder:

```yaml
train_masking:
  name: MultiMask
  masks:
    - {name: RandomMask, mask_ratio: 0.5}
    - {name: ModalityMask, modality: neuro}
    - {name: ModalityMask, modality: text}
validation_masking:
  encoding: {name: ModalityMask, modality: neuro}
  decoding: {name: ModalityMask, modality: text}
```

## Outputs and logs

{py:meth}`PretrainedModule.forward(batch, masking) <neuraltrain.pretrain.model.PretrainedModule.forward>`
returns `outputs[modality][label][target]`
({py:class}`~neuraltrain.pretrain.targets.TargetOutput`): the target's `pred` (its
predictions at the hidden positions, `(n_hidden, n_outputs)`), `target` and `mask`
(dense, over all positions).

Each target's loss is computed over its hidden positions, multiplied by its `weight`
and by the fraction of the batch's examples it scores, so that a term estimated on a few windows (e.g. the stimulus of a batch of
mostly resting-state windows) weighs little. Logged keys:

| Key | Value |
| --- | --- |
| `train/{modality}/{target}/loss`, `train/{modality}/{target}/{metric}` | training terms |
| `val/{label}/{modality}/{target}/loss`, `val/{label}/{modality}/{target}/{metric}` | validation, per `validation_masking` label (`test/...` at test time) |
| `train/{modality}/loss`, `val/{label}/{modality}/loss` | the modality's weighted sum over its targets |
| `train/loss_epoch`, `val/loss` | total loss |
| `{split}/neuro_loss` | the total over brain modalities only |

`monitor` selects the key that picks the best checkpoint and drives `patience`;
`val/neuro_loss` keeps a stimulus term that overfits early from picking it.

## Data

{py:class}`~neuraltrain.pretrain.main.Data` builds the loaders from a study chain and
a segmenter. The events need a `split` column with `train` and `val` (and `test`
with `include_test`), e.g. from {py:class}`~neuraltrain.pretrain.transforms.SplitEvents`.
`num_workers` is required; `eval_batch_size` and `eval_num_workers` set the
validation loaders apart. `Data.prepare()` fills the study and extractor caches
without training, e.g. as a CPU job ahead of the GPU run.

- {py:class}`~neuraltrain.pretrain.sampling.Sampling` draws the windows with a share
  per study (or any column) instead of in proportion to their number, from uniform
  (`exponent: 0`) to natural (`exponent: 1`), and sets the epoch length
  (`train_samples`).
- {py:class}`~neuraltrain.pretrain.segmenter.DeviceSegmenter` cuts each device's
  recordings into windows of its own duration, e.g. 30 s of fNIRS beside 8 s of
  EEG, in one dataset.

## The experiment's options

| Fields | Role |
| --- | --- |
| `n_epochs`, `max_steps`, `patience`, `limit_*_batches`, `accumulate_grad_batches`, `gradient_clip_val` | training length and optimization; `accumulate_grad_batches` divides `data.batch_size` |
| `optim` | a {py:class}`~neuraltrain.optimizers.base.LightningOptimizer`; its scheduler is built with `total_steps` |
| `infra.gpus_per_node`, `infra.nodes`, `strategy`, `precision` | hardware; `strategy` defaults to FSDP on several GPUs |
| `compile_model`, `compile_mode` | `torch.compile` each transformer block |
| `save_checkpoints`, `checkpoint_path`, `load_checkpoint`, `test_only`, `test_checkpoint` | checkpoints: `best.ckpt` and `last.ckpt` in `infra.folder`; a run resumes from `last.ckpt` unless `load_checkpoint: false`; the final test reads the best checkpoint by default |
| `wandb_config` | Weights & Biases logging |
| `callbacks` | opt-in callbacks (below) |

A run writes its `config.yaml` to `infra.folder`, and logs a summary of the events
per study and split, the number of windows per split, a per-layer parameter table
and whether it starts from scratch or resumes.

## Callbacks

| Callback | Does |
| --- | --- |
| {py:class}`~neuraltrain.pretrain.callbacks.EpochCheckpoint` | keeps a checkpoint every few epochs |
| {py:class}`~neuraltrain.pretrain.callbacks.StepCheckpoint` | rewrites `last.ckpt` every few steps, to resume within long epochs |
| {py:class}`~neuraltrain.pretrain.callbacks.StimulusDropout` | drops the stimulus targets of studies that repeat their stimuli too often |
| {py:class}`~neuraltrain.pretrain.callbacks.ReconstructionMonitor` | W&B figures of a fixed validation batch's reconstruction: overlay, PSD, per-channel correlation, topomap |
| {py:class}`~neuraltrain.pretrain.callbacks.TrainMaskingMonitor` | W&B figure of a training example and its mask |
| {py:class}`~neuraltrain.pretrain.callbacks.GradNorm` | the global gradient norm |
| {py:class}`~neuraltrain.pretrain.callbacks.LinearProbeMonitor` | cross-validated ridge decoding and encoding between the frozen representations of a brain and a stimulus modality |

## Pretrained encoders

{py:func}`~neuraltrain.pretrain.encoder.load_pretrained_model` rebuilds the
{py:class}`~neuraltrain.pretrain.model.PretrainedModule` of a checkpoint and its
run's `config.yaml`, or of a release: a Hugging Face repository
(`hf://<repo>[@<revision>]`) or a local folder with `config.json` and
`model.safetensors`. Configs of older runs are upgraded on load.
{py:func}`~neuraltrain.pretrain.encoder.load_encoder` wraps the encoder of one
device as a {py:class}`~neuraltrain.pretrain.encoder.PretrainedEncoder`, which maps a
window and its channel positions to the encoder's tokens:

```python
from neuraltrain.pretrain.encoder import load_encoder

encoder = load_encoder("hf://facebook/universal-brain-base", device="eeg")
encoder = load_encoder(run / "best.ckpt", run / "config.yaml", device="eeg")
tokens = encoder(x, channel_positions)
```

NeuralBench evaluates such encoders through the
{py:class}`~neuraltrain.models.universal_brain.UniversalBrain` model, e.g.
`neuralbench eeg lite -m universal_brain_eeg --checkpoint <run folder | checkpoint | release>`.

## Device components

The components that know a device are registered when their module is imported:
import it before validating a config that names them (loading an encoder imports
them all).

- `neuraltrain.pretrain.device_patching`: fsaverage and fs_LR surface
  patches, fNIRS source-detector pairs;
- `neuraltrain.pretrain.device_pos_embedding`: MEG sensor and iEEG or fNIRS
  channel embeddings;
- `neuraltrain.pretrain.extractors`: their extractors (MEG channel names and
  spatial whitening, iEEG channel features, paired fNIRS channels and head
  positions).
