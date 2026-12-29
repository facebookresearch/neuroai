# Models

`neuraltrain.models` registers about 180 model configs: NeuralTrain's own
architectures, every braindecode model, and wrappers of published foundation models
with their pretrained weights. All of them build from a
{py:class}`~neuraltrain.models.base.BrainModelBuildContext` (see {doc}`concepts`), so
any of them can be swapped into a training loop by changing `name`.

NeuralBench evaluates these models on its tasks, and documents each foundation model
(its checkpoint, the preprocessing it expects, how a dataset's channels reach it) on
its {doc}`model pages </neuralbench/models/models>`; the API reference lists every
class with its fields.

## NeuralTrain's architectures

| Config | Model |
| --- | --- |
| {py:class}`~neuraltrain.models.simpleconv.SimpleConv`, {py:class}`~neuraltrain.models.simpleconv.SimpleConvTimeAgg` | 1-D convolutional encoder from brainmagick, with an optional channel merger and subject layers; `SimpleConvTimeAgg` adds temporal aggregation and output heads |
| {py:class}`~neuraltrain.models.simplerconv.SimplerConv` | strided convolutional encoder in the style of BENDR and wav2vec 2.0 |
| {py:class}`~neuraltrain.models.conv_transformer.ConvTransformer` | a convolutional encoder, then a transformer |
| {py:class}`~neuraltrain.models.mae.MaeEncoder` | transformer over channel × time patches with Fourier channel-position embeddings, pretrained by `ssl_example` |
| {py:class}`~neuraltrain.models.linear.Linear` | linear readout, optionally per subject |
| {py:class}`~neuraltrain.models.freqbandnet.FreqBandNet` | learnable sinc filterbank, band power and log |
| {py:class}`~neuraltrain.models.green.Green` | learnable wavelets and Riemannian layers |
| {py:class}`~neuraltrain.models.fmri_mlp.FmriMlp`, {py:class}`~neuraltrain.models.fmri_mlp.FmriLinear` | fMRI decoders from MindEye |
| {py:class}`~neuraltrain.models.sit.SiTConfig`, {py:class}`~neuraltrain.models.ms_sit.MSSiTConfig` | surface vision transformers for fMRI on the cortical surface |
| {py:class}`~neuraltrain.models.connectome.NtConnectome`, {py:class}`~neuraltrain.models.brainnetcnn.NtBrainNetCNN`, {py:class}`~neuraltrain.models.brain_network_transformer.NtBrainNetworkTransformer`, {py:class}`~neuraltrain.models.identity.NtIdentity` | fMRI baselines over parcel time series or their connectome |

## braindecode models

With the `models` extra, every model braindecode exports is registered under its
braindecode name (`EEGNet`, `ShallowFBCSPNet`, `Deep4Net`, `EEGConformer`, `BIOT`,
...) as a {py:class}`~neuraltrain.models.base.BaseBrainDecodeModel`:

- `kwargs` holds the model's constructor arguments; the shapes come from the
  context (`n_chans`, `n_times`, `n_outputs`, and `chs_info` or `sfreq` for models
  that need them).
- `from_pretrained_name` loads weights from the Hugging Face Hub with braindecode's
  `from_pretrained`; pin `from_pretrained_revision` to a commit so that the weights
  are part of the config.

```python
from neuraltrain import models

config = models.BaseBrainModelConfig.model_validate(
    {"name": "ShallowFBCSPNet", "kwargs": {"n_filters_time": 20}}
)
```

## Foundation models

These configs load a published model with its authors' weights and adapt it to any
dataset: they map the dataset's channels onto the model's, resample or crop the input
to what the model was pretrained on, and are mostly *headless*, returning the
encoder's tokens for a downstream head (NeuralBench's linear or attentive probes,
fine-tuning or LoRA).

| Device | Configs |
| --- | --- |
| EEG, MEG, iEEG | {py:class}`~neuraltrain.models.labram.NtLabram`, {py:class}`~neuraltrain.models.reve.NtReve`, {py:class}`~neuraltrain.models.axon.NtAxon`, {py:class}`~neuraltrain.models.luna.NtLuna`, {py:class}`~neuraltrain.models.bendr.NtBendr`, {py:class}`~neuraltrain.models.eegpt.NtEegpt`, {py:class}`~neuraltrain.models.codebrain.NtCodeBrain`, {py:class}`~neuraltrain.models.diver1.NtDiver1`, {py:class}`~neuraltrain.models.neurorvq.NtNeuroRVQ`, {py:class}`~neuraltrain.models.signaljepa.NtSignalJepa`, {py:class}`~neuraltrain.models.steegformer.NtSteegformer`, {py:class}`~neuraltrain.models.brainomni.NtBrainOmni`, {py:class}`~neuraltrain.models.bbl.NtBbl`, {py:class}`~neuraltrain.models.meggpt.NtMegGpt`, {py:class}`~neuraltrain.models.megxl.NtMegXl`, {py:class}`~neuraltrain.models.brainbert.NtBrainBERT`, {py:class}`~neuraltrain.models.brant.NtBrant`, {py:class}`~neuraltrain.models.duin.NtDuIN`, {py:class}`~neuraltrain.models.epint.NtEpiNT`, {py:class}`~neuraltrain.models.mvpformer.NtMVPFormer`, {py:class}`~neuraltrain.models.popt.NtPopulationTransformer`, {py:class}`~neuraltrain.models.barista.NtBaRISTA`, {py:class}`~neuraltrain.models.braincodes.NtBrainCodes` |
| fNIRS | {py:class}`~neuraltrain.models.fnirs.GeoNirs`, {py:class}`~neuraltrain.models.fnirs.JungMae`, {py:class}`~neuraltrain.models.fnirs.NtMtReNirs`, {py:class}`~neuraltrain.models.fnirs.NtFnirsT`, {py:class}`~neuraltrain.models.fnirs.NtFnirsPreT`, {py:class}`~neuraltrain.models.fnirs.NtFnirs4D` |
| fMRI | {py:class}`~neuraltrain.models.brainjepa.model.NtBrainJepaVitB`, {py:class}`~neuraltrain.models.brainmass.model.NtBrainMass`, {py:class}`~neuraltrain.models.brainsemantoks.model.NtBrainSemantoks`, {py:class}`~neuraltrain.models.brainof.NtBrainOF`, {py:class}`~neuraltrain.models.cortexmae.model.NtCortexMae`, {py:class}`~neuraltrain.models.cortexmae.model.NtCortexMaeParcel`, {py:class}`~neuraltrain.models.cortexmae.model.NtCortexMaeVolume`, {py:class}`~neuraltrain.models.cortexmae_readyneuro.model.NtCortexMaeReadyNeuro`, {py:class}`~neuraltrain.models.neurostorm.model.NtNeuroStorm`, {py:class}`~neuraltrain.models.omnifmri.model.NtOmniFmri`, {py:class}`~neuraltrain.models.swift.model.NtSwift` |
| All five | {py:class}`~neuraltrain.models.universal_brain.UniversalBrain`: one device's encoder of a {doc}`pretrain` checkpoint or release |

Weights download on first use, from the Hugging Face Hub or the authors' release,
into a cache folder. Brain-JEPA, CortexMAE-ReadyNeuro and NeuroSTORM need the
`brainjepa` extra, the `cortexmae_readyneuro` extra and the `neurostorm` dependency
group.

## Building blocks

Sub-component configs to compose a model from (see {doc}`auto_examples/plot_01_models`):

| Config | Component |
| --- | --- |
| {py:class}`~neuraltrain.models.common.ChannelMerger` | attention over channel positions onto a fixed number of virtual channels, so one model reads any montage; positions are embedded by {py:class}`~neuraltrain.models.common.FourierEmb` |
| {py:class}`~neuraltrain.models.common.SubjectLayers`, {py:class}`~neuraltrain.models.common.LowRankSubjectLayers` | one linear projection per subject, or a shared projection plus low-rank subject terms |
| {py:class}`~neuraltrain.models.common.PatchLayers` | one linear projection per patch, e.g. a readout per cortical patch |
| {py:class}`~neuraltrain.models.common.Mlp` | multilayer perceptron, e.g. a projection head |
| {py:class}`~neuraltrain.models.common.TemporalDownsampling` | strided convolution over time |
| {py:class}`~neuraltrain.models.transformer.TitanTransformer` | TorchTitan Llama blocks over the valid tokens of each sequence, with rotary or sinusoidal positions |
| {py:class}`~neuraltrain.models.conformer.Conformer` | convolution-augmented transformer |
| {py:class}`~neuraltrain.models.preprocessor.OnTheFlyPreprocessor` | bad-channel detection, scaling and clamping inside the model |
| {py:class}`~neuraltrain.models.diffusion_prior.DiffusionPrior` | MindEye's diffusion prior |

## Adding a model

A model is a {py:class}`~neuraltrain.models.base.BaseBrainModelConfig` subclass
whose `build` takes context fields by name and returns an `nn.Module`; importing its
module registers it. Inside `neuraltrain.models`, import the module in
`neuraltrain/models/__init__.py`; `test_base.py` checks that every `build` parameter
is a context field. NeuralBench's {doc}`/neuralbench/auto_examples/guides/03_add_model`
guide evaluates a new model on its tasks.
