# neuraltrain.pretrain

Pretraining by masked reconstruction: each modality (brain recordings, stimulus
features, labels) is patchified into tokens, the tokens of all modalities form one
transformer sequence, and the model reconstructs the tokens a masking strategy hides.
Hiding brain patches gives self-supervised pretraining, hiding a stimulus decoding,
hiding the brain encoding.

```bash
pip install 'neuraltrain[pretrain]'
```

The [pretraining guide](../../../docs/neuraltrain/pretrain.md) describes the
components and their options; the
[pretraining tutorial](../../../docs/neuraltrain/tutorials/plot_04_pretraining.py)
runs a small experiment end to end.

| Module | Holds |
| --- | --- |
| `main.py` | `PretrainingExperiment`, the run, and `Data`, its loaders |
| `model.py` | `PretrainedModel`, the config, and `PretrainedModule`, the model: tokenize, mask, encode, reconstruct |
| `tokenizer.py` | `Tokenizer`: a modality's extractor, patchifiers, projections, targets, loss and metrics |
| `patching.py`, `device_patching.py` | patchifiers: regular chunks and channel groups; fMRI surface patches and fNIRS source-detector pairs |
| `pos_embedding.py`, `device_pos_embedding.py` | positional embeddings: index, time in seconds, channel position; MEG sensors and iEEG and fNIRS channels |
| `masking.py` | masking strategies, which define the objectives |
| `projections.py`, `quantization.py`, `losses.py` | patch CNN projections, residual quantization of targets, reconstruction losses |
| `pl_module.py` | the Lightning module: per-modality losses, metrics and logs |
| `callbacks.py` | checkpoints, stimulus dropout, monitors, linear probe |
| `sampling.py`, `segmenter.py`, `dataloader.py`, `transforms.py` | data: per-study sampling, per-device windows, batch packing, splits |
| `extractors.py` | extractors of the device components: MEG channel names and whitening, iEEG channel features, fNIRS pairs and head positions |
| `encoder.py` | checkpoints and releases as standalone encoders (`load_encoder`), for NeuralBench |
| `named.py`, `utils.py` | `NamedTensor`, a tensor with named dims; `FeatureSpec`, the shape of a feature stream |
