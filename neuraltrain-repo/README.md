<p align="center">
  <img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuraltrain-repo/assets/logo-on-light.svg#gh-light-mode-only" alt="neuraltrain" height="80"><img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuraltrain-repo/assets/logo-on-dark.svg#gh-dark-mode-only" alt="neuraltrain" height="80">
</p>

# neuraltrain

Models, losses, metrics and optimizers for brain recordings, each a typed config that
builds its PyTorch object, and `neuraltrain.pretrain`, a framework to pretrain
transformers on brain recordings and stimulus features by masked reconstruction.

- **Models**: neuraltrain's architectures, every braindecode model, and EEG, MEG,
  iEEG, fMRI and fNIRS foundation models with their pretrained weights, all built
  from the shapes of the data through one `BrainModelBuildContext`.
- **Objectives**: every `torch.nn` loss, `torchmetrics` metric and `torch.optim`
  optimizer and scheduler, chosen by name, plus contrastive losses, retrieval
  metrics and schedulers of its own.
- **Experiments**: a grid launcher, logger configs, and two example projects to start
  from: [`project_example`](https://github.com/facebookresearch/neuroai/tree/main/neuraltrain-repo/project_example) (supervised) and
  [`ssl_example`](https://github.com/facebookresearch/neuroai/tree/main/neuraltrain-repo/ssl_example) (self-supervised).
- **Pretraining**: [`neuraltrain.pretrain`](https://github.com/facebookresearch/neuroai/tree/main/neuraltrain-repo/neuraltrain/pretrain), the framework
  the Universal Brain Model and TRIBE v2 are trained with.

## Install

```bash
pip install neuraltrain                # configs, and the models that need only PyTorch
pip install 'neuraltrain[all]'         # + braindecode and pretrained models, Lightning, W&B
pip install 'neuraltrain[pretrain]'    # + neuraltrain.pretrain
```

## Quickstart

```python
import torch

from neuraltrain import BaseLoss, BaseMetric, LightningOptimizer, models

context = models.BrainModelBuildContext(
    n_spatial_locations=64, n_temporal_samples=256, n_outputs=4
)
model = models.SimpleConvTimeAgg(hidden=32, merger_config=None).build_from_context(context)
loss = BaseLoss(name="CrossEntropyLoss").build()
accuracy = BaseMetric(
    name="Accuracy", log_name="acc", kwargs={"task": "multiclass", "num_classes": 4}
).build()
optimizer = LightningOptimizer(optimizer={"name": "AdamW", "lr": 1e-3}).build(
    model.parameters()
)["optimizer"]

x, y = torch.randn(8, 64, 256), torch.randint(0, 4, (8,))  # (batch, channels, time)
logits = model(x)
loss(logits, y).backward()
optimizer.step()
accuracy.update(logits, y)
```

Each object starts as a config, so `{"name": "EEGNet", "kwargs": {"drop_prob": 0.5}}`
in an experiment's YAML selects a model as well as Python does.

## Documentation

[facebookresearch.github.io/neuroai/neuraltrain](https://facebookresearch.github.io/neuroai/neuraltrain/index.html),
built from [`docs/neuraltrain`](https://github.com/facebookresearch/neuroai/tree/main/docs/neuraltrain): concepts, models, the
pretraining guide, the example projects and executable tutorials.

## Citation

If you use `NeuralTrain` in your research, please cite [A foundation model of vision, audition, and language for in-silico neuroscience](https://ai.meta.com/research/publications/a-foundation-model-of-vision-audition-and-language-for-in-silico-neuroscience/):

```bibtex
@article{dAscoli2026TribeV2,
  title={A foundation model of vision, audition, and language for in-silico neuroscience},
  author={d'Ascoli, St{\'e}phane and Rapin, J{\'e}r{\'e}my and Benchetrit, Yohann and Brooks, Teon and Begany, Katelyn and Raugel, Jos{\'e}phine and Banville, Hubert and King, Jean-R{\'e}mi},
  year={2026}
}
```

## Third-party content

Third party content pulled from other locations are subject to their own licenses and you may have other legal obligations or restrictions that govern your use of that content. In particular, `neuraltrain` and `neuralbench` include code adapted from, and download pretrained models from, third-party projects, which remain under their original licenses at their original repositories, where they can be obtained under those licenses. [`THIRD_PARTY.md`](https://github.com/facebookresearch/neuroai/blob/main/neuraltrain-repo/THIRD_PARTY.md) credits each project and links its governing license.

## License

This project is licensed under the MIT License. See [LICENSE](https://github.com/facebookresearch/neuroai/blob/main/neuraltrain-repo/LICENSE) for details.
