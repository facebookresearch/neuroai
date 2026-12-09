<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralset-repo/assets/logo-on-dark.svg">
    <img src="https://raw.githubusercontent.com/facebookresearch/neuroai/main/neuralset-repo/assets/logo-on-light.svg" alt="neuralset" height="80">
  </picture>
</p>

A Python toolkit for building neuroimaging data pipelines — from raw data
to AI-ready batched tensors.

- **Event-driven processing** with typed, validated DataFrames
- **Multi-modal extractors** for MEG, EEG, iEEG, EMG, fNIRS, fMRI, spikes, kinematics, text, image, audio, video
- **Caching and remote compute** via [exca](https://github.com/facebookresearch/exca)

## Install

```bash
pip install neuralset
pip install neuralfetch  # optional: studies of public datasets
```

## Quickstart

```python
import neuralset as ns

# Load a study and download its data (MNE sample, ~1.6GB on first run).
study = ns.Study(name="Mne2013Sample", path=ns.CACHE_FOLDER)
study.download()
events = study.run()

# Configure extractors
meg = ns.extractors.MegExtractor(frequency=100.0, filter=(0.5, 30))

# Segment around triggers and build a dataset
segmenter = ns.Segmenter(
    extractors=dict(meg=meg),
    trigger_query='type == "Stimulus"',
    start=-0.1, duration=0.5,
)
dataset = segmenter.apply(events)
batch = dataset.load_all()
```

## Documentation

[facebookresearch.github.io/neuroai/neuralset](https://facebookresearch.github.io/neuroai/neuralset/index.html):
installation, an interactive example builder, tutorials and the API reference.

## Citation

If you use `NeuralSet` in your research, please cite [NeuralSet: A High-Performing Python Package for Neuro-AI](https://arxiv.org/abs/2605.03169):

```bibtex
@article{king2026neuralset,
  title   = {NeuralSet: A High-Performing Python Package for Neuro-AI},
  author  = {King, J-R. and Bel, C. and Evanson, L. and Gadonneix, J. and Houhamdi, S. and L{\'e}vy, J. and Raugel, J. and Santos Revilla, A. and Zhang, M. and Bonnaire, J. and Caucheteux, C. and D{\'e}fossez, A. and Desbordes, T. and Diego-Sim{\'o}n, P. and Khanna, S. and Millet, J. and Orhan, P. and Panchavati, S. and Ratouchniak, A. and Thual, A. and Brooks, T. and Begany, K. and Benchetrit, Y. and Careil, M. and Banville, H. and d'Ascoli, S. and Dahan, S. and Rapin, J.},
  year    = {2026},
  journal = {arXiv preprint arXiv:2605.03169},
  url     = {https://arxiv.org/abs/2605.03169},
}
```

## Third-party content

References to third-party content from other locations are subject to
their own licenses and you may have other legal obligations or
restrictions that govern your use of that content.

## License

This project is licensed under the MIT License. See [LICENSE](https://github.com/facebookresearch/neuroai/blob/main/neuralset-repo/LICENSE) for details.
