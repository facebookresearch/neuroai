EEG-DINO
========

.. neuralbench-model:: eegdino

Description
~~~~~~~~~~~

EEG-DINO is a ViT-style encoder pretrained by DINOv2-style hierarchical
self-distillation on the TUH EEG Corpus (TUEG, ~9,000 h) at 200 Hz
[#Wang2025b]_.  It reuses CBraMod's time-frequency patch embedding (1 s
patches, 200 samples) and adds a learned one-hot embedding over 19 channel
slots.  NeuralBench uses the ``medium`` checkpoint (16 layers, width 512),
the largest braindecode hosts (the authors also released a larger one).

Channel handling
~~~~~~~~~~~~~~~~

The model takes at most 19 channels and assigns slot ``i`` to input channel
``i`` whatever its name; the reference fine-tuning code also feeds other
montages (e.g. TUAB/TUEV bipolar derivations) positionally.  A learned 1x1
``Conv1d`` channel adapter (random initialization) projects the dataset
channels to 19 virtual channels.

Known limitations
~~~~~~~~~~~~~~~~~

* **Amplitude scale** -- the model does not rescale its input, so the
  amplitude unit is load-bearing.
* **19 channel slots** -- richer montages are compressed to 19 virtual
  channels.

References
~~~~~~~~~~

.. [#Wang2025b] Wang, Xujia, et al. "EEG-DINO: Learning EEG Foundation Models
   via Hierarchical Self-Distillation." MICCAI (2025).
