STEEGFormer
===========

.. neuralbench-model:: steegformer

Description
~~~~~~~~~~~

ST-EEGFormer is a ViT pretrained as a masked autoencoder on more than 8M
segments from 12 datasets at 128 Hz, introduced as a deliberately simple
baseline in a study questioning EEG foundation models [#Yang2026]_.  Every
(channel, 125 ms patch) pair is a token; the ``base`` checkpoint has 12 layers
of width 768.

Channel handling
~~~~~~~~~~~~~~~~

Each channel is matched by name to a slot of STEEGFormer's 145-entry montage
vocabulary, after ``channel_mapping`` (``channel_mappings/steegformer.json``)
and falling back to the anode of bipolar names; unmatched channels are
dropped.

Known limitations
~~~~~~~~~~~~~~~~~

* **Memory** -- attention spans all ``n_chans * n_times / 16`` tokens: at the
  config's batch size, an 80 GB GPU fits ~6k tokens (e.g. 128 channels x
  6 s), and ``ClipLoss`` retrieval tasks see half the in-batch negatives of
  the other models.
* **Window length** -- trailing samples that do not fill a 16-sample patch are
  dropped; pretraining used segments of up to 6 s.

References
~~~~~~~~~~

.. [#Yang2026] Yang, Liuyin, et al. "Are EEG Foundation Models Worth It?
   Comparative Evaluation with Traditional Decoders in Diverse BCI Tasks."
   ICLR (2026).
