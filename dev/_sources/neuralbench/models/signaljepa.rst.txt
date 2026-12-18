Signal-JEPA
===========

.. neuralbench-model:: signaljepa

Description
~~~~~~~~~~~

Signal-JEPA is a per-channel convolutional encoder followed by a transformer,
pretrained as a joint-embedding predictive architecture (predicting the
latents of masked regions) on Lee2019 / OpenBMI at 128 Hz [#Guetschel2024]_.
Its spatial attention is driven by a channel embedding initialized from 3-D
electrode positions.

Channel handling
~~~~~~~~~~~~~~~~

The convolutional encoder encodes each channel on its own, so NeuralBench puts
the paper's "pre-local" spatial filter in front of it, its best downstream head
[#Guetschel2024]_: a learned linear mix of the recording's channels into a few
virtual channels.  No channel position is read: the channel-embedding table
only feeds the transformer, which NeuralBench does not run.

Notes
~~~~~

* Pretraining used all three Lee2019 / OpenBMI paradigms (motor imagery, ERP,
  SSVEP).

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- the encoder needs 152 samples (1.19 s) per token, so
  shorter windows are zero-padded to one token per channel, with no temporal
  context; scores on 1 s tasks (e.g. ``cvep``) are a lower bound.
* **Read-out** -- the published 16 s checkpoint's transformer output barely
  depends on the input (the paper reports contextual heads frequently at
  chance level with it): its local tokens, about 0.01 per value, are 60 times
  smaller than the position code added to them.  NeuralBench reads the local
  tokens, layer-normalized, since a probe on the raw ones keeps a constant
  prediction on small training sets.  Unlike the paper's flattening head,
  the pooling probes (mean, attentive) do not tell the virtual channels
  apart.
* **Low sampling rate** -- 128 Hz and the 40 Hz low-pass discard
  high-frequency content.

References
~~~~~~~~~~

.. [#Guetschel2024] Guetschel, Pierre, et al. "S-JEPA: towards seamless
   cross-dataset transfer through dynamic spatial attention." Graz BCI
   Conference (2024).
