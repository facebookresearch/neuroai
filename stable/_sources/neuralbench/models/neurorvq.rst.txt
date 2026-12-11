NeuroRVQ
========

.. neuralbench-model:: neurorvq

Description
~~~~~~~~~~~

NeuroRVQ is a transformer pretrained to predict, for masked patches, the codes
of a multi-scale residual vector-quantization tokenizer [#Barmpas2025]_.  It
was pretrained on 12 public datasets plus a proprietary ~235 h motor dataset
at 200 Hz, with 1 s patches (200 samples); four temporal convolution branches
share one 12-layer transformer and their tokens are concatenated.

Channel handling
~~~~~~~~~~~~~~~~

Channels are matched case-insensitively against the 104 electrodes of
``NEURORVQ_CHANNELS``, after ``channel_mapping``
(``channel_mappings/labram.json``) and falling back to the anode of bipolar
names; unmatched channels are dropped.

Notes
~~~~~

* The weights are released under CC BY-NC 4.0 (non-commercial use only).

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- fixed at build time; windows that are not a whole
  number of seconds are zero-padded to the next patch.
* **Memory** -- attention spans every (channel, patch) token, so memory grows
  with the square of ``n_channels * n_seconds``.
* **Shared anodes** -- when two bipolar channels share an anode (e.g. CHB-MIT
  ``FP1-F7`` and ``FP1-F3``), only the first is kept.

References
~~~~~~~~~~

.. [#Barmpas2025] Barmpas, Konstantinos, et al. "NeuroRVQ: Multi-Scale
   Biosignal Tokenization for Generative Foundation Models." (2025).
