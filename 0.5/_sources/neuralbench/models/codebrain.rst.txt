CodeBrain
=========

.. neuralbench-model:: codebrain

Description
~~~~~~~~~~~

CodeBrain combines a multi-scale convolutional state-space model (SGConv)
with sliding-window attention over the patch tokens of a decoupled
time-frequency tokenizer [#Ma2026]_.  It was pretrained by vector-quantized
masked-token prediction on the TUH EEG Corpus (TUEG, ~9,200 h, without 30 s
segments exceeding 100 µV) at 200 Hz, with 1 s patches (200 samples) and 19
10-20 channels.

Channel handling
~~~~~~~~~~~~~~~~

Any number of channels is accepted as is: the backbone runs over the
flattened (channel, patch) tokens and its positional embedding is a
channel-agnostic depthwise convolution, so no channel set or adapter is
needed.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows must span at least one 1 s patch.

References
~~~~~~~~~~

.. [#Ma2026] Ma, Jingying, et al. "CodeBrain: Bridging Decoupled Tokenizer and
   Multi-Scale Architecture for EEG Foundation Model." ICLR (2026).
