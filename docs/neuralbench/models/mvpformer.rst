MVPFormer
=========

.. neuralbench-model:: mvpformer

Description
~~~~~~~~~~~

MVPFormer is a generative foundation model for iEEG built on multi-variate
parallel attention, which separates content, time and channel attention
[#Carzaniga2026]_.  It was pretrained by causal next-segment prediction on the
SWEC iEEG dataset at 512 Hz, on sequences of 100 segments of 2560 samples
(5 s).

Channel handling
~~~~~~~~~~~~~~~~

Channels are told apart by a pretrained embedding table of 128 rows, so no
channel adapter merges them: the model reads up to 128 channels, keeps the
first 128 of a wider batch, and masks zero-padded channels.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows shorter than one 2560-sample segment are
  padded.
* **More than 128 channels** -- only the first 128 are read.
* **Envelope signals** -- ``Bellier2023Music`` and the default dataset of
  ``ieeg/intonation`` store 100 Hz high-gamma envelopes rather than broadband voltage, so they hold
  nothing above 50 Hz, unlike the recordings MVPFormer was pretrained on.

References
~~~~~~~~~~

.. [#Carzaniga2026] Carzaniga, Francesco, et al. "A foundation model with
   multi-variate parallel attention to generate neuronal activity." ICLR
   (2026).
