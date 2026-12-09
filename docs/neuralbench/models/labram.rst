LaBraM
======

.. neuralbench-model:: labram

Description
~~~~~~~~~~~

LaBraM is a patch-based transformer with learned spatial and temporal
embeddings, pretrained by predicting the codes of a neural tokenizer for
masked patches [#Jiang2024]_.  It was pretrained on 16 public datasets
(~2,500 h; TUAB and TUEV excluded) at 200 Hz, with 1 s patches (200 samples)
and up to 128 10-20/10-10 channels.

Channel handling
~~~~~~~~~~~~~~~~

Channels are matched case-insensitively against the 128 names of
``LABRAM_CHANNEL_ORDER``, after ``channel_mapping``
(``channel_mappings/labram.json``) and falling back to the anode of bipolar
names; unmatched channels are dropped.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows are truncated to a whole number of 1 s
  patches; windows shorter than one patch are zero-padded to 200 samples.

References
~~~~~~~~~~

.. [#Jiang2024] Jiang, Wei-Bang, et al. "Large Brain Model for Learning
   Generic Representations with Tremendous EEG Data in BCI." ICLR (2024).
