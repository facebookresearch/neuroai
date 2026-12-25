Du-IN
=====

.. neuralbench-model:: duin

Description
~~~~~~~~~~~

Du-IN decodes speech from sEEG with region-level tokens: the few contacts
recorded in a language-related region are fused into a single token per
100 ms patch [#Zheng2024]_.  It was pretrained one subject at a time, as a
VQ-VAE followed by masked code prediction, on 4 s windows at 1 kHz of 12
subjects' sEEG; each released checkpoint fits its subject's 10 contacts.

Channel handling
~~~~~~~~~~~~~~~~

Du-IN's first layer mixes 10 contacts, so the iEEG channel adapter merges a
dataset's contacts into 10 virtual channels by position, instead of the
default 64.

Known limitations
~~~~~~~~~~~~~~~~~

* **Per-subject checkpoints** -- NeuralBench evaluates subject 001's encoder:
  the 12 were pretrained apart, so their weights do not merge into one.

References
~~~~~~~~~~

.. [#Zheng2024] Zheng, Hui, et al. "Du-IN: Discrete units-guided mask modeling
   for decoding speech from intracranial neural signals." NeurIPS (2024).
