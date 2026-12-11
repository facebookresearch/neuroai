EEGPT
=====

.. neuralbench-model:: eegpt

Description
~~~~~~~~~~~

EEGPT is a patch-based transformer pretrained with masked reconstruction and
spatio-temporal representation alignment on five datasets (PhysioNet MI, HGD,
TSU, SEED, M3CV) at 256 Hz [#Wang2024]_.  It uses non-overlapping 250 ms
patches (64 samples), and each patch is summarized by 4 tokens.

Channel handling
~~~~~~~~~~~~~~~~

A learned 1x1 ``Conv1d`` channel adapter (``max_norm=1``, as in the paper)
projects the dataset channels to 19 10-20 channels (``EEGPT_19_CHANNELS``),
and ``NtEegpt`` selects the pretrained channel embeddings of those 19 among
the checkpoint's 62.

Known limitations
~~~~~~~~~~~~~~~~~

* **Average reference** -- the reference code re-references all pretraining
  data to the common average; NeuralBench does not (the channel adapter can
  partly absorb it).
* **Fixed target channels** -- NeuralBench always projects to 19 channels,
  where the paper uses task-specific subsets (e.g. 7 motor-strip channels for
  BCIC-2B).
* **Window length** -- windows must span at least one 64-sample patch;
  trailing samples are zero-padded to a whole patch.
* **Patch order** -- the encoder has no temporal position and the mean and
  attentive probes pool its tokens, so EEGPT is scored as an unordered set of
  250 ms patches (the paper's head keeps them in time order); timing tasks
  are the most exposed.

References
~~~~~~~~~~

.. [#Wang2024] Wang, Guangyu, et al. "EEGPT: Pretrained Transformer for
   Universal and Reliable Representation of EEG Signals." NeurIPS (2024).
