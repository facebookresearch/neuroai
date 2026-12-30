Jung-MAE
========

.. neuralbench-model:: jung_mae

Description
~~~~~~~~~~~

Jung-MAE is a masked autoencoder over 2 s patches of each HbO/HbR channel pair
[#Jung2025]_, in the implementation and training of the GeoNIRS authors, who
use it as a baseline [#Li2026]_.  NeuralBench runs braindecode's ``JungMAE``
with their released ``jung_mae.pt``; the decoder never runs on the features.

Channel handling
~~~~~~~~~~~~~~~~

HbO and HbR are paired by channel name; each pair is encoded on its own, and the
encoder's tokens do not tell which pair they come from.  The authors' head
flattens the tokens, so each pair has its own weights; NeuralBench's attentive
probe pools them, so each token carries a fixed sinusoidal code of its pair's
index.  The channel positions, when the dataset has them, only mark the channels
a recording lacks: their pairs are left out, with zero tokens, as braindecode's
``ch_mask`` does.  The model returns one token per pair and patch.

Notes
~~~~~

* Code and checkpoint: braindecode's ``JungMAE`` is adapted from the GeoNIRS
  repository at commit ``81f8995`` (``model/jung_inspired_mae.py``, no license
  file). Its ``jung_mae.pt`` is loaded from braindecode's copy on the Hugging Face
  Hub (``braindecode/jungmae-pretrained``, at a pinned revision).

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows must be a multiple of the 2 s patch.

References
~~~~~~~~~~

.. [#Jung2025] Jung, E., Lee, H., and An, J. "fNIRS Foundation Model for
   Few-Shot Based fNIRS Classification." 13th International Conference on
   Brain-Computer Interface (BCI), 2025. doi:10.1109/BCI65088.2025.10931275.
.. [#Li2026] Li, Z., Zhu, S., Zhang, Z., Li, H., Wang, S., and Liu, Q.
   "GeoNIRS: Geometry-Aware Pretraining for Heterogeneous fNIRS Representation
   Learning." arXiv:2610.17845 (2026).
