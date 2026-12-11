LUNA
====

.. neuralbench-model:: luna

Description
~~~~~~~~~~~

LUNA compresses any number of channels into a fixed set of latent queries by
cross-attention, then runs a transformer over time [#Doner2025]_.  It was
pretrained by masked patch reconstruction on TUEG plus the Siena Scalp EEG
Database at 256 Hz.  Base, Large and Huge checkpoints exist.

Channel handling
~~~~~~~~~~~~~~~~

Topology-agnostic: every channel is kept and identified by its 3-D electrode
position (``channel_positions``), so no channel set or adapter is needed.

Notes
~~~~~

* The paper excludes TUAB, TUAR, TUSL and SEED-V from pretraining, but not
  TUEV.  The released preprocessing (``make_datasets/make_tueg_bipolar.py``)
  only drops the TUAB patients from TUEG, so the TUAR patients count as seen.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows are zero-padded to a multiple of the 40-sample
  patch, adding up to one patch of padding tokens.

References
~~~~~~~~~~

.. [#Doner2025] Döner, Berkay, et al. "LUNA: Efficient and Topology-Agnostic
   Foundation Model for EEG Signal Analysis." NeurIPS (2025).
