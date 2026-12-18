MEG-XL
======

.. neuralbench-model:: megxl megxl_v2

Description
~~~~~~~~~~~

MEG-XL is a 20M-parameter MEG foundation model pretrained by masked token
prediction on 150 s contexts of sensor-space MEG at 50 Hz
[#Jayalath2026]_.  Each channel is tokenized by a frozen BioCodec encoder into
residual vector-quantized codes (one token per 0.24 s); code embeddings plus
Fourier embeddings of each sensor's position and direction, and a
magnetometer/gradiometer embedding, feed a criss-cross transformer alternating
attention over channels and over time.  It accepts any number of channels from
any MEG system.  The paper checkpoint (``-m megxl``) was pretrained on Cam-CAN,
SMN4Lang and the listening subjects of MOUS (~300 h, over 800 subjects); the
v2 checkpoint (``-m megxl_v2``) adds OMEGA and THINGS-MEG and was trained about
3x longer.

Channel handling
~~~~~~~~~~~~~~~~

``NtMegXl`` runs braindecode's :class:`~braindecode.models.MEGXL` on each
sample's own sensors: it reads :class:`~neuralset.extractors.MegChannelPositions`
(device-frame position, direction, coil class) as its ``channel_positions``,
centered and scaled per sample, and masks channels without a position out of
the channel attention.  As in pretraining, a coil is a magnetometer when its
FIFF name has ``MAG`` (``coil_class_source: coil_type``): MEGIN, 4D Magnes
(HCP) and OPM magnetometers get the magnetometer embedding, also without
planar gradiometers around; CTF and KIT axial gradiometers, which MNE types as
``"mag"``, get the gradiometer one.  The model returns per-channel token
features, which NeuralBench pools.

Notes
~~~~~

* The checkpoints are MIT-licensed and ungated.  ``braindecode/megxl-pretrained``
  holds the v2 checkpoint only: the paper's ``meg-xl-med.ckpt`` is converted from
  ``pnpl/MEG-XL`` on loading, with braindecode's key mapping.
* The frozen BioCodec tokenizer picks its codes by an argmax, so it runs in
  IEEE fp32 (no autocast, no TF32) whatever the trainer's precision.
* Gwilliams (MEG-MASC) and a dataset not named here (review pending) were used for the pretraining validation
  loss only.  THINGS-MEG sessions 1-11 of every subject are in the v2
  pretraining data (session 12 was validation).

Known limitations
~~~~~~~~~~~~~~~~~

* **Short contexts** -- NeuralBench windows are much shorter than the 150 s
  pretraining contexts; rotary time embeddings make any length valid, but the
  long-context gains reported in the paper are not exercised.

References
~~~~~~~~~~

.. [#Jayalath2026] Jayalath, Dulhan, and Oiwi Parker Jones. "MEG-XL:
   Data-Efficient Brain-to-Text via Long-Context Pre-Training." ICML (2026).
