GeoNIRS
=======

.. neuralbench-model:: geonirs

Description
~~~~~~~~~~~

GeoNIRS is a geometry-aware fNIRS foundation model [#GeoNIRS]_: a transformer
encoder over 2 s patches of HbO and HbR that conditions each channel on the
3D positions of its source and detector, pretrained by masked reconstruction
with cross-chromophore (HbO to HbR and back) decoders.  NeuralBench runs
braindecode's ``GeoNIRS`` with the released checkpoints and probes the
encoder's features; the pretraining decoders never run.

Channel handling
~~~~~~~~~~~~~~~~

Each channel enters with its source and detector positions in meters, and a
BrainOmni-style compressor maps the channels onto a fixed set of latent
sources, so the encoder takes any montage without a channel map; HbO and HbR
are paired by channel name.  The positions are centered on the recording's
whole montage, also the channels a task leaves out, as GeoNIRS was pretrained.

Notes
~~~~~

* Code and checkpoints: braindecode's ``GeoNIRS`` is adapted from
  `GeoNIRS/GeoNIRS <https://github.com/GeoNIRS/GeoNIRS>`__ at commit ``81f8995``
  (no license file). Its ``geonirs_base.pt`` and ``geonirs_large.pt`` are loaded
  from braindecode's copies on the Hugging Face Hub (``braindecode/geonirs-base-pretrained``
  and ``braindecode/geonirs-large-pretrained``, at pinned revisions).
* GeoNIRS-Large (``variant: large``) adds 14 pretraining datasets, among them
  Ajra2026Multimodal, Goodrick2026Multimodal, Shin2017OpenFnirs and the
  default dataset of ``fnirs/attention_direction``.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows must be a multiple of the 2 s patch and at most
  the 30 s of pretraining, at the 5 Hz pretraining rate.

References
~~~~~~~~~~

.. [#GeoNIRS] Li, Z., Zhu, S., Zhang, Z., Li, H., Wang, S., and Liu, Q.
   "GeoNIRS: Geometry-Aware Pretraining for Heterogeneous fNIRS Representation
   Learning." arXiv:2610.17845 (2026).
