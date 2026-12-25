BaRISTA
=======

.. neuralbench-model:: barista

Description
~~~~~~~~~~~

BaRISTA encodes intracranial EEG with a shared temporal CNN and joint
space-time attention; its spatial embeddings can use electrode coordinates,
atlas parcels or lobes [#Oganesian2025]_.  It was pretrained by masked latent
reconstruction on the sEEG of a dataset not named here (review pending), with 0.25 s patches (512
samples at 2048 Hz).

Channel handling
~~~~~~~~~~~~~~~~

The ``coords`` checkpoint embeds each contact by its coordinates, binned to a
1 mm grid, so any number of contacts runs and no channel adapter merges them
(a virtual channel has no coordinate).  The ``parcels`` and ``lobes``
checkpoints would need per-contact atlas indices, which NeuralBench does not
provide.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows must span at least one 0.25 s patch.
* **Re-reference** -- it was pretrained on Laplacian-referenced sEEG (each
  contact minus the mean of its two shaft neighbors); NeuralBench feeds the
  recordings as stored.
* **Coordinates** -- its coordinate tables index each pretraining subject's
  FreeSurfer voxel grid; NeuralBench bins MNI or ACPC positions instead, which
  sit about 4 cm from those rows, and contacts without a position all share
  one embedding.
* **Envelope signals** -- ``Bellier2023Music`` and the default dataset of
  ``ieeg/intonation`` store 100 Hz high-gamma envelopes rather than broadband voltage, so they hold
  nothing above 50 Hz, unlike the recordings BaRISTA was pretrained on.

References
~~~~~~~~~~

.. [#Oganesian2025] Oganesian, Lucine L., et al. "BaRISTA: Brain Scale
   Informed Spatiotemporal Representation of Human Intracranial Neural
   Activity." NeurIPS (2025).
