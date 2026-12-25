Movement classification
=======================

.. neuralbench-task:: fnirs movement

Description
~~~~~~~~~~~

Patients in rehabilitation after stroke squeezed with the intact or the paretic hand when a light flashed on that hand's side, and kept still when it flashed on the other side, over up to six sessions [#Medvedeva2026]_. The task classifies movement from no-movement trials. LDA reaches 62.4% balanced accuracy in GeoNIRS's benchmark on the same data [#GeoNIRS2026]_.

Controls
~~~~~~~~

* Every run follows one of four flash orders, and 82% of trials switch class. Models stay above chance on trials that repeat the class, so they do not only ride the order.
* Runs of both hands balance the flash side across the two classes, so the side of the visual cue alone does not give the class.

Dataset notes
~~~~~~~~~~~~~

* Medvedeva2026Multisession: the test set has 4 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Medvedeva2026] Medvedeva, Alexandra, et al. "Multisession fNIRS-EEG data of Post-Stroke Motor Recovery. Recordings During Intact and Paretic Hand Movements." Scientific Data 13 (2026): 448.
.. [#GeoNIRS2026] Li, Z., et al. "GeoNIRS: Geometry-Aware Pretraining for Heterogeneous fNIRS Representation Learning." arXiv:2610.17845 (2026).
