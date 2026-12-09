Execution vs observation classification
=======================================

.. neuralbench-task:: fnirs action_observation

Description
~~~~~~~~~~~

Participants executed actions and watched them being executed, each at two levels of difficulty, in short blocks interleaved with control blocks [#Li2020]_. The task classifies execution from observation blocks. LDA reaches 65.9% balanced accuracy in GeoNIRS's benchmark on the same data [#GeoNIRS2026]_.

Controls
~~~~~~~~

* Each run's block order is the same for every participant, so a block's condition follows from its position and from the previous block (54% of blocks switch condition). Models score about 0.1 lower on blocks that repeat the condition but stay well above chance, so they do not only ride the order.
* Execution involves movement, which can also shift optode coupling.

Dataset notes
~~~~~~~~~~~~~

* Li2020Brain: the test set has 5 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Li2020] Li, Xinge, et al. "Brain correlates of motor complexity during observed and executed actions." Scientific Reports 10 (2020): 10965. https://doi.org/10.1038/s41598-020-67327-5
.. [#GeoNIRS2026] Li, Z., et al. "GeoNIRS: Geometry-Aware Pretraining for Heterogeneous fNIRS Representation Learning." arXiv:2610.17845 (2026).
