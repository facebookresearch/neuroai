Mental arithmetic classification
================================

.. neuralbench-task:: fnirs mental_arithmetic

Description
~~~~~~~~~~~

Participants performed serial subtraction (a three-digit number minus a one-digit number, repeatedly) or rested in cued periods [#Shin2017]_. The task classifies which. LDA reaches 59.1% in BenchNIRS's benchmark on the same data [#Benerradi2023]_.

Controls
~~~~~~~~

* Shin2017OpenFnirs: the order is shuffled, but 76% of trials switch condition. Most models score nearly as well on trials that repeat the condition (one drops by about 0.15), so they do not ride the order.

Dataset notes
~~~~~~~~~~~~~

* Shin2017OpenFnirs: the test set has 6 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Shin2017] Shin, Jaeyoung, et al. "Open access dataset for EEG+NIRS single-trial classification." IEEE Transactions on Neural Systems and Rehabilitation Engineering 25.10 (2017): 1735-1745.
.. [#Benerradi2023] Benerradi, Johann, et al. "Benchmarking framework for machine learning classification from fNIRS data." Frontiers in Neuroergonomics 4 (2023): 994969.
