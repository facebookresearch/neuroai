Word generation classification
==============================

.. neuralbench-task:: fnirs word_generation

Description
~~~~~~~~~~~

Participants generated words beginning with a cued letter, or fixated a cross [#Shin2018]_, and the task classifies which. LDA reaches 59.6% in BenchNIRS's benchmark on the same data [#Benerradi2023]_.

Controls
~~~~~~~~

* The order is shuffled, but 62% of trials switch condition. Models score lower on trials that repeat the condition (about 0.1) but well above chance.

Dataset notes
~~~~~~~~~~~~~

* Shin2018SimultaneousFnirs: the test set has 6 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Shin2018] Shin, Jaeyoung, et al. "Simultaneous acquisition of EEG and NIRS during cognitive tasks for an open access dataset." Scientific Data 5 (2018): 180003.
.. [#Benerradi2023] Benerradi, Johann, et al. "Benchmarking framework for machine learning classification from fNIRS data." Frontiers in Neuroergonomics 4 (2023): 994969.
