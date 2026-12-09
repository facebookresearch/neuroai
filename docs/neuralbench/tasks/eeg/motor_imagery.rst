Motor imagery classification
============================

.. neuralbench-task:: eeg motor_imagery

Description
~~~~~~~~~~~

Participants imagined left- or right-hand movements following the Graz protocol across several BCI sessions [#Dreyer2023]_. The task predicts which hand was imagined.

Dataset notes
~~~~~~~~~~~~~

* Dreyer2023 part C re-records participants of parts A and B under new IDs, so it is left out.
* The EEG/EMG Foundation Challenge 2026 Track 2 training release is `NEMAR nm000290, version 1.0.0 <https://doi.org/10.82901/nemar.nm000290>`__ (CC-BY-4.0). It is the default dataset of ``_motor_imagery_stream``, whose subject-disjoint split is not the official cross-session split or the sealed evaluation.

References
~~~~~~~~~~

.. [#Dreyer2023] Dreyer, Pauline, et al. "A large EEG database with users' profile information for motor imagery brain-computer interface research." Scientific Data 10.1 (2023): 580.
