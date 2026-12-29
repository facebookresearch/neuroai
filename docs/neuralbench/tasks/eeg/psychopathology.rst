Psychopathology prediction
==========================

.. neuralbench-task:: eeg psychopathology

Description
~~~~~~~~~~~

This task corresponds to Challenge 2 ("Externalizing Factor Prediction / Subject-Invariant Representation") of the `EEG Challenge 2025 <https://eeg2025.github.io/>`__ [#Aristimunha2025]_.
The goal is to predict the externalizing psychopathology factor, a continuous score derived from the Child Behavior Checklist (CBCL). This probes whether models can learn generalizable neural representations that transfer across subjects while recovering clinically relevant variability.

The official challenge metric is the normalized root-mean-squared error (RMSE divided by the standard deviation of the ground-truth externalizing scores), logged as ``normalized_rmse`` alongside the other regression metrics.

References
~~~~~~~~~~

.. [#Aristimunha2025] Aristimunha, Bruno, et al. "EEG Foundation Challenge: From Cross-Task to Cross-Subject EEG Decoding." arXiv preprint arXiv:2506.19141 (2025).
