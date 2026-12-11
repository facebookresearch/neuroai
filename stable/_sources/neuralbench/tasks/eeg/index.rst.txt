EEG tasks
=========

``neuralbench eeg all`` runs the validated tasks below on their default dataset
(``NeuralBench-EEG``); each task page lists its other datasets
(``NeuralBench-EEG-Extended``: ``neuralbench eeg extended``).

.. neuralbench-lite:: eeg

.. toctree::
    :glob:
    :titlesonly:

    *

Tasks left out of the scores
----------------------------

These tasks and datasets are unvalidated (:ref:`validation`): across models, their
seed-averaged scores are not reliable enough to rank them (ICC(1,k) below 0.75, given
here), or their test split is too small to score them. Their configs stay, for
reproducibility.

* ``_parkinsons_diagnosis``: 0.71 on ``Singh2021Timing``.
* ``_schizophrenia_diagnosis`` (``Albrecht2019Increased``): ICC(1,k) 0.80, but its test split holds 16
  participants (6 controls): one participant moves the balanced accuracy by 8 points, and another split
  of the participants moves a model's score by 11 points (SD).
* ``motor_imagery``: ``_liu2024imagery`` (0.31), ``_shin2017a`` (0.71).
* ``reaction_time``: ``_lin2025somatomotor`` (0.72).

These are unvalidated for a reason their config gives: a confound that predicts the
label without the brain response, or labels that do not carry over to new participants.

* ``_depression_diagnosis``: no public dataset tried is both free of a group confound and
  large enough.
* ``cvep``: ``_thielen2015``.
* ``mental_workload``: ``_hinss2021``, ``_jao2023``.
* ``motor_execution``: ``_lin2025somatomotor``.
* ``motor_imagery``: ``_cho2017``, ``_lee2019mi``, ``_schalk2004bci2000``.

``_motor_imagery_stream`` and ``_sleep_onset_stream`` score their test recordings as
streams, as the EEG/EMG Foundation Challenge 2026 does (:doc:`/neuralbench/challenges`).
