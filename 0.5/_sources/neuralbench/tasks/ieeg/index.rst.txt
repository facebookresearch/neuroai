iEEG tasks
==========

``neuralbench ieeg all`` runs the validated tasks below on their default dataset
(``NeuralBench-iEEG``). ``NeuralBench-iEEG-Extended``, every dataset of every
task, is described in the paper but not shipped in full; a task page lists the
extra datasets that ship, if any, and ``neuralbench ieeg extended`` runs them.

.. neuralbench-lite:: ieeg

.. toctree::
    :glob:
    :titlesonly:

    *

Tasks left out of the scores
----------------------------

These tasks and datasets are unvalidated (:ref:`validation`): across models, their
seed-averaged scores are not reliable enough to rank them (ICC(1,k) below 0.75, given
here). Their configs stay, for reproducibility; the dataset variants below are part of
NeuralBench-iEEG-Extended, which is not shipped.

* ``_feedback_valence``: 0.46 on a dataset not named here (review pending).
* ``_lrp``: -0.16 on ``Merrick2022Left``.
* ``_memory``: 0.41 on a dataset not named here (review pending).
* ``_mental_workload``: 0.74 on ``Moraresku2025Neural``.
* ``_p3``: 0.25 on a dataset not named here (review pending).
* ``_sex``: 0.58 on ``Duan2026OmniIeeg``.
* ``audiovisual_stimulus``: ``_Porte2026Supramodal`` (0.74), ``_Rockhill2024Investigating`` (0.66).
* ``cursor_position``: ``_Ottenhoff2025Decoding`` (0.41).
* ``image``: ``_Daume2024Control`` (0.42), ``_Kragel2021Rapid`` (0.09), ``_Liu2020Stable`` (0.50).
* ``motor_execution``: ``_Fischer2018Alternating`` (0.66), ``_Miller2019Library_finger_movement``
  (0.69), a dataset not named here (review pending) (0.67).
* ``n170``: ``_Fedele2021Dataset`` (0.16).
* ``phoneme``: ``_Mai2024Acoustic`` (0.16).
* ``produced_word``: ``_Verwoert2022Dataset`` (0.51), ``_Wang2026Sacm`` (0.73), ``_Zheng2024Duin`` (0.65).
* ``sentence``: ``_Berezutskaya2022Open`` (0.73).
* ``spikes``: ``_Boran2022Persistent`` (0.74), ``_Keles2024Multimodal`` (0.73), a dataset not named here (review pending) (0.69).
* ``syllable``: ``_Berezutskaya2022Open`` (0.38).
* ``word``: ``_Berezutskaya2022Open`` (0.57).

In development, unvalidated until every reference model has results on them:

* ``_cognitive_state`` and ``_recall_rate`` (RAM FR1): encoding vs. recall vs. arithmetic,
  and a session's recall rate.
