fNIRS tasks
===========

``neuralbench fnirs all`` runs the validated tasks below on their default dataset
(``NeuralBench-fNIRS``). ``NeuralBench-fNIRS-Extended``, every dataset of every
task, is described in the paper but not shipped in full; a task page lists the
extra datasets that ship, if any, and ``neuralbench fnirs extended`` runs them.

.. neuralbench-lite:: fnirs

.. toctree::
    :glob:
    :titlesonly:

    *

Tasks left out of the scores
----------------------------

These tasks are unvalidated (:ref:`validation`): ``neuralbench fnirs all`` skips them,
and each config gives the reason. Their configs stay, for reproducibility.

* ``_asd_diagnosis`` (``Nm000783``): autism vs typical development in toddlers and preschoolers.
* ``_category_learning`` (a dataset not named here): rule-based vs information-integration category learning.
* ``_long_covid_diagnosis`` (``MoralesCervantes2025Exploring``): post-COVID-19 condition vs controls.
* ``_metaphor`` (a dataset not named here): metaphorical vs literal sentences.
* ``_pain_intensity`` (``Ds005777``): electrical stimulation rated 7 vs 3 on a 10-point pain scale.
* ``_symmetry`` (``Nm000690``): symmetrical vs asymmetrical displays in spatial working memory.
* ``_video_clip`` (``Nm000887``): which of three cartoon clips is on screen.

In development, unvalidated until every reference model has results on them:

* ``_sex`` (``Moffat2026Longitudinal``): participant sex.
