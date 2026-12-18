MEG tasks
=========

``neuralbench meg all`` runs the validated tasks below on their default dataset
(``NeuralBench-MEG``). ``NeuralBench-MEG-Extended``, every dataset of every
task, is described in the paper but not shipped in full; a task page lists the
extra datasets that ship, if any, and ``neuralbench meg extended`` runs them.

.. neuralbench-lite:: meg

.. toctree::
    :glob:
    :titlesonly:

    *

Tasks left out of the scores
----------------------------

These tasks and datasets are unvalidated (:ref:`validation`): across models, their
seed-averaged scores are not reliable enough to rank them (ICC(1,k) below 0.75, given
here). Their configs stay, for reproducibility.

* ``_asd_diagnosis``: 0.50 on ``Fadeev2024Attenuated``.

In development, unvalidated until every reference model has results on them:

* ``_cognitive_state`` (NIMH battery): which of six tasks a 10 s window comes from.
* ``_memory_load`` (NIMH Sternberg): 4 or 6 letters held in memory, with its fold
  ``_memory_load_swapped_halves``.
* ``age`` and ``sex``: ``_pooled``, their resting-state cohorts pooled (WAND and NIMH; MOUS, WAND
  and NIMH).
