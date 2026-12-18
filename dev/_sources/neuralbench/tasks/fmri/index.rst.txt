fMRI tasks
==========

``neuralbench fmri all`` runs the validated tasks below on their default dataset
(``NeuralBench-fMRI``). ``NeuralBench-fMRI-Extended``, every dataset of every
task, is described in the paper but not shipped in full; a task page lists the
extra datasets that ship, if any, and ``neuralbench fmri extended`` runs them.

.. neuralbench-lite:: fmri

.. toctree::
    :glob:
    :titlesonly:

    *

Participant tasks
-----------------

Diagnosis and phenotype tasks (``adhd_diagnosis``, ``asd_diagnosis``, ``dementia_diagnosis``, ``sex``, ``age_group``,
``fluid_reasoning``, ``crystallized_intelligence``, ``inhibitory_control``, ``neuroticism``, ``openness``)
are scored on one prediction per recording: the vote (classification) or the mean (regression) of its windows' predictions,
as the literature's whole-scan predictions. Their per-window metrics are kept.

Tasks left out of the scores
----------------------------

HCP-YA's block tasks are left out of the global score. Every participant's LR runs share one block schedule, so a window's
position in its run gives its label: the basic models score well above chance on windows that end when the block starts,
and a ridge on timing alone decodes the labels. ``_mental_arithmetic_hcp``, ``_motor_execution_hcp`` and
``_mental_workload_hcp`` are saturated too (most models at 95 % or more). Their configs stay, unvalidated, for
reproducibility:

* ``_cognitive_state_hcp``, ``_mental_arithmetic_hcp`` and ``_mental_workload_hcp``: the defaults of ``cognitive_state``,
  ``mental_arithmetic`` and ``mental_workload`` moved to MDTB and IBC, whose windows ending at the trigger score near
  chance.
* ``_motor_execution_hcp``: the default of ``motor_execution`` moved to a whole-body motor task, split by run
  halves.
* ``_feedback_valence``: the BOLD before a block predicts it as well as its own window does.
* ``_face_judgement`` and ``_color_perception`` (IBC): the runs present the trials in one and five orders,
  so a trial's time in its run gives its label (100 % and 75 % from timing alone); trained on the first half of
  each run and tested on the second, the models tie at 42-46 % on ``_face_judgement`` (chance 33.3) and keep at
  most 8 points over chance on ``_color_perception``.
* ``_mental_imagery`` (IBC): the runs present the trials in seven orders (68 % from timing alone, chance 50);
  trained on the first half of each run and tested on the second, most models are within 5 points of chance.
* ``_response_finger`` (UCLA CNP): which of the two right-hand buttons a press is made with, split by run halves
  (SCAP's runs share one trial order); every model is within 3 points of chance (50-51 % on the task-switching
  presses).
* ``_sleep_quality``: unvalidated (:ref:`validation`): ICC(1,k) 0.34 on ``VanEssen2012HumanRest``.
* ``_visual_category_within_subject`` (NSD): a secondary result, scored on one participant per fold (1, 2 and 5),
  left out of the global score as a secondary result; participant 7 is left out, its fMRIPrep BOLD being misaligned to
  its anatomy.
