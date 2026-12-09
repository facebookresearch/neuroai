Video retrieval
===============

.. neuralbench-task:: meg video

Description
~~~~~~~~~~~

Participants watched two-second video clips of actions. The task retrieves the clip watched; test clips depict actions never seen in training. It is the MEG counterpart of :doc:`../eeg/video`.

Controls
~~~~~~~~

* Given the MEG before video onset, a model retrieves at chance, so the score does not come from leakage across the split.
* Three clips are the same segment under two related classes, so their footage may also be in training; they are kept (3 of about 4,100 test clips).

Dataset notes
~~~~~~~~~~~~~

* Nearly every clip is shown once, to one participant, so there are no repetitions to average.
* 707 trials whose clip cannot be matched to a file are dropped.
* ``Video`` events need the study's ``prepare_clips()`` to have been run once; without it the task has no targets.
* The same recordings back the unvalidated ``_action_recognition`` task.

