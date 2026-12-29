Cognitive state classification
==============================

.. neuralbench-task:: fmri cognitive_state

Description
~~~~~~~~~~~

Adults of the Multi-Domain Task Battery performed 26 tasks in two task sets, in runs of 17 blocks of 5 s instructions and 30 s of task [#King2019]_. The task classifies which task a block belongs to.

Dataset notes
~~~~~~~~~~~~~

* HCP-YA's seven tasks (emotion, gambling, language, motor, relational, social, working memory; 23 block conditions) [#VanEssen2013]_ are the unvalidated task ``_cognitive_state_hcp``; the HCP-YA version is out of the scores: every participant's LR runs share one block schedule, so the BOLD before a block already predicts its label, and the task is saturated (see :doc:`index`).

References
~~~~~~~~~~

.. [#King2019] King, Maedbh, et al. "Functional boundaries in the human cerebellum revealed by a multi-domain task battery." Nature Neuroscience 22.8 (2019): 1371-1378.
.. [#VanEssen2013] Van Essen, David C, et al. "The WU-Minn human connectome project: an overview." NeuroImage 80 (2013): 62-79.
