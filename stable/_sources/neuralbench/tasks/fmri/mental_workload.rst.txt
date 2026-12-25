Mental workload classification
==============================

.. neuralbench-task:: fmri mental_workload

Description
~~~~~~~~~~~

Participants of the Individual Brain Charting project performed CamCAN's visual short-term memory capacity task: three dot arrays, of which 1, 2 or 3 move coherently, and the directions are held for 8 s [#Pinho2018]_. The task classifies the number of directions to remember.

Dataset notes
~~~~~~~~~~~~~

* HCP-YA's 0-back vs 2-back blocks (the working memory task) [#VanEssen2013]_ are the unvalidated task ``_mental_workload_hcp``; the HCP-YA version is out of the scores: every participant's LR runs share one block schedule, so the BOLD before a block already predicts its label, and the task is saturated (see :doc:`index`).

References
~~~~~~~~~~

.. [#Pinho2018] Pinho, Ana Luísa, et al. "Individual Brain Charting, a high-resolution fMRI dataset for cognitive mapping." Scientific Data 5 (2018).
.. [#VanEssen2013] Van Essen, David C, et al. "The WU-Minn human connectome project: an overview." NeuroImage 80 (2013): 62-79.
