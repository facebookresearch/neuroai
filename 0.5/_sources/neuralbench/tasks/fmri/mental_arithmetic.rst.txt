Mental arithmetic classification
================================

.. neuralbench-task:: fmri mental_arithmetic

Description
~~~~~~~~~~~

Participants of the Individual Brain Charting project heard or read arithmetic statements (a fact or a principle) and answered true or false, between blank-screen rest periods (the MathLanguage task) [#Pinho2018]_. The task classifies whether a window follows an arithmetic statement or rest, as the EEG mental_arithmetic tasks.

Dataset notes
~~~~~~~~~~~~~

* HCP-YA's arithmetic vs story blocks (the language task) [#VanEssen2013]_ are the unvalidated task ``_mental_arithmetic_hcp``; the HCP-YA version is out of the scores: every participant's LR runs share one block schedule, so the BOLD before a block already predicts its label, and the task is saturated (see :doc:`index`).

References
~~~~~~~~~~

.. [#Pinho2018] Pinho, Ana Luísa, et al. "Individual Brain Charting, a high-resolution fMRI dataset for cognitive mapping." Scientific Data 5 (2018).
.. [#VanEssen2013] Van Essen, David C, et al. "The WU-Minn human connectome project: an overview." NeuroImage 80 (2013): 62-79.
