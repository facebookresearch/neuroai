Depression diagnosis classification
===================================

.. neuralbench-task:: meg depression_diagnosis

Description
~~~~~~~~~~~

Adults with major depressive disorder or no Axis I disorder performed a probabilistic selection task with win / loss feedback [#Pirrung2025]_. The task predicts the diagnosis from windows tiling the run; the deposit has no resting state.

Controls
~~~~~~~~

* Group is confounded with acquisition period (the period alone predicts diagnosis at 63% balanced accuracy). The test set is balanced across periods, so the confound can mislead training but not inflate the score.
* Sex ratio also differs between groups.
* Feedback-locked windows, and the resting state of an adolescent dataset [#Liuzzi2021]_, did not score better.

Dataset notes
~~~~~~~~~~~~~

* The test set is 17 participants: one misclassified participant moves balanced accuracy by about 6 points. The released foundation model was pretrained without them.
* No public EEG dataset tried was both free of a group confound and large enough, so the EEG counterpart is unvalidated.

References
~~~~~~~~~~

.. [#Pirrung2025] Pirrung, Christopher J. H., et al. "Hypoactivation of the Ventromedial Frontal Cortex in Major Depressive Disorder: A Magnetoencephalography Study of the Reward Positivity." Biological Psychiatry: Cognitive Neuroscience and Neuroimaging 10.7 (2025): 750-758. https://doi.org/10.1016/j.bpsc.2024.11.002
.. [#Liuzzi2021] Liuzzi, Lucrezia, et al. "Magnetoencephalographic Correlates of Mood and Reward Dynamics in Human Adolescents." Cerebral Cortex (2021). https://doi.org/10.1093/cercor/bhab417
