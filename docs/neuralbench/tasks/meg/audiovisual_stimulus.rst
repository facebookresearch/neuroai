Audiovisual stimulus classification
===================================

.. neuralbench-task:: meg audiovisual_stimulus

Description
~~~~~~~~~~~

This task involves classifying audiovisual stimuli into four categories: left ear auditory stimulus, right ear auditory stimulus, left visual field stimulus, or right visual field stimulus. It is the MEG counterpart of :doc:`../eeg/audiovisual_stimulus` and an example of a low-data task.

Dataset notes
~~~~~~~~~~~~~

* ``Mne2013Sample`` [#MNESampleMeg]_ is a **single-subject** recording, so the split is at the trial level and the task doubles as the cheapest end-to-end check of the MEG pipeline.
* The four stimuli follow a near-fixed cycle (left ear, right visual field, right ear, left visual field; 93-96% of transitions) about 0.7 s apart, so each window also holds the next stimulus, and the one before predicts the label: from the second before the stimulus a linear model reaches 72% balanced accuracy on the test stretch.
* Deep models vary widely across seeds, as on the EEG task. The task keeps the benchmark's 3 seeds, so a model's rank on it is noisy by design: it reflects how well the model learns from 173 training trials.

References
~~~~~~~~~~

.. [#MNESampleMeg] A. Gramfort, M. Luessi, E. Larson, D. Engemann, D. Strohmeier, C. Brodbeck, L. Parkkonen, M. Hämäläinen. MNE software for processing MEG and EEG data. NeuroImage, 86, 446-460, 2014. https://mne.tools/stable/documentation/datasets.html#sample
