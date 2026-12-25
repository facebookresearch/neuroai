Audiovisual stimulus classification
===================================

.. neuralbench-task:: eeg audiovisual_stimulus

Description
~~~~~~~~~~~

This task involves classifying audiovisual stimuli from EEG recordings into four categories: left ear auditory stimulus, right ear auditory stimulus, left visual field stimulus, or right visual field stimulus. The task uses the MNE-Python sample dataset [#MNESample]_, which is a small, publicly available dataset designed for testing and demonstration purposes. We use it here as an example of a low-data-regime task: it holds a single participant and is intended primarily for sanity-checking and integration testing.

Controls
~~~~~~~~

* The four stimuli follow a near-fixed cycle (left ear, right visual field, right ear, left visual field; 93-96% of transitions), so the next stimulus, which each window also holds, predicts the label.

References
~~~~~~~~~~

.. [#MNESample] A. Gramfort, M. Luessi, E. Larson, D. Engemann, D. Strohmeier, C. Brodbeck, L. Parkkonen, M. Hämäläinen. MNE software for processing MEG and EEG data. NeuroImage, 86, 446-460, 2014. https://mne.tools/stable/documentation/datasets.html#sample
