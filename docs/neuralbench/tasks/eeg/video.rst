Video decoding
==============

.. neuralbench-task:: eeg video

Description
~~~~~~~~~~~

The video decoding task involves decoding visual stimuli from EEG recordings. In this task, we use the EEG Moments Dataset [#Gifford2026Large]_, which contains 128-channel EEG recorded while 6 participants watched 1,102 3-s naturalistic videos, with their audio track, over 8 sessions each. The goal is to retrieve the presented video based on the EEG signals and a fixed pretrained video feature extractor.

Dataset notes
~~~~~~~~~~~~~

* The dataset has 1,000 training videos (6 repetitions each) and 102 test videos (24 repetitions each), all seen by every participant, so models see the test participants during training.
* The videos come from Moments in Time, through the BOLD Moments Dataset [#Lahner2024]_. Downloading them requires accepting its terms of use (see :ref:`manual-download-datasets`).
* Participant 3 made more eye movements than the others, which the authors attribute to eye-tracker calibration difficulties with glasses.

References
~~~~~~~~~~

.. [#Gifford2026Large] Gifford, Alessandro T., et al. "A large dataset of human EEG responses to short naturalistic videos for studying dynamic visual event processing." arXiv preprint arXiv:2608.28768 (2026).
.. [#Lahner2024] Lahner, Benjamin, et al. "Modeling short visual events through the BOLD moments video fMRI dataset and metadata." Nature Communications 15.1 (2024).
