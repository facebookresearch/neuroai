Emotion classification
======================

.. neuralbench-task:: eeg emotion

Description
~~~~~~~~~~~

Participants watched videos chosen to elicit specific emotions [#Chen2023]_. The task predicts the emotion the video was chosen to elicit.

Controls
~~~~~~~~

* Every participant watched the same videos. Prior work tests on new participants only [#Ye2024]_ [#Wang2025]_ [#Ding2025]_, so every test video is also a training video and models score by recognizing the video rather than the emotion [#Gerster2026]_.

References
~~~~~~~~~~

.. [#Chen2023] Chen, Jingjing, et al. "A large finer-grained affective computing EEG dataset." Scientific Data 10.1 (2023): 740.
.. [#Ye2024] Ye, Weishan, et al. "Semi-supervised dual-stream self-attentive adversarial graph contrastive learning for cross-subject eeg-based emotion recognition." IEEE Transactions on Affective Computing (2024).
.. [#Wang2025] Wang, Jiquan, et al. "Cbramod: A criss-cross brain foundation model for eeg decoding." arXiv preprint arXiv:2412.07236 (2024).
.. [#Ding2025] Ding, Yi, et al. "EmT: A novel transformer for generalized cross-subject EEG emotion recognition." IEEE Transactions on Neural Networks and Learning Systems (2025).
.. [#Gerster2026] Gerster, Moritz, et al. "Stimulus identity rather than emotion drives EEG classification on the FACED dataset." bioRxiv (2026). doi:10.64898/2026.06.12.731889.
