Motor execution classification
==============================

.. neuralbench-task:: eeg motor_execution

Description
~~~~~~~~~~~

Participants performed discrete reaching movements varying in direction, speed and distance [#Srisrisawang2024]_. The task predicts the combination executed.

Dataset notes
~~~~~~~~~~~~~

* ``_lin2025somatomotor`` (unvalidated) reproduces BrainOmni's SomatoMotor task [#Xiao2025]_ on the EEG of ds006035 [#Lin2025]_. Its windows mostly contain both the stimulus and the lift, and the shock leaves an electrical artifact. The benchmark's task on these recordings is :doc:`reaction_time`; the MEG counterpart is in :doc:`../meg/motor_execution`.

References
~~~~~~~~~~

.. [#Srisrisawang2024] Srisrisawang, Nitikorn, and Gernot R. Müller-Putz. "Simultaneous encoding of speed, distance, and direction in discrete reaching: an EEG study." Journal of Neural Engineering 21.6 (2024): 066042.
.. [#Xiao2025] Xiao, Qinfan, et al. "BrainOmni: A brain foundation model for unified EEG and MEG signals." NeurIPS (2025). https://arxiv.org/abs/2505.18185
.. [#Lin2025] Lin, Fa-Hsuan, et al. "somatomotor: multi-subject, multi-modal (sMRI+MEG+EEG) neuroimaging dataset for median nerve stimulation and motor responses." OpenNeuro (2025). https://doi.org/10.18112/openneuro.ds006035.v1.0.0
