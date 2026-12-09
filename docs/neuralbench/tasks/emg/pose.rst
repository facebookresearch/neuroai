Hand pose decoding
==================

.. neuralbench-task:: emg pose

Description
~~~~~~~~~~~

Participants wore a 16-channel surface EMG wristband while their hand was tracked, and the task regresses the 20 joint angles of the UmeTrack hand skeleton [#Salter2024]_. On its held-out user and stage set, the paper's ``vemg2pose`` regression scores 15.8 degrees; ``test/mae`` is in radians. Only the paper's regression setting is implemented, not its tracking setting.

Dataset notes
~~~~~~~~~~~~~

* The paper averages within each user; ``test/mae_subject_mean`` follows it, while ``test/mae`` pools frames.
* emg2pose (CC-BY-NC-SA-4.0) and the UmeTrack hand model (CC-BY-NC-4.0) are non-commercial.

References
~~~~~~~~~~

.. [#Salter2024] Salter, Sasha, et al. "emg2pose: A large and diverse benchmark
   for surface electromyographic hand pose estimation." *Advances in Neural
   Information Processing Systems* 37 (2024).  arXiv:2412.02725.
