Audiovisual stimulus classification
===================================

.. neuralbench-task:: fnirs audiovisual_stimulus

Description
~~~~~~~~~~~

Normal-hearing adults listened to auditory-only speech, watched visual-only (lip-read) speech, or saw a control condition, in blocks [#Shader2021]_. The task classifies the condition. Leave-one-participant-out on the same data, MtReNIRS reaches a macro-F1 of 0.473 [#Chae2026]_.

Controls
~~~~~~~~

* Each recording's block order is shuffled, but 74% of blocks follow one of a different condition. Most models score about as well on the 21 test blocks that repeat the condition as on those that switch, though one drops by about 0.1.

Dataset notes
~~~~~~~~~~~~~

* Shader2021Use: the test set has 2 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Shader2021] Shader, Maureen J., et al. "The use of broad vs restricted regions of interest in functional near-infrared spectroscopy for measuring cortical activation to auditory-only and visual-only speech." Hearing Research 406 (2021): 108256.
.. [#Chae2026] Chae, T., et al. "MtReNIRS: A Self-Supervised Foundation Model for Transferable Neurovascular Representations." arXiv:2610.36159 (2026).
