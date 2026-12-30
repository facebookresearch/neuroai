Typing decoding
===============

.. neuralbench-task:: emg typing

Description
~~~~~~~~~~~

Participants touch-typed while wearing two 16-electrode surface EMG wristbands, and the task decodes the keystroke sequence with the CTC framework of [#Sivakumar2024]_.

Dataset notes
~~~~~~~~~~~~~

* The NEMAR download is ~239 GB; an existing BIDS copy can be symlinked into ``download/nm000104/``.
* The paper decodes whole sessions at test time; scoring fixed windows makes the character error rate slightly pessimistic.

References
~~~~~~~~~~

.. [#Sivakumar2024] Sivakumar, Viswanath, et al. "emg2qwerty: A large
   dataset with baselines for touch typing using surface electromyography."
   *Advances in Neural Information Processing Systems* 37 (2024): 91373--91389.
