Object position classification
==============================

.. neuralbench-task:: meg object_position

Description
~~~~~~~~~~~

Participants fixated while a small shape moved along a circular path before being occluded or disappearing [#Teichmann2022]_. The task predicts which of four positions around fixation the object started from, reflected in the retinotopic layout of early visual responses.

Controls
~~~~~~~~

* Start position is counterbalanced against shape, luminance and direction.
* Eye movements were tracked but are not in the deposit; following the object with the eyes would add a position-dependent ocular signal.

Dataset notes
~~~~~~~~~~~~~

* Which start-position code is which angle is not documented in the deposit.
* Onsets are the triggers; the photodiode lags them by about 36 ms.

References
~~~~~~~~~~

.. [#Teichmann2022] Teichmann, Lina, Denise Moerel, Anina N. Rich, and Chris I. Baker. "The nature of neural object representations during dynamic occlusion." Cortex 153 (2022): 66-86. https://doi.org/10.1016/j.cortex.2022.04.009
