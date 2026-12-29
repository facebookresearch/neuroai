Age regression
==============

.. neuralbench-task:: meg age

Description
~~~~~~~~~~~

The task predicts a participant's age from MEG [#Engemann2022]_. It is the MEG counterpart of :doc:`../eeg/age`.

Controls
~~~~~~~~

* Unlike sex, age is not readable from head size and position in the helmet: a regression on them reaches r = 0.2 at most, far below the models.

Dataset notes
~~~~~~~~~~~~~

* WAND [#McNabb2025]_ is a healthy cohort with a median age of 26, so models are fit mostly to the third decade of life and there is no clinical contrast for a brain-age gap.

The following additional dataset, unvalidated (:ref:`validation`), can also be used with this task:

* ``_pooled``: WAND and the NIMH healthy research volunteers' resting state [#Nugent2022]_ (CTF-275).

References
~~~~~~~~~~

.. [#Engemann2022] Engemann, Denis A., et al. "A reusable benchmark of brain-age prediction from M/EEG resting-state signals." Neuroimage 262 (2022): 119521. https://doi.org/10.1016/j.neuroimage.2022.119521
.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
.. [#Nugent2022] Nugent, Allison C., et al. "The NIMH intramural healthy volunteer dataset: A comprehensive MEG, MRI, and behavioral resource." Scientific Data 9.1 (2022): 518. https://doi.org/10.1038/s41597-022-01623-9
