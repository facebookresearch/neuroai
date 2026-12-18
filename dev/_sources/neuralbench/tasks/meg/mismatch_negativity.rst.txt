Mismatch negativity (MMN) classification
=========================================

.. neuralbench-task:: meg mismatch_negativity

Description
~~~~~~~~~~~

Participants listened to 16-tone sequences of two sounds, in which a deviant swaps one tone for the other at a position the learned sequence predicts. The task predicts whether a tone was standard or deviant. It is the MEG counterpart of :doc:`../eeg/mismatch_negativity`.

Controls
~~~~~~~~

* Deviants are compared to standards at the same sequence and positions, with pitch mapping reversed across runs, so neither position, sequence nor pitch separates the classes.
* A WAND oddball variant [#Naatanen2004]_ [#McNabb2025]_ was dropped because it barely separated models; :doc:`acoustic_change` uses those recordings.

References
~~~~~~~~~~

.. [#Naatanen2004] Näätänen, Risto, Petri Pakarinen, Teemu Rinne, and Rika Takegata. "The mismatch negativity (MMN): towards the optimal paradigm." Clinical Neurophysiology 115.1 (2004): 140-144. https://doi.org/10.1016/j.clinph.2003.04.001
.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
