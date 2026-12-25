Acoustic change classification
==============================

.. neuralbench-task:: meg acoustic_change

Description
~~~~~~~~~~~

Participants heard WAND's Optimum-1 sequence [#McNabb2025]_ [#Naatanen2004]_, in which deviant tones differ from the standard in frequency, duration, intensity, location or a gap. The task predicts which feature changed, testing whether the mismatch response is feature-specific. Where :doc:`mismatch_negativity` asks whether a change occurred, this asks what changed.

Controls
~~~~~~~~

* Location deviants are monaural, so lateralization of the auditory response alone separates them; inspect the score per class.

Dataset notes
~~~~~~~~~~~~~

* A window never contains another deviant.
* The config folds eight deviant markers into five features; the eight markers could also be classified separately.

References
~~~~~~~~~~

.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
.. [#Naatanen2004] Näätänen, Risto, Petri Pakarinen, Teemu Rinne, and Rika Takegata. "The mismatch negativity (MMN): towards the optimal paradigm." Clinical Neurophysiology 115.1 (2004): 140-144. https://doi.org/10.1016/j.clinph.2003.04.001
