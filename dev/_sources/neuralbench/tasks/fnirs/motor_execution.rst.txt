Motor execution classification
==============================

.. neuralbench-task:: fnirs motor_execution

Description
~~~~~~~~~~~

The task classifies which hand moved in cued trials: finger tapping by participants with post-COVID-19 condition and controls [#MoralesCervantes2025]_. In Yucel2025Quantifying the label is the hand relative to the hemisphere recorded [#Yucel2025]_.

Controls
~~~~~~~~

* In Yucel2025Quantifying and half of MoralesCervantes2025Exploring, each run's order is the same for every participant, so the previous trial's class predicts the current one. Models score about as well on trials that repeat the class as on those that switch, so they do not ride the sequence.

Dataset notes
~~~~~~~~~~~~~

* MoralesCervantes2025Exploring: the test set has 8 participants; per-task scores at this size are noisy.
* MoralesCervantes2025Exploring: 4 cues come 3 to 8 s after the previous one, likely mistimed markers.
* Yucel2025Quantifying: the two devices record the same run, one hemisphere each under the same channel names, so every trial appears twice, labeled ``contralateral`` or ``ipsilateral`` to the recorded hemisphere.

References
~~~~~~~~~~

.. [#MoralesCervantes2025] Morales-Cervantes, Antony, et al. "Exploring New Horizons: fNIRS and Machine Learning in Understanding PostCOVID-19." Machine Learning and Knowledge Extraction 7.4 (2025): 129.
.. [#Yucel2025] Yücel, Meryem A., et al. "Quantifying the impact of hair and skin characteristics on fNIRS signal quality for enhanced inclusivity." Nature Human Behaviour (2025). https://doi.org/10.1038/s41562-025-02274-7
