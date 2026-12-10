Sleep onset prediction
======================

.. neuralbench-task:: eeg sleep_onset

Description
~~~~~~~~~~~

Participants' EEG was recorded as they fell asleep. The task predicts, at every point in time, how many seconds remain before sleep onset, defined as the first scored N2 epoch: the most reliably scored stage and the consolidated transition into sleep [#Rechtschaffen1968]_.

Dataset notes
~~~~~~~~~~~~~

* The headline bMAE averages the error within time-to-onset bins with equal weight, because the bins are distinct physiological regimes; plain MAE would favor the most populated one.
* The competition requires causal inference; this local proxy does not enforce causality in preprocessing.
* Muse wearable EEG is `NEMAR nm000287, version 1.0.0 <https://doi.org/10.82901/nemar.nm000287>`__. Credit Muse Team; the license is CC-BY-NC-SA-4.0.
* This is not the sealed Muse evaluation; ``_sleep_onset_stream`` keeps the supplied session split.
* On the PSG datasets, the N2-onset target is derived from the sleep stages as on Sleep-EDF [#Kemp2000]_ [#Alvarez2022]_ [#Ghassemi2018]_.

References
~~~~~~~~~~

.. [#Rechtschaffen1968] A Rechtschaffen, AE Kales. A manual of standardized terminology, techniques and scoring systems for sleep stages of human subjects. Los Angeles, CA: UCLA Brain Information Service. Brain Research Institute 10 (1968).
.. [#Kemp2000] B Kemp, AH Zwinderman, B Tuk, HAC Kamphuisen, JJL Oberyé. Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. IEEE-BME 47(9):1185-1194 (2000).
.. [#Alvarez2022] D Alvarez-Estevez, R Rijsman. Haaglanden Medisch Centrum Sleep Staging Database (version 1.1). PhysioNet (2022). doi:10.13026/T79Q-FR32.
.. [#Ghassemi2018] MM Ghassemi, BE Moody, L-w H Lehman, C Song, Q Li, H Sun, RG Mark, MB Westover, GD Clifford. You Snooze, You Win: The PhysioNet/Computing in Cardiology Challenge 2018. Computing in Cardiology 45 (2018).
