Sleep arousal detection
=======================

.. neuralbench-task:: eeg sleep_arousal

Description
~~~~~~~~~~~

Based on the PhysioNet/Computing in Cardiology Challenge 2018 [#Ghassemi2018b]_, this
task benchmarks cortical-arousal detection from whole-night sleep EEG. Each segment
is labeled positive if it overlaps any scored ``SleepArousal`` event: respiratory
disturbances (apnea, hypopnea, Cheyne-Stokes breathing, hypoventilation, partial
obstruction) or non-respiratory arousals (RERA, spontaneous, PLM, bruxism, snore),
and negative otherwise.

This is intentionally a simpler framing than the original Challenge, which scored
per-sample, restricted positives to non-apnea arousals, and excluded wake and apnea
periods from scoring. We therefore do not expect scores to be directly comparable to
the Challenge leaderboard.

Dataset notes
~~~~~~~~~~~~~

* Most positive segments overlap respiratory events (apneas, hypopneas, RERAs),
  because the PC18 cohort is weighted toward sleep-disordered breathing.

References
~~~~~~~~~~

.. [#Ghassemi2018b] Ghassemi, Mohammad M., et al. "You Snooze, You Win: the Physionet/Computing in Cardiology Challenge 2018." 2018 Computing in Cardiology Conference (CinC). Vol. 45. IEEE, 2018.
