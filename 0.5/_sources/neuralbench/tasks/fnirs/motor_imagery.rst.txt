Motor imagery classification
============================

.. neuralbench-task:: fnirs motor_imagery

Description
~~~~~~~~~~~

Healthy participants imagined extending the left or right wrist in five closed-loop brain-computer interface sessions over three days, and the task classifies which hand [#Mokienko2026]_. The feedback was functional electrical stimulation of the cued wrist while the online classifier recognized the imagery, so most imagery periods also hold stimulation-evoked wrist extension. The authors' within-session fNIRS-only classifier reaches a median recall of about 0.55 [#Mokienko2026]_.

Controls
~~~~~~~~

* The cue order repeats across sessions and participants (16 sequences over 69 recordings); the split keeps every test trial position out of training; otherwise a classifier reading position alone would reach 0.55 to 0.67.
* 59% of trials switch hand. Models score about as well on trials that repeat the hand, while the 10 s before each cue decode only through the previous trial and fail on repeats.
* Each session's first block runs without stimulation. A classifier fit on the other blocks still decodes these trials above chance, so the stimulation does not carry the whole signal, though it may add to it.

Dataset notes
~~~~~~~~~~~~~

* Mokienko2026Eeg: the test set has 345 trials (5 per recording, from all 16 participants); per-task scores at this size are noisy.
* Mokienko2026Eeg: the release stores a flat 2-D probe layout, not scalp positions; the study places it on the head at the sites the paper reports, the same for every participant.

References
~~~~~~~~~~

.. [#Mokienko2026] Mokienko, Olesya, et al. "EEG vs. Hybrid EEG–fNIRS BCI for FES Control in Healthy Subjects: A Blind Randomized Study and an Open Dataset." Sensors 26.17 (2026): 5617.
