Stroke classification
=====================

.. neuralbench-task:: fnirs stroke_diagnosis

Description
~~~~~~~~~~~

Patients a few days after a first right-hemisphere stroke and healthy older adults felt 15 s vibrations of the triceps tendon, which induce an illusion of elbow movement, with and without sight of the vibrated arm; only the patients' left (paretic) arm was vibrated [#Leger2026]_. The task classifies whether a trial comes from a patient or a control. The authors report no significant activation in the patients [#Leger2026]_.

Controls
~~~~~~~~

* Acquisition could differ between groups. Raw intensity and scalp coupling do not, and acquisition features alone stay near chance at the participant level, well below the models.
* The windows just before each vibration classify as well as the vibration windows, so the difference is a trait of the patients' recordings (mostly smaller hemodynamic fluctuations) rather than a response to the stimulus; neither time in session nor motion explains it.

Dataset notes
~~~~~~~~~~~~~

* Leger2026Cortical: the test set has 11 participants (5 patients); per-task scores at this size are noisy.
* Leger2026Cortical: the patients ran the left-arm trials only, so their recordings are half as long as the controls'.
* Leger2026Cortical: the files store a flat 2-D probe layout, not scalp positions; the study places the channels at the coordinates the paper reports, the same for every participant.

References
~~~~~~~~~~

.. [#Leger2026] Léger, Brieuc, et al. "Cortical neuromodulation by vibration-induced illusion of movement is observed in older individuals, but not in individuals with acute stroke: a cross-sectional fNIRS study." Journal of NeuroEngineering and Rehabilitation 23 (2026): 254. https://doi.org/10.1186/s12984-026-02129-w
