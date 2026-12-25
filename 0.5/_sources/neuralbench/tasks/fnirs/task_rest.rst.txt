Task vs rest classification
===========================

.. neuralbench-task:: fnirs task_rest

Description
~~~~~~~~~~~

The task tells a task recording from a resting-state one. Participants of a 30-day yoga intervention and its control group watched affective pictures and rested with their eyes open [#Goodrick2026]_.

Controls
~~~~~~~~

Each class is its own recording, so anything else that differs between the two can carry the label.

* Goodrick2026Multimodal: the recordings differ in length, in their (undocumented) place in the visit and in the state of the cap. Mean / slope stays at chance; only some networks depart from it.

Dataset notes
~~~~~~~~~~~~~

* Goodrick2026Multimodal: the test set has 11 participants (32 recordings); per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Goodrick2026] Goodrick, Michelle, Daniel Eduardo Limón Cano, and Edgar Guevara. "Multimodal Dataset of a 30-Day Yoga Intervention: fNIRS, Biochemical, Postural, and Subjective Outcomes." Zenodo (2026). https://doi.org/10.5281/zenodo.20560768
