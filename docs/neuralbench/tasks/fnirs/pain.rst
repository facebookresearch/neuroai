Pain classification
===================

.. neuralbench-task:: fnirs pain

Description
~~~~~~~~~~~

Athletes and non-athletes received painful pressure stimulation in 20 s blocks alternating with 20 s of rest, before and after a bout of high-intensity interval training [#Geisler2026]_. The task classifies pain blocks from rest blocks.

Controls
~~~~~~~~

* Pain and rest blocks strictly alternate, so the first seconds of every block hold the response to the previous block's offset. The task reads the second half of each block; over the whole block, models score a few points higher.
* A channel average (one HbO and one HbR trace) separates pain from rest nearly as well as every channel: much of the contrast is global, as systemic responses to pain are.

Dataset notes
~~~~~~~~~~~~~

* Geisler2026Profound: the test set has 9 participants; per-task scores at this size are noisy.
* Geisler2026Profound: participants rate each stimulus (0-100) during the rest block that follows it [#Geisler2026b]_.

References
~~~~~~~~~~

.. [#Geisler2026] Geisler, Maria, et al. "Profound neuronal differences during exercise-induced hypoalgesia between athletes and non-athletes revealed by functional near-infrared spectroscopy." The Journal of Physiology (2026). https://doi.org/10.1113/JP289766
.. [#Geisler2026b] Geisler, Maria, et al. "Exercise-induced hypoalgesia following HIIT: associations with cardiac interoceptive accuracy and the moderation by physical fitness." Frontiers in Psychology (2026). https://doi.org/10.3389/fpsyg.2026.1953847
