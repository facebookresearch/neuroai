Age group classification
========================

.. neuralbench-task:: fnirs age_group

Description
~~~~~~~~~~~

Pairs of younger adults, or of a younger and an older adult, drew alone, drew together and solved a short collaborative activity once a week for up to six sessions [#Moffat2026]_. The task classifies whether a participant is a younger (18-35) or an older (69+) adult.

Controls
~~~~~~~~

* The deposit marks a channel bad when it lacks a cardiac component, more often in older participants (40% of channels against 29-35%), and the bad-channel mask alone predicts the age group at 0.77 balanced accuracy over all 26 source-detector pairs. The task therefore reads the 9 pairs good in at least 70% of the recordings of both groups, where the mask drops to 0.56.
* Per participant, the continuous coupling quality of these pairs, with head circumference and recording length, still predicts the group at 0.89, and no channel subset tested removes this cue. The models add age information beyond it (likelihood-ratio test, p < 0.001) but the margin is narrow: much of what separates the groups is vascular and optical rather than neural.

Dataset notes
~~~~~~~~~~~~~

* Moffat2026Longitudinal: the test set has 26 participants, 6 of them older; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Moffat2026] Moffat, Ryssa, and Emily S. Cross. "A longitudinal fNIRS hyperscanning dataset of same generation and intergenerational relationship development and collaboration." bioRxiv (2026). https://doi.org/10.64898/2026.06.26.734715
