Migraine classification
=======================

.. neuralbench-task:: fnirs migraine_diagnosis

Description
~~~~~~~~~~~

Interictal migraine patients and healthy controls performed six head-down-to-knees maneuvers, three slow and three fast, each held for 20 s. The task classifies whether a hold comes from a patient or a control. The authors separate the groups at 92% balanced accuracy per participant, with hand-crafted features.

Controls
~~~~~~~~

* The release stores patients and controls in two source files, so an acquisition difference could carry the label. The groups share montage, recording length and number of holds, and their HbO / HbR amplitude and noise do not differ (Mann-Whitney p >= 0.17).

Dataset notes
~~~~~~~~~~~~~

* The test set has 19 participants (8 patients); per-task scores at this size are noisy.
* The deposit has no optode positions. The paper names its probe that of Mutlu et al. [#Mutlu2020]_ (same device and settings), whose Table 1 gives the MNI coordinates of the 22 long channels; every recording carries them, the same for every participant, so positions carry no group information. Two checks support the mapping: the paper's "paramedian channels flanking the midline" (4 and 6) land at x = 11 and -4 mm, and channels closer on the table correlate more (none of 5,000 random reassignments as strongly). A left-right mirror keeps every distance, so the side rests on the shared probe numbering. Short channels sit at their source's long channels' mean (about 1-1.5 cm off).

References
~~~~~~~~~~

.. [#Mutlu2020] Mutlu, Murat Can, et al. "Functional Near-Infrared Spectroscopy Indicates That Asymmetric Right Hemispheric Activation in Mental Rotation of a Jigsaw Puzzle Decreases With Task Difficulty." Frontiers in Human Neuroscience 14 (2020): 252. https://doi.org/10.3389/fnhum.2020.00252
