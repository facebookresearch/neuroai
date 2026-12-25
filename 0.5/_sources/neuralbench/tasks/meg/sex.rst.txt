Sex classification
==================

.. neuralbench-task:: meg sex

Description
~~~~~~~~~~~

Participants rested with eyes open before the MOUS reading or listening task [#Schoffelen2019]_. The task predicts their sex. It is the MEG counterpart of :doc:`../eeg/sex`.

Controls
~~~~~~~~

* Head geometry alone predicts sex in MEG (87% balanced accuracy in MOUS), which is why earlier sex tasks on WAND, HCP-MEG and NIMH were dropped. The test set holds male-female pairs matched on head geometry, on which the geometry-only model scores at chance, so a model must read something else to score above it.
* The matching covers only the measured geometry (fiducials, head position, extent of the head shape); finer differences could still carry a little information.

Dataset notes
~~~~~~~~~~~~~

* The test set is 44 participants (22 men). The validation participants are a random draw and are not matched: geometry alone scores 100% on them, so a model that reads only head geometry validates well and scores at chance on the test set, or a few points below it. Validating on the 6 other matched pairs instead (the only ones left) did not reduce how much models follow head geometry, and made the ranking less stable across random draws of the test participants.
* The released foundation model was pretrained on the reading and listening MOUS studies without this task's test participants, and not on the resting-state recordings.

The following additional dataset, unvalidated (:ref:`validation`), can also be used with this task:

* ``_pooled``: MOUS, WAND [#McNabb2025]_ and the NIMH healthy research volunteers [#Nugent2022]_, tested on 80
  participants in male-female pairs matched on head geometry within each study
  (``neuralbench/scripts/meg_sex_matched_pairs.py``).

References
~~~~~~~~~~

.. [#Schoffelen2019] Schoffelen, Jan-Mathijs, et al. "A 204-subject multimodal neuroimaging dataset to study language processing." Scientific Data 6.1 (2019): 17. https://doi.org/10.1038/s41597-019-0020-y
.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
.. [#Nugent2022] Nugent, Allison C., et al. "The NIMH intramural healthy volunteer dataset: A comprehensive MEG, MRI, and behavioral resource." Scientific Data 9.1 (2022): 518. https://doi.org/10.1038/s41597-022-01623-9
