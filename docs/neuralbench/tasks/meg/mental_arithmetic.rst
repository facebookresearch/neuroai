Mental arithmetic (math vs story) classification
================================================

.. neuralbench-task:: meg mental_arithmetic

Description
~~~~~~~~~~~

Participants of the Human Connectome Project's language task listened to short stories or spoken arithmetic problems [#LarsonPrior2013]_ [#Barch2013]_ [#Binder2011]_. The task predicts whether a sentence is math or story. Unlike :doc:`../eeg/mental_arithmetic`, the control condition is a story rather than rest, since the data has no rest.

Controls
~~~~~~~~

* Stories and math come in separate blocks, and most of the score is block-level: from the second before the sentence onset a model reaches 63-65% balanced accuracy (60-68% when both follow a pause), against 68% from the window, whose first 0.5 s alone gives the whole score. The EOG, ECG and EMG are at chance.
* No audio or transcripts are released, so acoustic differences between number sequences and narrative speech cannot be controlled for.

Dataset notes
~~~~~~~~~~~~~

* Unlike the other HCP-MEG tasks, this one keeps trials overlapping HCP-marked bad segments.
* Math difficulty adapts to the participant.

References
~~~~~~~~~~

.. [#LarsonPrior2013] Larson-Prior, L. J., et al. "Adding dynamics to the Human Connectome Project with MEG." NeuroImage 80 (2013): 190-201. https://doi.org/10.1016/j.neuroimage.2013.05.056
.. [#Barch2013] Barch, Deanna M., et al. "Function in the human connectome: task-fMRI and individual differences in behavior." NeuroImage 80 (2013): 169-189. https://doi.org/10.1016/j.neuroimage.2013.05.033
.. [#Binder2011] Binder, Jeffrey R., et al. "Mapping anterior temporal lobe language areas with fMRI: a multicenter normative study." NeuroImage 54.2 (2011): 1465-1475. https://doi.org/10.1016/j.neuroimage.2010.09.048
