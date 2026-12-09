Motor execution classification
==============================

.. neuralbench-task:: meg motor_execution

Description
~~~~~~~~~~~

Participants of the Human Connectome Project's motor task tapped a finger or squeezed their toes, one limb per block, paced by an arrow [#LarsonPrior2013]_ [#Barch2013]_. The task predicts which of the four limbs moved. It is the MEG counterpart of :doc:`../eeg/motor_execution`.

Controls
~~~~~~~~

* The arrow points to the side of the moving limb, so left versus right is also a visual contrast; hand versus foot is not.
* HCP-MEG records EMG of the moving limbs. The default MEG ``picks`` exclude it; ``picks: [data]`` would trivialize the task.

Dataset notes
~~~~~~~~~~~~~

* The label is constant within a HCP block, so block-level state can contribute: the previous movement, of the same limb 1.2 s earlier, already gives most of the score from the second before the cue.

References
~~~~~~~~~~

.. [#LarsonPrior2013] Larson-Prior, L. J., et al. "Adding dynamics to the Human Connectome Project with MEG." NeuroImage 80 (2013): 190-201. https://doi.org/10.1016/j.neuroimage.2013.05.056
.. [#Barch2013] Barch, Deanna M., et al. "Function in the human connectome: task-fMRI and individual differences in behavior." NeuroImage 80 (2013): 169-189. https://doi.org/10.1016/j.neuroimage.2013.05.033
