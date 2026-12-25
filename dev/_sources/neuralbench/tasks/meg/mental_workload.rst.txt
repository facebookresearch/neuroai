Mental workload (0-back vs 2-back) classification
=================================================

.. neuralbench-task:: meg mental_workload

Description
~~~~~~~~~~~

Participants of the Human Connectome Project's working-memory task viewed the same pictures in 0-back and 2-back blocks [#LarsonPrior2013]_ [#Barch2013]_. The task predicts the memory load of the block. It is the MEG counterpart of :doc:`../eeg/mental_workload`, with an N-back load instead of multitasking.

Controls
~~~~~~~~

* The load is constant within a block, so block-level activity contributes alongside the item-evoked response.
* 2-back answers are slower, and reaction time alone separates the loads at 64% balanced accuracy.

References
~~~~~~~~~~

.. [#LarsonPrior2013] Larson-Prior, L. J., et al. "Adding dynamics to the Human Connectome Project with MEG." NeuroImage 80 (2013): 190-201. https://doi.org/10.1016/j.neuroimage.2013.05.056
.. [#Barch2013] Barch, Deanna M., et al. "Function in the human connectome: task-fMRI and individual differences in behavior." NeuroImage 80 (2013): 169-189. https://doi.org/10.1016/j.neuroimage.2013.05.033
