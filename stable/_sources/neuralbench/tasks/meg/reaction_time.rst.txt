Reaction time regression
========================

.. neuralbench-task:: meg reaction_time

Description
~~~~~~~~~~~

Participants of HCP-MEG's working-memory task pressed a button after every picture [#LarsonPrior2013]_. The task predicts the single-trial reaction time; the window contains the response, so it reads the latency of the motor response. It is the MEG counterpart of :doc:`../eeg/reaction_time`.

Controls
~~~~~~~~

* With the window ending before the response (tested on WAND [#McNabb2025]_), deep models fall to near-zero correlation, so the task reads the response itself rather than the pre-stimulus state, which is why it sits with :doc:`lrp` in Motor.

References
~~~~~~~~~~

.. [#LarsonPrior2013] Larson-Prior, Linda J., et al. "Adding dynamics to the Human Connectome Project with MEG." NeuroImage 80 (2013): 190-201. https://doi.org/10.1016/j.neuroimage.2013.05.056
.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
