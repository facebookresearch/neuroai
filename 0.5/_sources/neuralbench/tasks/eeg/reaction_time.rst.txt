Reaction time prediction
========================

.. neuralbench-task:: eeg reaction_time

Description
~~~~~~~~~~~

Participants clicked when they detected a visual contrast change, as in Challenge 1 of the `EEG Challenge 2025 <https://eeg2025.github.io/>`__ [#Aristimunha2025]_. The task predicts where, within the window, the response falls.

Dataset notes
~~~~~~~~~~~~~

* The official challenge metric, normalized RMSE, is logged alongside the headline.
* ``_lin2025somatomotor`` (unvalidated, :ref:`validation`) uses the EEG of participants lifting a finger in answer to a median-nerve stimulus [#Lin2025]_. Its single test participant has the least variable reaction times, so the score is noisy, and each window contains the stimulation artifact.

References
~~~~~~~~~~

.. [#Aristimunha2025] Aristimunha, Bruno, et al. "EEG Foundation Challenge: From Cross-Task to Cross-Subject EEG Decoding." arXiv preprint arXiv:2506.19141 (2025).
.. [#Lin2025] Lin, Fa-Hsuan, et al. "somatomotor: multi-subject, multi-modal (sMRI+MEG+EEG) neuroimaging dataset for median nerve stimulation and motor responses." OpenNeuro (2025). https://doi.org/10.18112/openneuro.ds006035.v1.0.0
