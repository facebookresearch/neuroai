Clinical event detection
========================

.. neuralbench-task:: eeg clinical_event

Description
~~~~~~~~~~~

Clinical EEG recordings are annotated with artifacts, eye movements, epileptiform discharges and background [#Harati2015]_. The task predicts which of these events a window contains.

Controls
~~~~~~~~

* Previous work (BIOT, LaBraM, CBraMod) uses windows centered on every per-second, per-channel event, so examples overlap, repeat up to once per channel, and can appear with different labels. Here consecutive and cross-channel events are merged into blocks, windows are extracted within them, and the task is multilabel.

References
~~~~~~~~~~

.. [#Harati2015] Harati, Amir, et al. "Improved EEG event classification using differential energy." 2015 IEEE Signal Processing in Medicine and Biology Symposium (SPMB). IEEE, 2015.
