Mental arithmetic detection
===========================

.. neuralbench-task:: eeg mental_arithmetic

Description
~~~~~~~~~~~

This task involves classifying EEG signals to detect whether the participants were performing a mental arithmetic task or not [#Zyma2018]_.

Dataset notes
~~~~~~~~~~~~~

* Previous work (CBraMod, EEG-FM-Bench) framed this binary classification problem as a "mental stress" detection problem. However, as the non-arithmetic condition did not control for the cognitive workload induced by the task, we posit that the most obvious signal models can rely on for the classification task will be related to the correlates of mental arithmetic.

References
~~~~~~~~~~

.. [#Zyma2018] Zyma, Igor, et al. "Electroencephalograms during mental arithmetic task performance." Data 4.1 (2019): 14.
