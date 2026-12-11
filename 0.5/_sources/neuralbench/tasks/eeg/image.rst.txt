Image decoding
==============

.. neuralbench-task:: eeg image

Description
~~~~~~~~~~~

Participants viewed ImageNet photographs of naturalistic scenes [#Zhang2025Large]_. The task retrieves the image seen among the test images, as in [#Benchetrit2023]_.

Dataset notes
~~~~~~~~~~~~~

* The test set holds thousands of candidate images, against 200 for THINGS-EEG2, so Top-5 accuracy reads far lower than on ``Gifford2022Large``; the headline retrieval AUC does not depend on the number of candidates.

References
~~~~~~~~~~

.. [#Benchetrit2023] Benchetrit, Yohann, Hubert Banville, and Jean-Rémi King. "Brain decoding: toward real-time reconstruction of visual perception." arXiv preprint arXiv:2310.19812 (2023).
.. [#Zhang2025Large] Zhang, Guohao, et al. "A large-scale MEG and EEG dataset for object recognition in naturalistic scenes." Scientific Data 12.1 (2025): 857.
