Image decoding
==============

.. neuralbench-task:: meg image

Description
~~~~~~~~~~~

The task retrieves the image a participant viewed from their MEG response [#Benchetrit2023b]_, here naturalistic ImageNet photographs [#Zhang2025Large]_. It is the MEG counterpart of :doc:`../eeg/image`, whose default dataset is NOD-EEG.

Dataset notes
~~~~~~~~~~~~~

* THINGS-MEG [#Hebart2023]_ (4 participants viewing images from the THINGS database [#Hebart2019b]_, with a predefined test set of 200 images seen by every participant) is an alternative dataset (``--dataset hebart2023thingsmeg``). It cannot be the default dataset: the released foundation model was pretrained on it, without its test images.

References
~~~~~~~~~~

.. [#Benchetrit2023b] Benchetrit, Yohann, Hubert Banville, and Jean-Rémi King. "Brain decoding: toward real-time reconstruction of visual perception." arXiv preprint arXiv:2310.19812 (2023).
.. [#Zhang2025Large] Zhang, Guohao, et al. "A large-scale MEG and EEG dataset for object recognition in naturalistic scenes." Scientific Data 12.1 (2025): 857.
.. [#Hebart2023] Hebart, Martin N., et al. "THINGS-data, a multimodal collection of large-scale datasets for investigating object representations in human brain and behavior." Elife 12 (2023): e82580.
.. [#Hebart2019b] Hebart, Martin N., et al. "THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images." PloS one 14.10 (2019): e0223792.
