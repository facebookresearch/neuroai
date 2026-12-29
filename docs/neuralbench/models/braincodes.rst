BrainCodes
==========

.. neuralbench-model:: braincodes

Description
~~~~~~~~~~~

BrainCodes is a lightweight foundation model pretrained through self-supervised
learning on more than 800 hours of recordings from over 1,000 participants
[#Avramidis2026]_.  It combines a vector-quantized tokenizer [#Avramidis2025]_
and a series of factorized transformer layers trained on masked code prediction
under an oscillation-injection auxiliary.

Channel handling
~~~~~~~~~~~~~~~~

Coordinates are centered on the mean of the selected electrodes and divided by
the largest centered norm.  Absolute placement is therefore removed, while
relative distances are preserved.

References
~~~~~~~~~~

.. [#Avramidis2026] Avramidis, Kleanthis, Ivan Tashev, and Dimitra Emmanouilidou.
   "BrainCodes: A Lightweight EEG Foundation Model over Discrete Neural Codes."
   arXiv:2610.29320 (2026).
.. [#Avramidis2025] Avramidis, Kleanthis, et al. "Neural Codecs as Biosignal
   Tokenizers." arXiv:2510.09095 (2025).
