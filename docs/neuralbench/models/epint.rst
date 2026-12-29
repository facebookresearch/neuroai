EpiNT
=====

.. neuralbench-model:: epint

Description
~~~~~~~~~~~

EpiNT (Epilepsy Neurophysiological Transformer) is a channel-independent
transformer pretrained by masked frequency-domain code prediction on ~2,700 h
of scalp EEG and intracranial EEG (ECoG, sEEG) from 1,199 patients in 13
datasets [#Zhang2025]_.  It encodes 3 s of one channel at 1024 Hz, in patches
of 256 samples.

Channel handling
~~~~~~~~~~~~~~~~

Every contact is encoded alone, so one checkpoint serves any montage and no
channel adapter merges the contacts.  ``NtEpiNT`` cuts each window into 3 s
pieces, which it encodes one at a time, so any window length runs.

Known limitations
~~~~~~~~~~~~~~~~~

* **Envelope signals** -- ``Bellier2023Music`` and the default dataset of
  ``ieeg/intonation`` store 100 Hz high-gamma envelopes rather than broadband voltage, so they hold
  nothing above 50 Hz, unlike the recordings EpiNT was pretrained on.

References
~~~~~~~~~~

.. [#Zhang2025] Zhang, Runkai, et al. "Cross-Modal Epileptic Signal
   Harmonization: Frequency Domain Mapping Quantization for Pre-training a
   Unified Neurophysiological Transformer." arXiv:2506.17068 (2025).
