BrainBERT
=========

.. neuralbench-model:: brainbert

Description
~~~~~~~~~~~

BrainBERT is a transformer over the spectrogram of a single intracranial
contact: a short-time Fourier transform turns the signal into time frames,
each frame is a token, and the model was pretrained to reconstruct masked
regions of the spectrogram [#Wang2023]_.  The checkpoint was pretrained on the
sEEG of a dataset not named here (review pending) at 2048 Hz (STFT of 400 samples, overlap 350),
keeping the 40 lowest 5.12 Hz bins (up to ~200 Hz).

Channel handling
~~~~~~~~~~~~~~~~

Each contact is encoded alone, so any number of contacts runs and no channel
adapter merges them; zero-padded contacts of a batch are masked out.
``NtBrainBERT`` scales the STFT window and overlap to the input rate, so that
512 Hz input keeps the pretrained 5.12 Hz bins.  Each frequency is z-scored with
the statistics of the contact's recording, as in the authors' Neuroprobe runs
[#Zahorodnii2025]_, rather than of the window as in the original code.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- windows under 0.66 s (``ieeg/high_freq_oscillation``,
  ``ieeg/n170``) are too short for the model's pooling, and their STFT frames
  are zero-padded.
* **Trials stored apart** -- studies storing each trial as its own recording, or
  as a crop of a multi-trial file, z-score each window with its trial's
  statistics (e.g. ``ieeg/clinical_event``).
* **Envelope signals** -- ``Bellier2023Music`` and the default dataset of
  ``ieeg/intonation`` store 100 Hz high-gamma envelopes, whose bins above 50 Hz hold only noise.
* **Memory** -- every contact is its own sequence, so memory grows with the
  number of contacts.

References
~~~~~~~~~~

.. [#Wang2023] Wang, Christopher, et al. "BrainBERT: Self-supervised
   representation learning for intracranial recordings." ICLR (2023).
.. [#Zahorodnii2025] Zahorodnii, Andrii, et al. "Neuroprobe: Evaluating
   intracranial brain responses to naturalistic stimuli." arXiv:2509.21671
   (2025).
