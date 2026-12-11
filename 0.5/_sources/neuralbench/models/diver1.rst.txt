DIVER-1
=======

.. neuralbench-model:: diver1 diver1_eeg

Description
~~~~~~~~~~~

DIVER-1 is an electrophysiology foundation model pretrained by masked
reconstruction (time, FFT and STFT targets) [#Han2025]_.  The released 1s-Small
encoder (width 512, 12 layers) was pretrained jointly on iEEG (AJILE12 and
private ECoG/sEEG) and scalp EEG (TUEG, HBN, NCHSDB, PEERS), ~60k hours
resampled to 500 Hz.  The authors release it for EEG tasks.  Their iEEG
evaluations use iEEG-only encoders (the 0.1 s Tiny is released), since joint
pretraining slightly lowered iEEG scores (their Appendix D.4).  Every
(channel, 1 s patch) pair is a token.

Channel handling
~~~~~~~~~~~~~~~~

Each channel is embedded by its 3-D position (sinusoidal, in millimetres) and
its modality (EEG or intracranial, plus the grid / strip / depth subtype), so
any montage works and no channel adapter is used.  ``diver1_eeg`` types every
electrode as EEG and maps MNE head-frame positions to the MNI frame of the
Colin27 10-05 template (``head_to_mni``), where the reference preprocessing
places scalp electrodes (FieldTrip ``standard_1005.elc``); the two frames are
~50 mm apart, which shifts the positional encoding noticeably.  ``diver1``
reads iEEG contact positions as given.

Known limitations
~~~~~~~~~~~~~~~~~

* **Sampling rate** -- the patch CNN is tied to 500 samples per 1 s patch, so
  lower-rate EEG is upsampled.  The token count does not depend on it, but
  the neuro cache is ~2.5x that of the 200 Hz models.
* **Window length** -- a window that does not fill its last 1 s patch is
  right-padded with zeros.
* **Position frame** -- ``head_to_mni`` is exact for montages set from the
  Colin27 template (MNE's ``standard_1005``), and a template-based
  approximation for other montages and digitized positions.
* **Derived signals** -- DIVER-1 reads voltages on a fixed scale, so on the
  iEEG datasets released as high-gamma envelopes or z-scored signals in
  arbitrary units (Bellier2023Music, the default dataset of ``ieeg/intonation``
  and the dataset of ``ieeg/_feedback_valence``) nearly every sample sits at the clamp.

References
~~~~~~~~~~

.. [#Han2025] Han, Danny Dongyeop, et al. "DIVER-1: Deep Integration of Vast
   Electrophysiological Recordings at Scale." arXiv:2512.19097 (2025).
