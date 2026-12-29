CBraMod
=======

.. neuralbench-model:: cbramod

Description
~~~~~~~~~~~

CBraMod is a criss-cross transformer that splits attention into spatial
(across channels) and temporal (across patches) streams [#Wang2025]_.  It was
pretrained by masked patch reconstruction on the TUH EEG Corpus (TUEG, without
recordings shorter than 5 minutes or 30 s segments exceeding 100 µV) at
200 Hz, with 1 s patches (200 samples) and 19 10-20 channels.

Channel handling
~~~~~~~~~~~~~~~~

Any number of channels is accepted as is: there is no channel embedding to
match, so no channel set or adapter is needed.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- ``n_times`` must be a multiple of the 200-sample patch;
  windows that are not a whole number of seconds fail.
* **Patch size** -- the spectral branch hard-codes ``patch_size=200`` in
  braindecode.

References
~~~~~~~~~~

.. [#Wang2025] Wang, Jiquan, et al. "CBraMod: A Criss-Cross Brain Foundation
   Model for EEG Decoding." ICLR (2025).
