Brant
=====

.. neuralbench-model:: brant

Description
~~~~~~~~~~~

Brant is a foundation model for intracranial signals, pretrained by masked
reconstruction on a large private corpus of clinical sEEG at 250 Hz
[#Zhang2023]_.  Every channel is split into non-overlapping 6 s patches, which
a linear projection embeds with learned temporal positions and a
spectral-power embedding; a temporal transformer runs within each channel,
then a spatial transformer across channels at each patch.

Channel handling
~~~~~~~~~~~~~~~~

Each contact is patched alone and the spatial transformer reads any number of
contacts, so no channel adapter merges them; zero-padded contacts of a batch
are masked out.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window length** -- the learned temporal positions are sized from the
  window: samples past its last whole 6 s patch are cropped, and a window
  shorter than one patch is zero-padded to one.  A 1 s window is thus 83 %
  zero padding, and Brant's tokens barely vary from one such window to the
  next, so on 1 s items it often stays near the Dummy score, whatever the
  adaptation.  Tiling or stretching the window to fill the patch does not
  help.
* **Envelope signals** -- ``Bellier2023Music`` and the default dataset of
  ``ieeg/intonation`` store 100 Hz high-gamma envelopes rather than broadband voltage, so they hold
  nothing above 50 Hz, unlike the recordings Brant was pretrained on.

References
~~~~~~~~~~

.. [#Zhang2023] Zhang, Daoze, et al. "Brant: Foundation Model for Intracranial
   Neural Signal." NeurIPS (2023).
