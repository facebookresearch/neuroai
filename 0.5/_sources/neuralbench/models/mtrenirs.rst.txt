MtReNIRS
========

.. neuralbench-model:: mtrenirs

Description
~~~~~~~~~~~

MtReNIRS is an fNIRS foundation model pretrained by masked reconstruction on
12 public fNIRS datasets (about 565 h of HbO/HbR at 10 Hz) [#Chae2026]_.  Each
channel is cut into 10 s windows; a window is one token, the sum of a linear
projection of its samples and a Fourier-feature embedding of the channel's
position and chromophore, and a transformer with rotary embeddings of the
window index encodes all tokens of a recording jointly.  NeuralBench runs
braindecode's ``MtReNIRS`` with the released encoder.

Channel handling
~~~~~~~~~~~~~~~~

The midpoints of the channels a task keeps are mapped onto MNE's standard 10-05
montage with the reference preprocessing's alignment: centered and RMS-scaled
onto its 343 positions, after which each channel takes the coordinates of the
nearest one (no fiducials are needed).  Each channel also carries its chromophore (HbO
or HbR), read from its name, so the encoder takes any montage without a
channel map.  Channels without a position are left out of the attention.  The
model returns one token per window and channel, which NeuralBench pools.

Notes
~~~~~

* Code and weights are MIT-licensed (``microsoft/MtReNIRS``); the checkpoint is
  loaded from braindecode's copy on the Hugging Face Hub
  (``braindecode/mtrenirs-pretrained``, at a pinned revision).

Known limitations
~~~~~~~~~~~~~~~~~

* **Partial montages** -- the mapping scales the kept channels to the whole
  10-05 cap, so a montage or a region of interest that covers part of the head
  (e.g. visual_hemifield's occipital channels) spreads over it and several
  channels share a 10-05 position.  The reference aligns each recording's whole
  montage instead; on visual_hemifield, frozen decoding is the same either way.
* **Short windows** -- a 10-16 s NeuralBench window is one token per channel:
  the samples past the last whole 10 s are dropped, as in the reference.

References
~~~~~~~~~~

.. [#Chae2026] Chae, T., Avramidis, K., Emmanouilidou, D., and Tashev, I. J.
   "MtReNIRS: A Self-Supervised Foundation Model for Transferable Neurovascular
   Representations." arXiv:2610.36159 (2026).
