BrainOmni
=========

.. neuralbench-model:: brainomni brainomni_meg

Description
~~~~~~~~~~~

BrainOmni is a joint EEG/MEG foundation model pretrained on ~2,000 h of EEG
and ~660 h of MEG from 22 datasets at 256 Hz [#Xiao2025]_.  A frozen tokenizer
(SEANet encoder, cross-attention from the channels to 16 latent sources,
residual vector quantizer) turns each 2 s window (512 samples, 25% overlap)
into 8 tokens, which a spatio-temporal transformer then processes.  As in the
released code, the last transformer block is dropped downstream.

Channel handling
~~~~~~~~~~~~~~~~

Channels are identified by their geometry rather than their name, so any EEG
montage or MEG system works.  ``brainomni`` uses ``ChannelPositions``
(head-frame EEG positions); ``brainomni_meg`` uses ``MegChannelPositions``
(device-frame sensor positions, coil directions and classes, as in
pretraining).  ``NtBrainOmni`` embeds this geometry per sample and masks
channels without a position out of the tokenizer's attention.

Notes
~~~~~

* The normalization and the frozen tokenizer run in IEEE fp32 (no autocast, no
  TF32): under cuDNN's default TF32, 0.4% of its quantized tokens differ from
  CPU fp32 on an H100.

Known limitations
~~~~~~~~~~~~~~~~~

* **MEG sensor types** -- ``MegChannelPositions`` only tells planar
  gradiometers apart, so a ``mag`` channel counts as a magnetometer only next
  to planar gradiometers (MEGIN).  This matches the released typing on MEGIN,
  CTF and KIT (axial gradiometers count as gradiometers), but labels BTi/4D
  and OPM magnetometers as gradiometers.  BrainOmni's MEG pretraining has no
  BTi/4D or OPM recordings, and the released typing lowers scores on HCP
  ``motor_execution``.
* **Window length** -- windows shorter than 2 s are zero-padded to 2 s, as
  released, so a 1 s window still yields 8 tokens, half of them from padding.
* **Rotary embedding** -- the checkpoint caches the temporal rotary embedding
  as cosines only (zero sine); NeuralBench keeps it, like the released code
  and braindecode.

References
~~~~~~~~~~

.. [#Xiao2025] Xiao, Qinfan, et al. "BrainOmni: A Brain Foundation Model for
   Unified EEG and MEG Signals." NeurIPS (2025).
