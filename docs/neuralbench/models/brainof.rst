Brain-OF
========

.. neuralbench-model:: brainof brainof_meg brainof_fmri

Description
~~~~~~~~~~~

Brain-OF is a foundation model pretrained jointly on fMRI, EEG and MEG (37
datasets, 5.87M samples, 32k participants) by masked temporal-frequency
modeling: masked patches are reconstructed in time and in frequency
[#Guo2026]_.  Every channel (EEG electrode, MEG sensor or fMRI region) is cut
into patches of 64 samples, which a small convolution embeds; an
any-resolution sampler (ARNESS) then cross-attends 128 latents to these
tokens, and a 12-layer transformer with DINT attention and a sparse mixture of
experts (8 experts, 2 active, plus a shared one) processes the latents.
``NtBrainOF`` ports the encoder from the authors' code (Apache 2.0) and
returns the 128 latents.

Channel handling
~~~~~~~~~~~~~~~~

Brain-OF has no channel, sensor or modality embedding: the patches are laid
out channel-major and told apart only by their rotary position, so any
montage, MEG system or parcellation runs, in the channel order of the
extractor.  The authors fixed one order per MEG system: MEGIN sensors in file
order, CTF sensors by name, 4D sensors A1 to A248.  The extractor's order is
the same on MEGIN and CTF; 4D sensors come in file order.  A
channel that is zero over the whole window (absent from the recording, or
batch padding) is masked out.  On EEG and MEG the others take consecutive
positions, as if it had been dropped.  On fMRI every region keeps the
positions of its row, which is its only identity: the authors always lay out
the 246 Brainnetome regions in label order.  Pretraining kept every sample
within 2,048 tokens (channels x patches); past that, signal tokens share
rotary positions with the latents, and ``NtBrainOF`` logs a warning: 306
MEGIN sensors fit windows of up to 1.92 s at 200 Hz.  Each window is centered
in whole patches with zeros, as in the authors' ``DataTransform``.

On fMRI, Brain-OF reads ``mni2brainnetome246``: MNI volumes averaged into the
246 regions of the authors' 2 mm Brainnetome atlas [#Fan2016]_, one row per
region in label order.  The atlas is applied in world coordinates.  The
authors' scripts index its array (stored right-to-left, as HCP's volumes), which
swaps the left and right regions on fMRIPrep's volumes (stored left-to-right).
A region outside the scan's field of view keeps its row, all-zero.  Each region
is z-scored over the run without detrending, as the authors z-score each region
over their samples of 256 to 512 TRs and do not detrend.

Notes
~~~~~

* The weights are released under CC BY-NC 4.0 (non-commercial use only); the
  code is Apache 2.0.
* The Brainnetome atlas is downloaded to ``~/.cache/parcellations`` on first
  use, pinned to the authors' repository.  Its official release
  (atlas.brainnetome.org) states no license and asks users to cite
  [#Fan2016]_.

Known limitations
~~~~~~~~~~~~~~~~~

* **Short fMRI windows** -- a 64-TR patch is the smallest unit Brain-OF reads,
  and it was pretrained on samples of hundreds of TRs; NeuralBench's fMRI
  windows, a few to a few tens of frames, fill one patch per region, the rest
  being zeros.
* **fMRI templates** -- the atlas is in ``MNI152NLin6Asym``; studies in
  ``MNI152NLin2009{a,c}Asym`` are a few mm off it.  The authors parcellated
  pediatric datasets with a pediatric atlas, not ported.
* **Router biases** -- the auxiliary-loss-free load-balancing biases stay as
  pretrained, though the authors' fine-tuning updates them (rate 1e-5).

References
~~~~~~~~~~

.. [#Guo2026] Guo, Hanning, et al. "Brain-OF: An Omnifunctional Foundation
   Model for fMRI, EEG and MEG." NeurIPS (2026).
.. [#Fan2016] Fan, Lingzhong, et al. "The Human Brainnetome Atlas: A New Brain
   Atlas Based on Connectional Architecture." Cerebral Cortex (2016).
