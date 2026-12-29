Universal Brain Model
=====================

.. neuralbench-model:: universal_brain_eeg universal_brain_meg universal_brain_ieeg universal_brain_fmri universal_brain_fnirs

Description
~~~~~~~~~~~

Universal Brain Model is one transformer encoder for EEG, MEG, iEEG, fMRI and
fNIRS, each device read by its own input layer [#Banville2026]_.  It was pretrained on the five devices jointly, by
reconstructing masked patches of the brain signals and predicting the features
of what the participant perceived (Llama-3.2-3B for text, w2v-BERT 2.0 for
speech and sounds, DINOv2-large for images and videos, at 20 Hz).  Before
pretraining, the test stimuli of each NeuralBench task and its test and
validation participants were removed from every study, with the same
participants' recordings in other studies.  Each ``universal_brain_<device>``
model evaluates that device's input layer and the shared encoder of the
released Base checkpoint (``hf://facebook/universal-brain-base``, 12 layers of
width 768), which holds the encoder only.  The paper's results and the
leaderboards are Large's (24 layers of width 1,024), whose weights are coming
soon: once released, ``--checkpoint hf://facebook/universal-brain-large`` runs it.

Channel handling
~~~~~~~~~~~~~~~~

The encoder makes one token per channel and time patch (0.5 s on EEG, MEG and
iEEG; 2 s on fMRI and fNIRS) and tells channels apart by their description, so
any montage runs:

* EEG: the electrode's 3D position in MNI305.
* MEG: the sensor's position and orientation, and whether it is a
  magnetometer or a gradiometer.
* iEEG: the contact's 3D position in the head frame, with its region and type
  when known.
* fNIRS: the MNI305 position of each source-detector pair's midpoint, its HbO
  and HbR as consecutive channels; pairs closer than 15 mm are dropped.

Spaces
~~~~~~

On fMRI, Universal Brain Model reads ``fslr32k``: the 91,282 fs_LR 32k CIFTI
grayordinates in standard order, one token per Glasser parcel or subcortical
structure and time patch.

Notes
~~~~~

* ``--checkpoint`` evaluates other weights: a revision
  (``hf://facebook/universal-brain-base@<revision>``), a local copy of the
  release, a pretraining run folder or checkpoint, or ``none`` for the same
  architecture with random weights.  Results are cached by the checkpoint's
  name, not its weights: pin a revision.
* The weights are released under CC BY-NC 4.0 (non-commercial use only); the
  code (`facebookresearch/universal-brain
  <https://github.com/facebookresearch/universal-brain>`_) is MIT.

References
~~~~~~~~~~

.. [#Banville2026] Banville, Hubert, Stéphane d'Ascoli, Simon Dahan, Julien
   Gadonneix, Bruno Aristimunha, et al. "Universal Brain Model: A unified and scalable
   architecture for human brain activity." (2026). `PDF <https://github.com/facebookresearch/universal-brain/blob/main/paper/universal_brain_model.pdf>`__
