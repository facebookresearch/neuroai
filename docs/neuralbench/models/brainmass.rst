BrainMass
=========

.. neuralbench-model:: brainmass

Description
~~~~~~~~~~~

BrainMass is a Transformer over functional-connectivity matrices
[#Yang2024]_: each row of a 100 × 100 Schaefer-2018 correlation matrix (one
region's correlation profile) is a token, and a shared readout reduces each
region to 8 features.  It was pretrained with masked-region modeling and a
BYOL alignment of augmented matrices on 64.6K resting-state scans from 26
datasets.  The released
checkpoint has 16 layers (the paper's model has 32); it encodes one matrix
into 800 features.

Spaces
~~~~~~

BrainMass reads the ``mni2schaefer100`` space: MNI volumes averaged in the
100 Schaefer-2018 parcels, in the 7-network order of its checkpoint.  The model
z-scores each region over the task window and computes its Ledoit-Wolf
correlation matrix, as the authors do on whole scans.  Each scan is first
cleaned as in the authors' C-PAC preprocessing (paper p. 5): the 24
head-motion regressors (Friston-24) are regressed out and a 0.01-0.08 Hz
Butterworth band-pass is applied, without detrending (``data.neuro.cleaning``).

Known limitations
~~~~~~~~~~~~~~~~~

NeuralBench windows hold a few to about twenty frames at 1 Hz, while the
authors correlate whole scans of hundreds of frames: the window's correlation
matrix is noisier than the pretraining inputs.  The band-pass keeps periods of
12.5 s and longer, so a window of a few seconds holds less than one cycle of
its pass band.

References
~~~~~~~~~~

.. [#Yang2024] Yang, Yanwu, et al. "BrainMass: Advancing Brain Network
   Analysis for Diagnosis with Large-scale Self-Supervised Learning." IEEE
   Transactions on Medical Imaging (2024).
