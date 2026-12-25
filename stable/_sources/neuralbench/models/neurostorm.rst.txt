NeuroSTORM
==========

.. neuralbench-model:: neurostorm

Description
~~~~~~~~~~~

NeuroSTORM is a Mamba-based 4-D model that reads fMRI volumes directly,
pretrained as a masked autoencoder on HCP-YA, HCP-A, HCP-D, ABCD and UK
Biobank [#Wang2025]_.  It encodes 20-frame windows of 96³ volumes into 160
tokens of 288 dimensions.

Spaces
~~~~~~

NeuroSTORM reads the ``mni6_96`` space it shares with :doc:`swift`:
MNI152NLin6Asym volumes at 2 mm, cropped or padded to 96³.  Each task window is
padded with its mean to whole 20-frame windows, each encoded alone.

Notes
~~~~~

* The model runs in plain PyTorch; on CUDA, the optional ``mamba-ssm``
  package provides a faster and lighter selective scan, which training
  benefits from most.

Known limitations
~~~~~~~~~~~~~~~~~

The checkpoint was pretrained on recordings resampled to a 0.8 s TR and
z-scored once over each recording's brain voxels, the background at the lowest
z-score; NeuralBench feeds it ``mni6_96`` volumes, each voxel z-scored over
time, the background at zero, one voxel off the authors' grid along y.

References
~~~~~~~~~~

.. [#Wang2025] Wang, Cheng, et al. "Towards a general-purpose foundation model
   for fMRI analysis." arXiv:2506.11167 (2025).
