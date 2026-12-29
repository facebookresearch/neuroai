SwiFT
=====

.. neuralbench-model:: swift

Description
~~~~~~~~~~~

SwiFT is a 4-D Swin transformer that reads fMRI volumes directly, with
windowed self-attention over space and time [#Kim2023]_.  The official
checkpoint was pretrained contrastively on HCP-YA, UK Biobank and ABCD; it
encodes 20-frame windows of 96³ volumes into 160 tokens of 288 dimensions.

Spaces
~~~~~~

SwiFT reads the ``mni6_96`` space: MNI152NLin6Asym volumes at 2 mm, cropped or
padded to 96³.  Each task window is padded with its mean to whole 20-frame
windows, each encoded alone.

Known limitations
~~~~~~~~~~~~~~~~~

The checkpoint was pretrained at each dataset's TR (0.72 to 0.8 s) on volumes
z-scored once over each recording's brain voxels, the background at the lowest
z-score; NeuralBench feeds it ``mni6_96`` volumes, each voxel z-scored over
time, the background at zero.

References
~~~~~~~~~~

.. [#Kim2023] Kim, Peter Yongho, et al. "SwiFT: Swin 4D fMRI Transformer."
   NeurIPS (2023).
