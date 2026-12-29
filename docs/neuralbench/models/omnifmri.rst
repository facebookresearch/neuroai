Omni-fMRI
=========

.. neuralbench-model:: omnifmri

Description
~~~~~~~~~~~

Omni-fMRI is an atlas-free masked autoencoder for fMRI volumes [#Wang2026]_: a
ViT-B over dynamic voxel patches (4³ and 8³) that drops the background and
merges smooth regions. It encodes 40-frame windows of 96³ volumes; NeuralBench
uses the encoder's class token for each window.

Spaces
~~~~~~

Omni-fMRI reads the ``mni6_96`` space shared with SwiFT and NeuroSTORM. Each
task window is padded to whole 40-frame windows, each encoded alone.

Known limitations
~~~~~~~~~~~~~~~~~

The checkpoint was pretrained on recordings resampled to a 0.72 s TR and
z-scored once over each recording's brain voxels; NeuralBench feeds it
``mni6_96`` volumes at 1 Hz, each voxel z-scored over time.

References
~~~~~~~~~~

.. [#Wang2026] Wang et al. "Omni-fMRI: A Universal Atlas-Free fMRI
   Foundation Model." ICML (2026).
