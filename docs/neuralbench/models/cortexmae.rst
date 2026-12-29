CortexMAE
=========

.. neuralbench-model:: cortexmae cortexmae_volume cortexmae_parcel

Description
~~~~~~~~~~~

CortexMAE-F is a ViT-B masked autoencoder of cortical fMRI flat maps
[#Lane2026]_: both hemispheres side by side on a 224 × 560 grid, cut into
patches of 4 frames × 16 × 16 pixels.  The official checkpoint was pretrained
on HCP-YA rest and task runs; it encodes 16-frame clips into tokens of 768
dimensions.

CortexMAE-V and CortexMAE-P are the paper's volume and parcel variants: the
same ViT-B and pretraining runs, with one token per 4 frames of an
8 × 8 × 8-voxel cube of the cortex (465 cubes) or of a Schaefer-400 parcel,
each with its own learned position embedding.

Spaces
~~~~~~

CortexMAE-F reads the ``cifti2flat`` space: fs_LR CIFTI data on the authors'
flat-map grid at 1 Hz, with their per-pixel and per-frame normalization and,
for recordings sampled faster than 1 Hz, their anti-aliasing low-pass before
the resampling.

CortexMAE-V reads the ``mni6_96`` space shared with SwiFT, NeuroSTORM and
Omni-fMRI.  The model takes the authors' cortex voxels (the Schaefer-400
parcellation on FSL's MNI152 2 mm grid), z-scores each frame over them, clips
it to ±3 and gathers the cubes with more than 10 % cortex.

CortexMAE-P reads ``schaefer400x17`` (fs_LR CIFTI data averaged over the
Schaefer-400 parcels, 17-network order) and ``mni2schaefer400x17`` on tasks
that do not offer ``schaefer400x17``; the model z-scores each frame over the
parcels and clips it to ±3.

For CortexMAE-V and CortexMAE-P, as the authors do, each voxel or parcel is
z-scored over the recording without detrending, and recordings sampled faster
than 1 Hz are low-passed before the resampling.

Each task window is split into 16-frame clips, each encoded alone.

Notes
~~~~~

The weights are released under CC BY-NC 4.0, the code under Apache-2.0.

Known limitations
~~~~~~~~~~~~~~~~~

The authors resample their pretraining and evaluation data to 1 Hz with pchip
interpolation; NeuralBench interpolates linearly at the same sample times.
On HCP-YA runs the two inputs have a per-frame correlation of 0.998.

References
~~~~~~~~~~

.. [#Lane2026] Lane, Connor, et al. "Scaling Vision Transformers for Functional
   MRI with Flat Maps." ICML (2026).
