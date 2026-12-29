CortexMAE-ReadyNeuro
====================

.. neuralbench-model:: cortexmae_readyneuro

Description
~~~~~~~~~~~

CortexMAE-ReadyNeuro is a ViT-L masked autoencoder of cortical fMRI volumes
[#Liu2026]_: cubes of 6 × 6 × 6 voxels at 2 mm and 4 frames at 1 s, placed by
a 4-D rotary embedding of their position in millimetres.
NeuralBench uses the paper's model, pretrained on ReadyNeuro (837 OpenNeuro
studies, 22,373 h, each subject in its native space).

Spaces
~~~~~~

It reads the ``mni6_96`` space shared with SwiFT, NeuroSTORM and Omni-fMRI.
The model takes the voxels of one cortical mask in MNI152NLin6Asym (the
cerebral cortex of TemplateFlow's MNI152NLin2009cAsym segmentation), z-scores
each frame over them and keeps the 929 cubes with more than 10 % cortex.  A
window of 16 frames or more is split into 16-frame clips, each encoded alone,
as the authors do; a shorter window is padded to whole 4-frame patches.

As the authors do, each voxel is z-scored over the recording without
detrending, and recordings sampled faster than 1 Hz are low-passed before the
resampling.

Notes
~~~~~

The weights are released under CC BY-NC 4.0, the code under the MIT license.

Known limitations
~~~~~~~~~~~~~~~~~

The authors draw each subject's cortical mask from its own segmentation and
resample each run to 1 s with an anti-aliasing filter and cubic interpolation;
NeuralBench uses one template mask and, after the same filter, linear
interpolation.
The encoder runs under bfloat16 autocast; the authors evaluate it under
float16.

References
~~~~~~~~~~

.. [#Liu2026] Liu, Lane, Muhammad, Abraham and Scotti. "Scaling fMRI Foundation
   Models with Native-Space Data from Heterogeneous Public Studies." NeurIPS
   Workshop on Foundation Models for the Brain and Body (2026).
