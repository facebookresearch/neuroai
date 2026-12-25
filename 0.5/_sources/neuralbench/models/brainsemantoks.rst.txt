Brain-Semantoks
===============

.. neuralbench-model:: brainsemantoks

Description
~~~~~~~~~~~

Brain-Semantoks learns semantic tokens of brain dynamics: a transformer over
network-level tokens, pretrained by self-distillation (SimDINO) with masked
network tokens on 37.5K UK Biobank resting-state recordings [#Gijsen2026]_.
NeuralBench uses the pretrained teacher encoder.

Spaces
~~~~~~

Brain-Semantoks reads Schaefer-400 (7-network order), Tian-S3 and Buckner-7
parcels: all 457 from MNI volumes (``mni2schaefer400x7_tians3_buckner7``), or
450 from fsLR 91k CIFTI (``schaefer400x7_tians3``), whose missing cerebellum
tokens take the learned mask token, as the authors advise.  A task runs in
each of the two spaces it offers.

Known limitations
~~~~~~~~~~~~~~~~~

The authors pretrain on 100-frame crops at 0.5 Hz (200 s).  NeuralBench feeds
1 Hz, so a 20-frame token spans 20 s instead of 40 s, and a task window of 4 to
21 s gives one zero-padded data patch per network, the other four patches
taking the learned mask token, as the authors do for short segments.  The
benchmark's probes replace the authors' head (class token and mean token, batch
normalization, linear layer).

References
~~~~~~~~~~

.. [#Gijsen2026] Gijsen, Sam, et al. "Brain-Semantoks: Learning Semantic Tokens
   of Brain Dynamics with a Self-Distilled Foundation Model." ICLR (2026).
