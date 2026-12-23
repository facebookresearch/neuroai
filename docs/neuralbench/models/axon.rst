AXON
====

.. neuralbench-model:: axon

Description
~~~~~~~~~~~

AXON is a transformer whose tokens are one-second patches of each electrode
[#Jain2026]_.  Each layer runs two attention paths in parallel, one along time
within an electrode and one across electrodes at a time step, and a per-token
gate mixes them.  Electrodes are identified by their 3-D position only.  It was
pretrained as a masked autoencoder on TUEG, I-CARE and two private clinical
sets at 200 Hz.

Channel handling
~~~~~~~~~~~~~~~~

Each channel is placed by name, after ``channel_mapping``, at its
``standard_1005`` or ``GSN-HydroCel-129`` position in MNE's head frame, as
braindecode places a channel without a digitized position; bipolar ``A-B``
channels sit at the midpoint of ``A`` and ``B``, or at ``A`` when ``B`` is an ear or
mastoid.  Channels that cannot be placed are dropped.

Notes
~~~~~

AXON runs by name only: ``-m all`` and ``-m all_fm`` leave it out.

Known limitations
~~~~~~~~~~~~~~~~~

* **Window tail** -- patches advance by 0.9 s, so the last 0.9 s or less of a
  window falls outside the last patch.

References
~~~~~~~~~~

.. [#Jain2026] Jain, Mahir, et al. "Adaptive Anisotropic Attention for
   Axis-Structured Signals." arXiv:2609.08788 (2026).
