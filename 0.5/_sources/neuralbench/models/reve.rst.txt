REVE
====

.. neuralbench-model:: reve reve_meg

Description
~~~~~~~~~~~

REVE is a ViT-style transformer with a 4-D positional encoding that combines
each electrode's 3-D position with the patch's time index [#ElOuahidi2025]_.
It was pretrained as a masked autoencoder on ~60,000 h of EEG from 92 datasets
(~25,000 subjects) at 200 Hz, with 1 s patches (200 samples).

Channel handling
~~~~~~~~~~~~~~~~

Each channel is placed by name in REVE's pretrained position bank
(case-insensitive, after ``channel_mapping``; a bipolar name at the midpoint of
its electrodes, or at its anode when only that one is known); channels that
cannot be placed are dropped; a channel referred to an ear or mastoid sits at
its anode.  A montage the bank names less than three quarters of is placed by the
batch's ``channel_positions`` instead, which REVE's configs request in the bank's
frame (``coord_frame: mni``, standard_1005's native frame).  Training jitters the
positions by 2.5 mm, as the authors do.

On MEG, ``-m reve`` places every sensor at its own position that way, and
``reve_meg`` (``snap_to_bank``) moves each sensor of each recording to its
nearest bank entry.

References
~~~~~~~~~~

.. [#ElOuahidi2025] El Ouahidi, Yassine, et al. "REVE: A Foundation Model for
   EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000
   Subjects." NeurIPS (2025).
