REVE
====

| **Config name**: ``REVE``
| **Pretrained checkpoint**: ``brain-bzh/reve-base`` (HuggingFace Hub)
| **Reference**: El Ouahidi et al., *REVE: A Foundation Model for EEG -- Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects*, NeurIPS 2025

REVE is a vision-transformer-style EEG foundation model pretrained via masked
autoencoding on over 60,000 hours of EEG data from 92 datasets spanning
25,000 subjects at 200 Hz.  Its defining feature is a **4D positional encoding**
that jointly encodes the 3-D spatial coordinates of each electrode and the
temporal position of each patch, enabling transfer across arbitrary electrode
configurations without retraining.

Pretraining data overlap
~~~~~~~~~~~~~~~~~~~~~~~~

.. warning::

Each channel is placed by name in REVE's pretrained position bank
(case-insensitive, after ``channel_mapping``; a bipolar name at the midpoint of
its electrodes, or at its anode when only that one is known); channels that
cannot be placed are dropped; a channel referred to an ear or mastoid sits at
its anode.  A montage the bank names less than three quarters of is placed by the
batch's ``channel_positions`` instead, which REVE's configs request in the bank's
frame (``coord_frame: mni``, standard_1005's native frame).  Training jitters the
positions by 2.5 mm, as the authors do.

On MEG, ``-m reve`` places every sensor at its own position that way.

   REVE was pretrained on 92 public EEG datasets.  Several of these overlap
   with NeuralBench evaluation datasets, which means results on the affected
   tasks may be inflated due to the model having seen the same *recordings*
   (though not the same *labels*) during self-supervised pretraining.

The known overlaps with NeuralBench evaluation tasks are:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Pretraining dataset
     - NeuralBench task
     - NeuralBench study
     - Notes
   * - TUH (26,847 h)
     - ``pathology``
     - Lopez2017
     - TUH Abnormal EEG subset
   * - TUH
     - ``clinical_event``
     - Harati2015
     - TUH EEG Events subset
   * - TUH
     - ``artifact``
     - Hamid2020
     - TUH EEG Artifact subset
   * - Lee2019_ERP
     - ``p3``
     - Lee2019Erp
     - Via MOABB
   * - Lee2019_SSVEP
     - ``ssvep``
     - Lee2019Ssvep
     - Via MOABB
   * - PhysionetMI
     - ``motor_imagery``
     - Schalk2009
     - PhysioNet eegmmidb
   * - Schirrmeister2017
     - ``motor_execution``
     - Schirrmeister2017
     - Via MOABB
   * - Liu2024
     - ``video``
     - Liu2024
     - Via MOABB
   * - THINGS2 / ON_ds003825
     - ``image``
     - Gifford2022Large
     - THINGS-EEG2 (OpenNeuro ds003825)
