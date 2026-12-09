Brain-JEPA
==========

.. neuralbench-model:: brainjepa

Description
~~~~~~~~~~~

Brain-JEPA is a ViT-B pretrained on UK Biobank resting-state fMRI as a
joint-embedding predictive architecture: it predicts the latents of masked
regions of parcel time series, with gradient positioning of the parcels and
spatiotemporal masking [#Dong2024]_.  NeuralBench uses the target encoder of
the 300-epoch checkpoint.

Spaces
~~~~~~

Brain-JEPA reads the 450 parcels of ``schaefer400_tians3``: the 50 Tian-S3
subcortical parcels, then the 400 Schaefer cortical parcels.

Notes
~~~~~

* The encoder is adapted from the authors' code, itself based on I-JEPA
  (CC BY-NC 4.0).

Known limitations
~~~~~~~~~~~~~~~~~

The authors robust-scale each region with population statistics, then z-score
the whole recording.  A single recording cannot reproduce the population
statistics, and one z-score over the recording leaves parcel amplitudes up to
7-fold apart, so NeuralBench z-scores each parcel after its linear detrend;
the checkpoint's own predictor matches its target encoder better on these
inputs.  NeuralBench feeds 1 Hz instead of the pretraining rate (0.45 Hz: TR
0.735 s, every third frame), so a 16-frame patch spans 16 s instead of 35 s;
a task window of 4 to 21 s gives one or two patches (the authors use 160-frame
segments), padded with each region's mean.  The benchmark's probes replace the
authors' head (mean over tokens, layer and batch normalization, linear layer).

References
~~~~~~~~~~

.. [#Dong2024] Dong, Zijian, et al. "Brain-JEPA: Brain Dynamics Foundation
   Model with Gradient Positioning and Spatiotemporal Masking." NeurIPS (2024).
