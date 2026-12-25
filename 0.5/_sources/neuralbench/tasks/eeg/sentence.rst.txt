Sentence decoding
=================

.. neuralbench-task:: eeg sentence

Description
~~~~~~~~~~~

Participants read sentences presented one at a time on a screen [#Hollenstein2018]_. The task retrieves the sentence read among the test sentences.

Controls
~~~~~~~~

* A split by sentence text interleaves sentences within recordings: a brain-free predictor that knows the recording scores 0.81. Split by recording, such predictors score 0.50.
* Reading time alone predicts the targets, since mean-token embeddings encode sentence length: a ridge on sentence duration scores 0.70 on the headline.
* The headline averages a sentence's window predictions and ranks them once, so a constant prediction scores 0.500 (it scored 0.414 per window in NeuralBench-EEG v1).

References
~~~~~~~~~~

.. [#Hollenstein2018] Hollenstein, Nora, et al. "ZuCo, a simultaneous EEG and eye-tracking resource for natural sentence reading." Scientific data 5.1 (2018): 1-13.
