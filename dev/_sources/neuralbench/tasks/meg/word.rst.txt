Word decoding
=============

.. neuralbench-task:: meg word

Description
~~~~~~~~~~~

Participants listened to stories. The task retrieves the word being heard among the words of the test set, as in [#dAscoli2025]_.

Controls
~~~~~~~~

* Frequent words would dominate a per-window score, which a brain-free predictor of frequency wins. Each word type is therefore scored once, on its averaged predictions, so a constant prediction scores 0.500.
* The word vectors encode length and frequency, which shape the MEG response. A brain-free predictor using only these scores about 0.8, so a score above 0.5 does not show semantic decoding by itself.

Dataset notes
~~~~~~~~~~~~~

* The released foundation model was pretrained without the test words of the default dataset, also through the MEG ``speech`` and ``sentence`` tasks.

References
~~~~~~~~~~

.. [#dAscoli2025] d'Ascoli, Stéphane, et al. "Towards decoding individual words from non-invasive brain recordings." Nature Communications 16.1 (2025): 10521.
