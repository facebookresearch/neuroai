Word decoding
=============

.. neuralbench-task:: eeg word

Description
~~~~~~~~~~~

Participants read sentences presented one word at a time on a screen [#Nieuwland2018]_. The task retrieves the word being read among the words of the test sentences, as in [#dAscoli2025]_.

Controls
~~~~~~~~

* Frequent words would dominate a per-window score. Each word type is therefore scored once, on its averaged predictions, so a constant prediction scores 0.500.
* The word vectors encode length and frequency, which also shape the EEG response. A brain-free predictor using only these scores about 0.8, so a score above 0.5 does not show semantic decoding by itself. Removing them from the targets would remove about half of their similarity structure, so the targets are kept.

References
~~~~~~~~~~

.. [#Nieuwland2018] Nieuwland, Mante S., et al. "Large-scale replication study reveals a limit on probabilistic prediction in language comprehension." eLife 7 (2018): e33468.
.. [#dAscoli2025] d'Ascoli, Stéphane, et al. "Towards decoding individual words from non-invasive brain recordings." Nature Communications 16.1 (2025): 10521.
