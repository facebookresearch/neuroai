Perception vs. imagination classification
==========================================

.. neuralbench-task:: eeg perception_imagination

Description
~~~~~~~~~~~

The perception vs. imagination task decodes whether a participant is perceiving a stimulus or imagining it. In Wilson2023Eeg [#Wilson2023]_, 12 participants read one of three written words (flower, guitar, penguin), each shown in varied fonts and colors, and then imagined the same written word on the blank white card that had carried it. Since the word is on screen only during perception, the two classes differ in visual input as well as in imagery: decoding relies mostly on posterior alpha power, which is lower while the word is visible.

[#Wilson2023]_ report 76% accuracy on the same written-word trials (Table 3), with one logistic regression per participant and session evaluated by stratified 5-fold cross-validation, on windows that start at stimulus onset. This task instead tests on participants unseen in training, which is harder.

References
~~~~~~~~~~

.. [#Wilson2023] Wilson, Holly, et al. "EEG-based BCI Dataset of Semantic Concepts for Imagination and Perception Tasks." Scientific Data 10.1 (2023): 386.
