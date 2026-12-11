Lateralized readiness potential (LRP) classification
====================================================

.. neuralbench-task:: meg lrp

Description
~~~~~~~~~~~

Participants of WAND's Simon task [#McNabb2025]_ pressed a button with the hand selected by a stimulus's color. The task predicts which hand is about to press from MEG ending before the press, reading the lateralized motor preparation [#Shibasaki2006]_. Unlike the EEG ``lrp`` task, the window excludes the press.

Controls
~~~~~~~~

* The window contains the stimulus, whose color selects the hand. On error presses alone, models still predict the hand that moved, whereas reading the color would put them below chance.

Dataset notes
~~~~~~~~~~~~~

* Errors (about 3% of presses) are labeled by the hand that moved.
* The finger EMG channel is typed ``eeg``. The default MEG ``picks`` exclude it; ``picks: [data]`` would expose it.

References
~~~~~~~~~~

.. [#McNabb2025] McNabb, Carolyn B., et al. "WAND: A multi-modal dataset integrating advanced MRI, MEG, and TMS for multi-scale brain analysis." Scientific Data 12.1 (2025): 220. https://doi.org/10.1038/s41597-024-04154-7
.. [#Shibasaki2006] Shibasaki, Hiroshi, and Mark Hallett. "What is the Bereitschaftspotential?" Clinical Neurophysiology 117.11 (2006): 2341-2356. https://doi.org/10.1016/j.clinph.2006.04.025
