Cognitive state classification
==============================

.. neuralbench-task:: fnirs cognitive_state

Description
~~~~~~~~~~~

Participants performed seven 3-minute tasks in random order in each of three sessions, from mental arithmetic and an auditory 2-back to right-arm motor imagery, passive and active arm movement, and their combinations [#Ajra2026]_. The task classifies which of the seven was performed.

Controls
~~~~~~~~

* The label is constant over each block, so the block is the unit: on the 111 test blocks, a classifier without signal exceeds 0.20 balanced accuracy (chance 0.14) in 5% of draws. The best models sit at about that bound, making this, with :doc:`attention_direction <attention_direction>`, one of the two weakest validated NB-fNIRS tasks.
* Coarser labels (cognitive / motor / combined, or cognitive vs motor) do no better on the same split.

Dataset notes
~~~~~~~~~~~~~

* Ajra2026Multimodal: the test set has 6 participants; per-task scores at this size are noisy.

References
~~~~~~~~~~

.. [#Ajra2026] Ajra, Zaineb, et al. "Multimodal dataset from the CMx7-MM Experiment." OpenNeuro (2026). https://doi.org/10.18112/openneuro.ds007554.v1.0.0
