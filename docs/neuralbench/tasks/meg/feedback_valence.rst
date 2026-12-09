Feedback valence classification
===============================

.. neuralbench-task:: meg feedback_valence

Description
~~~~~~~~~~~

Participants picked one symbol of a pair in a probabilistic selection task and received win ("Correct") or loss ("Incorrect") feedback [#Pirrung2025]_ [#Frank2004]_. The task predicts the feedback valence, which evokes the reward positivity over frontal sensors [#Proudfit2015]_.

Controls
~~~~~~~~

* The two feedback words differ visually, so early visual responses could separate the classes. Models stay at chance on the first 200 ms after feedback alone, and leaving those 200 ms out does not lower the score.
* Win probability rises as participants learn, so the label also correlates with time in the run.

Dataset notes
~~~~~~~~~~~~~

* The task pools adults with major depressive disorder and controls.
* Three subject folders copy another participant's recording and one has no events; they are excluded.

References
~~~~~~~~~~

.. [#Pirrung2025] Pirrung, Christopher J. H., et al. "Hypoactivation of the Ventromedial Frontal Cortex in Major Depressive Disorder: A Magnetoencephalography Study of the Reward Positivity." Biological Psychiatry: Cognitive Neuroscience and Neuroimaging 10.7 (2025): 750-758. https://doi.org/10.1016/j.bpsc.2024.11.002
.. [#Frank2004] Frank, Michael J., Lauren C. Seeberger, and Randall C. O'Reilly. "By carrot or by stick: cognitive reinforcement learning in parkinsonism." Science 306.5703 (2004): 1940-1943. https://doi.org/10.1126/science.1102941
.. [#Proudfit2015] Proudfit, Greg Hajcak. "The reward positivity: From basic research on reward to a biomarker for depression." Psychophysiology 52.4 (2015): 449-459. https://doi.org/10.1111/psyp.12370
