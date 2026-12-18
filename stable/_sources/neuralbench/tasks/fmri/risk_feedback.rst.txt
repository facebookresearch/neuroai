Risk feedback classification
============================

.. neuralbench-task:: fmri risk_feedback

Description
~~~~~~~~~~~

Adults of the UCLA Consortium for Neuropsychiatric Phenomics (healthy, or with schizophrenia, bipolar disorder or ADHD) performed the balloon analog risk task: each pump inflates a balloon and adds to its reward, until the participant cashes it out or it explodes and the reward is lost [#Poldrack2016]_. The task classifies whether a balloon explodes or is cashed out, as the loss vs gain feedback of MEG ``feedback_valence``.

Dataset notes
~~~~~~~~~~~~~

* The two outcomes differ by the finger that makes the last press (see the unvalidated ``_response_finger``) and by when the outcome is shown (about 2 s after the press for an explosion).

References
~~~~~~~~~~

.. [#Poldrack2016] Poldrack, Russell A., et al. "A phenome-wide examination of neural and cognitive function." Scientific Data 3 (2016): 160110.
