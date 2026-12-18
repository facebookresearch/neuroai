Attention direction classification
==================================

.. neuralbench-task:: fnirs attention_direction

Description
~~~~~~~~~~~

In a cocktail-party scene, participants attended to one of two talkers presented 30 degrees to the left and right, after a cue on the attended side, and looked at the attended talker's screen. The task classifies the attended side. The paper decodes it at 76.5% within participants.

Controls
~~~~~~~~

* Gaze moves with attention, so eye movements or the visual input on the attended side could carry the label. Runs with covert attention (gaze on a central cross) and with eye movements alone (no sound) both stay at chance for every model.
* The task depends on the filtering more than any other NB-fNIRS task: an earlier filter that also kept the cardiac band scored clearly higher, likely from cardiac, systemic and motion components that follow the eyes. With the current one it is, with :doc:`cognitive_state <cognitive_state>`, one of the two weakest validated NB-fNIRS tasks.

Dataset notes
~~~~~~~~~~~~~

* The test set has 6 participants; per-task scores at this size are noisy.

