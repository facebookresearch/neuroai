Music decoding
==============

.. neuralbench-task:: fmri music

Description
~~~~~~~~~~~

Participants listened to two instrumental compositions written for the study, each in two versions that reorder its sections [#Sachs2025]_. The task retrieves the segment of music being heard among the segments of the test composition.

Models train on composition A and are tested on composition B; ``_music_swapped_compositions`` is the reverse, and its results count as extra seeds of ``music``.

References
~~~~~~~~~~

.. [#Sachs2025] Sachs, Matthew E., et al. "Emotions in the Brain Are Dynamic and Contextually Dependent: Using Music to Measure Affective Transitions." eNeuro 12.7 (2025).
