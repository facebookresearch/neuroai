Sustained processing negativity (SPN) classification
====================================================

.. neuralbench-task:: meg sustained_processing_negativity

Description
~~~~~~~~~~~

Children heard synthetic vowel-like sounds crossing periodicity with formant structure [#Fadeev2024b]_. The task predicts which of the four sounds was heard. The design elicits the sustained processing negativity, but the P100m also differs between conditions.

Controls
~~~~~~~~

* The sounds are interleaved at random within each run, so no block structure aligns with the label.
* The task pools autistic and typically developing children; the SPN is attenuated in the autistic group [#Fadeev2024b]_, so the score mixes both.

Dataset notes
~~~~~~~~~~~~~

* Recordings do not start at *t* = 0, so onsets are re-aligned; without this the task is at chance.
* ``sub-K0063`` runs 02/03 ship truncated files and are dropped.

References
~~~~~~~~~~

.. [#Fadeev2024b] Fadeev, Kirill A., et al. "Attenuated processing of vowels in the left temporal cortex predicts speech-in-noise perception deficit in children with autism." Journal of Neurodevelopmental Disorders 16.1 (2024): 1-24. https://doi.org/10.1186/s11689-024-09585-2
