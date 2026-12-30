Video retrieval
===============

.. neuralbench-task:: fnirs video

Description
~~~~~~~~~~~

Six adults watched about 3.5 hours of silent natural movies under a very-high-density diffuse optical tomography cap: twelve 10 min training movies, then nine 1 min test clips, each played ten times. The task retrieves which moment of a test clip a participant was watching. Within participants, the authors identify which of the nine clips was watched at 58.1% after averaging the ten viewings.

Controls
~~~~~~~~

The test clips start on the same 60 s grid and play in one order shared by all participants, so a model could ride time since clip onset or position in the run instead of the content.

* Same-offset relabelling: scoring each moment against another clip's moment at the same offset brings the models back to chance, so they read the content.
* Time in the run: pairing each window with the clip shown at the same time in another test run stays at chance.

Dataset notes
~~~~~~~~~~~~~

* The test set has 6 participants; per-task scores at this size are noisy.
* ``Video`` events need the movies, written once by the study's ``prepare_stimuli()`` from the public release; they are third-party film content, not stored with NeuralBench.

