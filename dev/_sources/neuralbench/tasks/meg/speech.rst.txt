Speech decoding
===============

.. neuralbench-task:: meg speech

Description
~~~~~~~~~~~

The speech decoding task involves retrieving the speech a participant heard from the MEG response to continuous spoken language [#Defossez2023c]_. Each participant heard about 10 hours of an audiobook.

Dataset notes
~~~~~~~~~~~~~

* Every word token of the test set is a candidate, and the targets, which encode long audio context, cluster by audio file. When sentences were split within a session, a model that recognized the file of a window (band-power features of the MEG alone identify it for half of the windows) won most of the retrieval AUC without decoding the words. The test files are never seen in training: the pooled score equals the score ranked within each audio file.

References
~~~~~~~~~~

.. [#Defossez2023c] Défossez, Alexandre, et al. "Decoding speech perception from non-invasive brain recordings." Nature Machine Intelligence 5.10 (2023): 1097-1107.
