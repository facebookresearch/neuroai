Sentence decoding
=================

.. neuralbench-task:: meg sentence

Description
~~~~~~~~~~~

The task retrieves the sentence a participant heard from their MEG response, over about 10 hours of an audiobook per participant.

Dataset notes
~~~~~~~~~~~~~

* Splitting by sentence text within a recording, rather than holding out whole sessions (chapters heard by every subject), let a model that recognizes the audio file, or the position in it, beat sentence decoding.
* Scoring per sentence matters: per window, longer sentences count more and a constant prediction scores above chance; per sentence, it scores exactly 0.500, as for :doc:`word`.

