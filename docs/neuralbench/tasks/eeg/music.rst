Music decoding
==============

.. neuralbench-task:: eeg music

Description
~~~~~~~~~~~

The music task retrieves the music a participant is hearing, as the speech task does for speech. In the default dataset, 20 participants (10 non-musicians, 10 expert pianists) listened to ten monophonic melodies played with a piano sound, each 2 to 3 minutes long and heard three times.

Dataset notes
~~~~~~~~~~~~~

* The release does not ship the audio. The study renders each piece from the released note onsets and pitches with piano-like tones lasting until the next onset; their envelope correlates with the released audio envelope at r = 0.59 to 0.90 per piece, with no lag.
* Each recording starts 1 s before the music; the audio events start there.
