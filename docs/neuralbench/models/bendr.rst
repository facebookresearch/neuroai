BENDR
=====

.. neuralbench-model:: bendr

Description
~~~~~~~~~~~

BENDR is a wav2vec 2.0-style model: a convolutional encoder followed by a
transformer contextualizer, pretrained contrastively on the TUH EEG Corpus
(TUEG v1.1/1.2) at 256 Hz with 19 10-20 channels plus a relative-amplitude
channel [#Kostas2021]_.

Channel handling
~~~~~~~~~~~~~~~~

A learned 1x1 ``Conv1d`` channel adapter projects the dataset channels to the
19 pretraining channels.  It is identity-initialized by name, so on 10-20
montages it starts as a pass-through, and target channels missing from the
montage start at zero.  ``NtBendr`` appends the relative-amplitude channel
itself.

Known limitations
~~~~~~~~~~~~~~~~~

* **Relative-amplitude channel** -- computed from each window's peak-to-peak
  range divided by TUEG's configured range (4861).  That range is in
  µV-scale units while the reference loader returns volts, so the channel was
  constant at about -1 during pretraining; ``NtBendr`` reproduces this on
  every dataset.
* **Read-out** -- the last contextualizer token, as the released
  ``BENDRClassification`` (the paper describes the first, start-token
  position, whose output does not depend on the input).  It covers the end
  of the window, so frozen, it misses responses at window onset and is weak on
  long windows; fine-tuning carries the model there.

References
~~~~~~~~~~

.. [#Kostas2021] Kostas, Demetres, et al. "BENDR: Using Transformers and a
   Contrastive Self-Supervised Learning Task to Learn From Massive Amounts of
   EEG Data." Frontiers in Human Neuroscience (2021).
