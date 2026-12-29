BIOT
====

.. neuralbench-model:: biot

Description
~~~~~~~~~~~

BIOT is a transformer that tokenizes each channel's short-time Fourier
transform [#Yang2023]_.  The checkpoint was pretrained on six EEG datasets
(PREST, SHHS, CHB-MIT, IIIC Seizure, TUAB, TUEV) at 200 Hz with 18 bipolar
channels: the 16 pairs of the TCP montage plus the ear-referenced C3-A2 and
C4-A1 (from SHHS).

Channel handling
~~~~~~~~~~~~~~~~

A learned 1x1 ``Conv1d`` channel adapter projects the dataset channels to the
18 bipolar channels, in pretraining order.  Rows for pairs whose electrodes
are both present start as the +1/-1 derivation, on top of the default random
initialization, since an all-zero row would freeze under the STFT magnitude.

Notes
~~~~~

* Only the official training splits of TUAB and TUEV were in the pretraining
  data, and NeuralBench tests on their official evaluation splits: their bars
  are hatched for the dataset, though its test examples were held out.

Known limitations
~~~~~~~~~~~~~~~~~

* **Fixed channel tokens** -- the pretrained channel tokens are tied to the 18
  bipolar channels; the learned adapter is not guaranteed to keep their
  meaning on other montages.

References
~~~~~~~~~~

.. [#Yang2023] Yang, Chaoqi, et al. "BIOT: Biosignal Transformer for
   Cross-data Learning in the Wild." NeurIPS (2023).
