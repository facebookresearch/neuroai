Nervation-ChromoFormer
======================

.. neuralbench-model:: chromoformer

Description
~~~~~~~~~~~

Nervation-ChromoFormer is a task-specific dual-stream decoder for fNIRS
windows.  Stream A applies multi-scale one-dimensional convolutions across the
channel and time axes, which captures lateralised and regional haemodynamic
patterns.  Stream B encodes each channel on its own: a multi-scale temporal
stem, temporal-bin statistics and optional 3-D optode positions are projected
to one token per channel, a Transformer mixes the tokens across channels, and
attention pools them, which captures global haemodynamic states.  The two
embeddings are layer-normalised, concatenated and fused by an MLP; during
training each stream is dropped out independently, so the head never relies on
both.  The shipped configuration trains from scratch.  A variant can initialise
Stream B from a masked-channel reconstruction checkpoint.

Channel handling
~~~~~~~~~~~~~~~~

Stream A reads the channel axis as its input channels and pads or crops it to
the channel count fixed when the model is built.  Stream B is channel-agnostic:
every channel is encoded alone and the Transformer mixes the resulting tokens,
so the weights do not depend on channel names or order and no channel adapter
is needed.  NeuralBench's fNIRS preprocessing supplies 3-D optode positions,
which are added to the channel tokens; channels whose positions are missing
keep their token without a position term, and without any positions the model
adds a learned per-index embedding.  HbO and HbR are separate channels and are
not paired by name.

Notes
~~~~~

* The shipped ``models/chromoformer.yaml`` trains from scratch and needs no
  external checkpoint.
* The optional MAE-v2 Stream B checkpoint (3.1 MB) is not distributed with
  NeuralBench.  It initialises Stream B only; Stream A, the pooling and the
  head are trained on the task.

Known limitations
~~~~~~~~~~~~~~~~~

* **Fixed Stream A width** -- Stream A's input width is fixed when the model is
  built: an input with more channels is cropped to the first ones and one with
  fewer is zero-padded.  NeuralBench builds the model from each task's channel
  count, so this only matters when a checkpoint is reused across montages.
