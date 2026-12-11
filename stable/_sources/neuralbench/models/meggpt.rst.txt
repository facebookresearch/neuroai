MEG-GPT
=======

.. neuralbench-model:: meggpt

Description
~~~~~~~~~~~

MEG-GPT is a 4M-parameter next-token model pretrained on Cam-CAN resting-state
MEG projected to source space: 52 Glasser52 parcels at 250 Hz, each z-scored
[#Huang2026]_.  A frozen GRU tokenizer (EphysTokenizer) turns every sample of
every parcel into one of 66 tokens; a causal transformer decoder with patched
time attention reads 100 tokens (0.4 s) of each parcel and outputs features
for the last 16.  The parcels are independent token streams that share only a
learned parcel embedding (channel attention is disabled in the released
checkpoint).  Code: `OHBA-analysis/MEG-GPT
<https://github.com/OHBA-analysis/MEG-GPT>`__ (MIT); NeuralBench runs
braindecode's :class:`~braindecode.models.MEGGPT`.

Channel handling
~~~~~~~~~~~~~~~~

NeuralBench has no MEG source projection, so a trainable ``ChannelProjection``
maps the sensors to 52 virtual parcels, z-scored per channel and window.  The
tokenizer's argmax is made differentiable with a straight-through estimator
(hard tokens forward, softmax gradients backward), so the projection trains;
frozen-backbone probes still train it, as it sits outside the wrapped model.
Inputs are reflect-padded by 84 samples at the start so the first decoded
samples get full context, and up to 8 decoder windows are spread evenly over
the input.

Notes
~~~~~

* ``braindecode/meggpt-pretrained`` holds the converted model, tokenizer and
  128-to-66 vocabulary map.
* The tokenizer picks its token by an argmax, which flips on ~3% of samples
  under bf16 autocast: it runs in IEEE fp32 without TF32, and the
  ``ChannelProjection`` feeding it trains in fp32 too.
* Dropped from the released model: the 621 Cam-CAN session embeddings
  (undefined for unseen subjects), the next-token head and the tokenizer's
  decoder.

Known limitations
~~~~~~~~~~~~~~~~~

* **Not the pretraining input** -- a learned sensor mixing is not an LCMV
  projection: on MNE sample, fine-tuned MEG-GPT on template-LCMV parcels
  already stays below a ridge on those parcels.
* **Short context** -- 0.4 s of context per decoded sample, and at most 0.5 s
  of each input decoded.
* **Mean pooling** averages over parcels, which discards their identity; the
  paper's zero-shot protocol flattens over parcels instead.

References
~~~~~~~~~~

.. [#Huang2026] Huang, Rukuang, et al. "MEG-GPT: A transformer-based
   foundation model for magnetoencephalography data." Imaging Neuroscience 4
   (2026).
