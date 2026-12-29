<Model name>
============

..
   The directive renders the facts the model registry and ``models/<name>.yaml``
   hold: devices, class, checkpoint, parameters, pretraining, usage, the config,
   the preprocessing the model reads and the NeuralBench datasets in its
   pretraining data. Do not restate them, nor other choices the config makes:
   a choice's reason is a comment next to it in the YAML, which the page shows.

   References are labeled footnotes, local to the page: ``[#Key]_`` and
   ``.. [#Key]``.

.. neuralbench-model:: <-m name> [<-m name> ...]

Description
~~~~~~~~~~~

<What the model is, as published: architecture, pretraining objective and data
[#Key]_.>

Channel handling
~~~~~~~~~~~~~~~~

<How NeuralBench maps a dataset's channels or sensors onto the model, where
the config cannot say it.  fMRI pages call this section "Spaces": the spaces
the model reads and how.>

Notes
~~~~~

<Optional: what a reader needs and neither the registry nor the config holds,
e.g. corrections to the published pretraining data, the weights' license, what
NeuralBench drops from the released model.>

Known limitations
~~~~~~~~~~~~~~~~~

<Optional.>

References
~~~~~~~~~~

.. [#Key] <reference>
