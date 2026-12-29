Models
======

NeuralBench evaluates task-specific models, trained from scratch on each task,
and foundation models, pretrained on large corpora and adapted to each task
(:ref:`adaptation`).

Each foundation model has a page: the facts of its registry entry and its
config (the devices it runs on, its checkpoint, the preprocessing it reads, and
the NeuralBench datasets in its pretraining data, whose bars are hatched in the
results), then what the model is and how NeuralBench maps a dataset's channels
onto it.

Foundation models
~~~~~~~~~~~~~~~~~

.. neuralbench-model-table:: foundation

Task-specific models
~~~~~~~~~~~~~~~~~~~~

.. neuralbench-model-table:: classic

The hyperparameters of each model are in its ``models/<name>.yaml``.

.. toctree::
    :hidden:
    :glob:

    *
