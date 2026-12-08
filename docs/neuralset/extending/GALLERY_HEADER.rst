Extending NeuralSet
===================

NeuralSet is modular by design: every component — Study, Event, Transform, Extractor — is a Pydantic model that you can subclass locally and still benefit from typed configuration, caching, and pipeline composition. See :doc:`/neuralset/philosophy` for the design rationale.

The "Create Your Own" section of each tutorial builds a working custom component: :ref:`studies and events <tuto_studies>`, :ref:`transforms <tuto_transforms>` and :ref:`extractors <tuto_extractors>`.
