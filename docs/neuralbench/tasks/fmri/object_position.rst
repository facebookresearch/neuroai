Object position classification
==============================

.. neuralbench-task:: fmri object_position

Description
~~~~~~~~~~~

The participants of the Individual Brain Charting project watched a flickering checkerboard wedge rotate around the fixation point (retinotopic mapping) [#Pinho2018]_. The task classifies which of eight polar-angle sectors the wedge is in.

Models train on the clockwise runs and are tested on the anticlockwise runs; ``_object_position_anti2clock`` is the reverse, and its results count as extra seeds of ``object_position``.

References
~~~~~~~~~~

.. [#Pinho2018] Pinho, Ana Luísa, et al. "Individual Brain Charting, a high-resolution fMRI dataset for cognitive mapping." Scientific Data 5 (2018).
