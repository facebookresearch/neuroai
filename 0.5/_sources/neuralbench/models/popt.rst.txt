PopT
====

.. neuralbench-model:: popt

Description
~~~~~~~~~~~

The Population Transformer (PopT) aggregates per-electrode features into a
population representation [#Chau2025]_.  It does not encode the raw signal:
each contact is represented by the embedding of a frozen per-channel model,
here :doc:`brainbert`, which PopT combines with the contact's 3-D position.
It was pretrained on the sEEG of a dataset not named here (review pending) with channel-level and
ensemble-level discrimination objectives, on 768-dim BrainBERT features.

Channel handling
~~~~~~~~~~~~~~~~

BrainBERT runs frozen on each real contact alone, its spectrogram z-scored as
in :doc:`brainbert`.  Each contact is then placed by its coordinates, in
millimetres along the left, inferior and posterior axes of the
grid PopT was pretrained on, rounded to PopT's integer grid; a contact without
a position takes the CLS token's.  The probe reads the CLS token, PopT's own
read-out, with the electrode tokens.  No channel adapter merges the contacts,
since a virtual channel has no coordinate.

Known limitations
~~~~~~~~~~~~~~~~~

* **Unplaced contacts** -- on items without contact positions (e.g.
  ``ieeg/sleep_stage``) every contact takes the CLS token's position, so PopT
  tells the contacts apart by their features alone.

References
~~~~~~~~~~

.. [#Chau2025] Chau, Geeling, et al. "Population Transformer: Learning
   Population-level Representations of Neural Activity." ICLR (2025).
