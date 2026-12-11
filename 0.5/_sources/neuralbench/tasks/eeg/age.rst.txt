Age regression
==============

.. neuralbench-task:: eeg age

Description
~~~~~~~~~~~

Brain age prediction is the task of estimating a person's age from their brain signals [#Engemann2022]_. It is typically studied in the context of neurological and psychiatric disorders, where deviations from typical brain aging patterns can serve as biomarkers for disease diagnosis and progression monitoring.

Dataset notes
~~~~~~~~~~~~~

* ``Getzmann2024Resting`` (Dortmund Vital Study, OpenNeuro ds005385) [#Getzmann2024]_ contains 64-channel resting-state EEG from 608 adults aged 20-70. Each session has four 3-min recordings: eyes closed then eyes open, before and after a 2-h cognitive test battery. All four are used.

References
~~~~~~~~~~

.. [#Engemann2022] Engemann, Denis A., et al. "A reusable benchmark of brain-age prediction from
    M/EEG resting-state signals." Neuroimage 262 (2022): 119521.
.. [#Getzmann2024] Getzmann, Stephan, et al. "Resting-state EEG data before and after cognitive activity across the adult lifespan and a 5-year follow-up." Scientific Data 11.1 (2024): 988.
