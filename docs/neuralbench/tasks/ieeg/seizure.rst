Seizure detection
=================

.. neuralbench-task:: ieeg seizure

Description
~~~~~~~~~~~

Recordings of people with drug-resistant epilepsy, made during their presurgical evaluation, were harmonized across eight centers [#Duan2026]_. The task uses the seizure recordings of its exploratory ictal period identification, all from the Hospital of the University of Pennsylvania: each holds the two minutes before a seizure, the seizure and about a minute after it, with the seizure's onset and offset marked by clinicians [#Bernabei2023]_. The task classifies whether a window overlaps the seizure.

Dataset notes
~~~~~~~~~~~~~

* Omni-iEEG labels whole recordings: its seizure recordings all come from one center and the other centers contribute only recordings between seizures, so recording-level labels can be read off the center or a recording's statistics. Labeling windows within each seizure recording leaves both classes in every recording.
* The onset and offset markers are those of OpenNeuro ds004100, whose clips are Omni-iEEG's (the same samples, re-referenced bipolar).

References
~~~~~~~~~~

.. [#Duan2026] Duan, Chenda, et al. "Omni-iEEG: A Large-Scale, Comprehensive iEEG Dataset and Benchmark for Epilepsy Research." International Conference on Learning Representations (2026).
.. [#Bernabei2023] Bernabei, John M., et al. "Quantitative approaches to guide epilepsy surgery from intracranial EEG." Brain 146.6 (2023): 2248-2258.
