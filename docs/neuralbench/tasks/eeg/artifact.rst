Artifact classification
=======================

.. neuralbench-task:: eeg artifact

Description
~~~~~~~~~~~

The goal of the artifact classification task is to predict which of the following five artifact types each window contains [#Hamid2020]_:

* eye movement ("eyem")
* chewing ("chew")
* shivers ("shiv")
* muscle artifact ("musc")
* electrode-related artifacts, i.e. electrode pop, electrostatic, or lead artifact ("elec")

Of note, the seizure annotations available in this dataset are not used in this task.

References
~~~~~~~~~~

.. [#Hamid2020] Hamid, Ahmed, et al. "The Temple University Artifact Corpus: An annotated corpus of EEG artifacts." 2020 IEEE Signal Processing in Medicine and Biology Symposium (SPMB). IEEE, 2020.
