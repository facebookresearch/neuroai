Mental workload classification
==============================

.. neuralbench-task:: fnirs mental_workload

Description
~~~~~~~~~~~

Children, younger and older adults solved addition and subtraction problems in random order under a fronto-parietal fNIRS montage [#Artemenko2026]_, and the task classifies whether a problem needs a carry or a borrow. Carrying and borrowing make a problem harder, which the authors attribute to a higher working-memory load [#Artemenko2026]_: problems end with the answer, and those with a carry or borrow last 1.5 s longer (median over participants; longer in 147 of the 148).

Controls
~~~~~~~~

* Artemenko2026No: each participant gets the problems in a different random order, and the 10 s before each problem, labeled with it, stay at chance (a mean / slope logistic regression, 0.50, against 0.57 on the task's window).

Dataset notes
~~~~~~~~~~~~~

* Artemenko2026No: the test set has 30 participants: 8 children, 8 younger and 14 older adults (40, 58 and 50 in the release).

References
~~~~~~~~~~

.. [#Artemenko2026] Artemenko, Christina, and Mine Avcil. "No developmental fronto-parietal shift in brain activation during mental arithmetic across the lifespan: A registered report." PLOS One (2026). https://doi.org/10.1371/journal.pone.0353139
