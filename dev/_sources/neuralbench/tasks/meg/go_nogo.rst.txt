Go / no-go classification
=========================

.. neuralbench-task:: meg go_nogo

Description
~~~~~~~~~~~

Participants pressed a button for go shapes and withheld it for the same shapes overlaid with an X [#Nugent2022]_. The task predicts go versus no-go from the MEG up to 200 ms after the shape. It measures cue discrimination, **not response inhibition**: the N2 / P3 that index inhibition [#Falkenstein1999]_ peak after the window.

Controls
~~~~~~~~

* Within the window the classes differ in the X overlay and in early response preparation. False alarms, which would separate the two, are too few.

References
~~~~~~~~~~

.. [#Falkenstein1999] Falkenstein, Michael, Joachim Hoormann, and Jörg Hohnsbein. "ERP components in Go/Nogo tasks and their relation to inhibition." Acta Psychologica 101.2-3 (1999): 267-291. https://doi.org/10.1016/S0001-6918(99)00008-6
.. [#Nugent2022] Nugent, Allison C., et al. "The NIMH intramural healthy volunteer dataset: A comprehensive MEG, MRI, and behavioral resource." Scientific Data 9 (2022): 518. https://doi.org/10.1038/s41597-022-01623-9
