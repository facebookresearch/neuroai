Mental imagery classification
=============================

.. neuralbench-task:: meg mental_imagery

Description
~~~~~~~~~~~

This task consists in decoding which of four mental-imagery classes a participant was rehearsing: both-hand movement, both-feet movement, word generation, or mental subtraction [#Rathee2021]_. Two motor and two cognitive classes probe distinct sensorimotor- and cognitive-network signatures, which is what makes the 4-way problem more than a lateralization contrast. It is the MEG counterpart of :doc:`../eeg/mental_imagery`.

Dataset notes
~~~~~~~~~~~~~

* The dataset encodes its stimulus channel inconsistently across subjects; the Study class harmonizes the codes.

References
~~~~~~~~~~

.. [#Rathee2021] Rathee, Dheeraj, Haider Raza, Sujit Roy, and Girijesh Prasad. "A magnetoencephalography dataset for motor and cognitive imagery-based brain-computer interface." Scientific Data 8.1 (2021): 120. https://doi.org/10.1038/s41597-021-00899-7
