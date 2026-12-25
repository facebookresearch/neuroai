Visual hemifield classification
===============================

.. neuralbench-task:: fnirs visual_hemifield

Description
~~~~~~~~~~~

Participants fixated a central cross while a wedge checkerboard flickered in the lower-left or lower-right quadrant of the screen [#Fogarty2025]_. The task classifies which side was stimulated. Within participants, template matching tells six localizer conditions apart, these two among them, at 76.4% [#Fogarty2025]_.

Controls
~~~~~~~~

* Each run follows a pseudorandom order mostly shared across participants, and 55% of trials switch side. Mean / slope scores as well on trials that repeat the side as on those that switch.
* The 10 s before each block, labeled with the coming block, stay near chance for every model, while most models score well above chance on the blocks.

Dataset notes
~~~~~~~~~~~~~

* Fogarty2025Functional: the test set has 2 participants; per-task scores at this size are noisy.
* Fogarty2025Functional: the occipital region of interest was chosen from the probe geometry alone, but adopted after the whole-band run had left most networks near chance.

References
~~~~~~~~~~

.. [#Fogarty2025] Fogarty, Morgan, et al. "Functional brain mapping using whole-head very high-density diffuse optical tomography." Imaging Neuroscience 3 (2025): IMAG.a.54.
