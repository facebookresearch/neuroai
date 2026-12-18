Typing decoding
===============

.. neuralbench-task:: meg typing

Description
~~~~~~~~~~~

The typing decoding task involves decoding the characters that were typed on a computer keyboard while MEG was recorded [#Levy2026]_. Participants typed back sentences that had been shown on a screen.

Dataset notes
~~~~~~~~~~~~~

* Keystrokes come a median 128 ms apart, so 99.5% of windows also hold other keystrokes, and the previous and next keys decode from a window about as well as its own key (linear decoder: 6.6% and 6.9% vs 6.8% balanced accuracy, chance 3.4%). The EOG and ECG decode neither the key nor the hand (chance).

References
~~~~~~~~~~

.. [#Levy2026] Lévy, Jarod, et al. "Noninvasive decoding of typed sentences from human brain activity." Nature Neuroscience (2026).
