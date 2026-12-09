<Task title, e.g. Word decoding>
================================

..
   The directive renders every fact the config or the Study class holds: name,
   category, dataset, objective, target, metric, split, window, suites, the
   usage commands, the other datasets and the config itself. Do not restate any
   of them, nor other choices the config makes (preprocessing, split details):
   they change between versions and a copy drifts. The reason for a choice goes
   in a comment next to it in config.yaml, which the page shows.

   References are labeled footnotes, local to the page: ``[#Key]_`` and
   ``.. [#Key]``.

.. neuralbench-task:: <device> <task>

Description
~~~~~~~~~~~

<What participants did and what the task decodes, in two to four sentences, with
the reference of the paradigm [#Key]_.>

Controls
~~~~~~~~

<Optional: what a reader needs to interpret the scores and the config cannot
say: confounds and brain-free references with their numbers, why the headline
metric departs from its loss's default.>

Dataset notes
~~~~~~~~~~~~~

<Optional: facts about the data that neither the Study class nor the config
states.>

References
~~~~~~~~~~

.. [#Key] <reference>
