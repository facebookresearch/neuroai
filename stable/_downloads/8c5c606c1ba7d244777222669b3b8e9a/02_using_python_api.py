"""
Using the Python API
=====================

:func:`~neuralbench.run_benchmark` launches the same experiments as the
:doc:`CLI </neuralbench/auto_examples/quickstart/01_run_first_task>` -- same
YAML configs, same selections, same cache -- from a script or notebook.  Reach
for it when a benchmark run is one step of a larger workflow you are scripting.

Two things it is not.  It takes a model *name*, so a model of your own goes
through :doc:`evaluate_model
</neuralbench/auto_examples/quickstart/03_evaluate_your_own_model>` instead.
And it launches runs rather than collecting them, which the :doc:`results
tutorial </neuralbench/auto_examples/guides/01_visualize_results>` covers.
"""

# %%
# Available tasks and models
# --------------------------
#
# The lists the CLI discovers are module-level constants of
# ``neuralbench.registry``:
#
# .. code-block:: python
#
#    from neuralbench import registry
#
#    print("Devices:", registry.ALL_DEVICES)
#    print("EEG tasks:", ", ".join(registry.TASKS["eeg"]))
#    print("Models:", ", ".join(registry.ALL_MODELS))
#
# See the :doc:`task index </neuralbench/tasks/tasks>` and
# :doc:`model index </neuralbench/models/models>` for the full lists.

# %%
# Running a single task
# ---------------------
#
# The minimal call needs only a **device** and a **task**.  Pass
# ``debug=True`` to run locally with a reduced config (2 epochs,
# 5 batches), for development.
#
# .. code-block:: python
#
#    from neuralbench import run_benchmark
#
#    run_benchmark(
#        device="eeg",
#        task="audiovisual_stimulus",
#        debug=True,
#    )
#

# %%
# What comes back
# ---------------
#
# Nothing, in every mode but one: the call launches experiments and returns an
# empty list, the results being written to the results folder under each
# experiment's UID.  Two ways to get them in hand:
#
# - ``plot_cached=True`` returns the cached results it plotted, and runs
#   nothing.  This is the CLI's ``--plot-cached``.  Debug runs are not
#   collected: after the debug run above, it returns an empty list.
# - ``BenchmarkAggregator`` collects them directly, which is what the
#   :doc:`results tutorial
#   </neuralbench/auto_examples/guides/01_visualize_results>` uses for
#   comparison plots and tables.
#
# .. code-block:: python
#
#    results = run_benchmark(
#        device="eeg",
#        task="audiovisual_stimulus",
#        plot_cached=True,
#    )
#
# :func:`~neuralbench.evaluate_model` is the entry point that returns results
# from the runs it launched, as a frame.
#

# %%
# Specifying a model
# ------------------
#
# Override the default model (EEGNet) with the ``model`` parameter.
# Any name from ``ALL_MODELS`` works, as well as the group aliases
# ``"all_classic"`` and ``"all_fm"``.
#
# .. code-block:: python
#
#    results = run_benchmark(
#        device="eeg",
#        task="audiovisual_stimulus",
#        model="deep4net",
#        debug=True,
#    )
#

# %%
# Multiple tasks and models
# -------------------------
#
# Pass lists to sweep over several tasks and/or models.  Each
# combination produces a separate experiment.  Download each task's data
# first (``download=True``, the CLI's ``--download``).
#
# .. code-block:: python
#
#    run_benchmark(
#        device="eeg",
#        task=["audiovisual_stimulus", "sex"],
#        model=["eegnet", "deep4net"],
#        debug=True,
#    )
#

# %%
# Seeds and grids
# ---------------
#
# Every run sweeps the seeds of ``defaults/grid.yaml`` (``[33, 34, 35]``), one
# experiment per seed.  ``grid=True`` adds the task's own ``grid.yaml`` on top,
# when it has one (only the unvalidated ``ieeg _neuroprobe`` does):
#
# .. code-block:: python
#
#    run_benchmark(
#        device="eeg",
#        task="audiovisual_stimulus",
#        model="reve",
#        grid=True,
#    )
#

# %%
# Comparison with the CLI
# -----------------------
#
# Every ``run_benchmark()`` call has an equivalent CLI invocation:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 50 50
#
#    * - Python
#      - CLI
#    * - ``run_benchmark(device="eeg", task="audiovisual_stimulus", debug=True)``
#      - ``neuralbench eeg audiovisual_stimulus -d``
#    * - ``run_benchmark(device="eeg", task="all", model="all_classic")``
#      - ``neuralbench eeg all -m all_classic``
#    * - ``run_benchmark(device="eeg", task="sex", model="reve", grid=True)``
#      - ``neuralbench eeg sex -m reve -g``
