.. _run_benchmark:

Running the benchmark
=====================

The commands below use EEG; replace ``eeg`` with ``meg``, ``ieeg``, ``fmri`` or
``fnirs`` for another benchmark. The Extended suite ships in full for EEG only;
on the other devices, ``extended`` runs the datasets that ship
(:ref:`benchmark-suites`).

Steps
-----

.. code-block:: bash

   neuralbench eeg all --download   # 1. Datasets, to DATA_DIR
   neuralbench eeg all --prepare    # 2. Preprocessing and target caches, to CACHE_DIR
   neuralbench eeg all              # 3. Every task, three seeds each

Steps 2 and 3 run on SLURM when it is available, or locally
(:ref:`execution backend <execution-backend>`). Each training job trains,
selects its checkpoint on the validation split and scores the test split.
With several tasks or datasets, ``--download`` skips those that need a manual
step, with a warning, until that step is done (:ref:`manual-download-datasets`).

Tasks, datasets and suites
--------------------------

.. code-block:: bash

   neuralbench eeg all                                     # NeuralBench-EEG
   neuralbench eeg extended                                # NeuralBench-EEG-Extended
   neuralbench eeg lite                                    # NeuralBench-EEG-Lite
   neuralbench eeg p3 --dataset all                        # one task, every dataset
   neuralbench eeg image:gifford2022,xu2025alljoined n170  # datasets per task
   neuralbench fmri all --space all                        # fMRI: every data space

``--dataset`` applies to every task of the command; ``task:dataset,...``
(study names, file stems or ``all``) gives one task its own. Each task page
lists its datasets and the :doc:`benchmark overview <benchmark>` the suites.
A dataset whose loader is not released yet (no installed package defines its
study) is skipped with a warning; a command left with nothing else to run stops
with an error naming it.

Models
------

.. code-block:: bash

   neuralbench eeg all -m reve labram     # by name
   neuralbench eeg all -m all_classic     # the device's task-specific models
   neuralbench eeg all -m all_fm          # the device's foundation models
   neuralbench eeg all -m all_baseline    # Chance, Dummy and handcrafted pipelines
   neuralbench eeg all -m all             # all of the above

The default model is EEGNet. The :doc:`model pages <models/models>` list the
models of each device. Foundation models use the headline adaptation preset
unless ``-w`` names others (:ref:`adaptation`):

.. code-block:: bash

   neuralbench eeg all -m all_fm -w main  # the four presets of the paper

Cross-validation
----------------

``--cv`` replaces a task's fixed split with the folds of a cross-validation
scheme, one run per fold:

.. code-block:: bash

   neuralbench eeg motor_imagery --cv cross_subject

- ``cross_subject``: leave one subject out; one fold per subject.
- ``cross_session``: within each subject, leave one session out; one fold per
  (subject, held-out session), subjects with a single session are skipped.
- ``within_session``: stratified 5-fold of the trials of each (subject, session).

The last two train and test each fold on a single subject.  The schemes give
the folds of `MOABB <https://moabb.neurotechx.com/docs/>`_'s splitters, so
scores compare with the MOABB literature; they are presets of
:class:`~neuralset.events.transforms.CrossValidationSplit`, which a task config
can also use directly.  The folds are counted on each dataset's events when the
configs are built, so ``--dataset all`` gives each dataset its own folds.  Each
fold runs once, with the first seed of the grid, so tables report mean ± std
across folds.  Validation takes the task split's share of the data
(``valid_split_ratio``, or 20% if the task's split is predefined), drawn from the
training subjects (sessions, trials); the test fold is held out whole.  Tasks that
rewrite their split in later steps, such as held-out music pieces, raise an error:
the folds would not hold those out.

Results
-------

.. code-block:: bash

   neuralbench eeg all -m all --dataset all --plot-cached

``--plot-cached`` retrains nothing: it collects the stored test metrics into
figures and tables under ``SAVE_DIR/outputs/eeg/`` (:doc:`summary_figures`).
Weights & Biases logging is optional (:doc:`install`).

.. _release-bundle:

Scoring a new model on the leaderboard
--------------------------------------

Each release ships a bundle with the runs and splits of its leaderboards (its
download link comes with the release):

- ``results/<device>/<suite>/<preset>.csv``: every run of the suite (all
  models and seeds, one file per adaptation preset), in the format of
  ``core_results_long.csv``;
- ``results/<device>/<suite>/floors.json``: the Dummy score and the ceiling of
  each item, the 0 and 1 of its normalized score (:ref:`scores`);
- ``splits/<device>/<task>/<dataset>/``: the recordings (``recordings.csv``),
  held-out stimuli (``stimuli.csv``) and, where a recording is split, the
  events (``triggers.csv.gz``) of train, validation and test;
- ``manifest.json``: for each item, the folder of its files, its split steps,
  the counts per split and the SHA-256 of each file (decompressed, for
  ``triggers.csv.gz``).

Run the new model on the suite, collect it with ``--plot-cached``, and score
its rows with the published ones, or alone on the published floors:

.. code-block:: python

   import json

   import pandas as pd

   from neuralbench.plots.category_summary import compute_category_scores

   published = pd.read_csv("bundle/results/eeg/core/lpft_no-agg_attentive.csv")
   with open("bundle/results/eeg/core/floors.json") as f:
       floors = json.load(f)
   mine = pd.read_csv("SAVE_DIR/outputs/eeg/core/lpft_no-agg_attentive/core_results_long.csv")
   mine = mine[mine.model_name == "MyModel"]  # not your own Dummy runs

   board = compute_category_scores(pd.concat([published, mine]))
   alone = compute_category_scores(mine, bounds=floors)

The new model gets the same scores in both; ``board`` also holds the published
models. To check that an install builds the published splits, recompute a
task's splits from its study events (the dataset must be downloaded; no signal
is extracted) and compare them with the bundle, from a clone of the
repository:

.. code-block:: bash

   python neuralbench-repo/neuralbench/scripts/release_bundle.py check bundle eeg n170

It prints ``OK`` for each file that matches, else the rows that differ. The
same script builds the bundle from a collect (its docstring has the commands).

Compute
-------

Each training job requests one GPU and 64 GB of CPU RAM
(``defaults/config.yaml``). Measured on the NeuralBench grids of December
2026 (NeuralBench suites, three seeds, one adaptation preset):

.. include:: compute_table.rst.inc

Disk sizes are those of the study folders, derivatives included (several
fMRIPrep spaces on fMRI, where HCP-YA alone takes 65 TB); the cache holds the
recordings as each model's preprocessing leaves them (``CACHE_DIR``). GPU-hours
are the training time of one model's runs, from the fastest to the slowest model
of each family; the peak GPU memory is the largest of any run. The largest
foundation models need an 80 GB GPU; models that train in bf16, such as
:doc:`REVE <models/reve>`, need an Ampere or newer GPU. Every ``--plot-cached``
writes the training time and peak memory of each experiment to
``SAVE_DIR/outputs/<device>/other/computational_stats.json``.

.. _manual-download-datasets:

Datasets requiring manual download
----------------------------------

``--download`` fetches most datasets. The ones below need a one-time step
first: an account, a license to accept, an application, or files that the
authors share on request. The docstring of each study class gives the details.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Tasks
     - Dataset
     - Step
   * - ``eeg pathology``, ``eeg artifact``, ``eeg clinical_event``
     - TUH EEG Corpus (``Lopez2017Tuab``, ``Hamid2020Tuar``,
       ``Harati2015Tuev``)
     - Request access from `Temple University NEDC
       <https://isip.piconepress.com/projects/nedc/html/tuh_eeg/>`__, then
       place each corpus's ``edf/`` folder under ``DATA_DIR/<study>/``
       (e.g. ``DATA_DIR/Lopez2017Tuab/edf/``).
   * - ``eeg image`` (``gifford2022``), ``meg image``
       (``hebart2023thingsmeg``), ``fmri image`` (``Hebart2023ThingsBold``)
     - THINGS images
     - Accept the license at https://osf.io/jum2f/files/52wrx and export the
       password of ``password_images.txt`` as ``NEURALFETCH_THINGS_PASSWORD``.
   * - ``eeg image`` (``xu2025alljoined``)
     - ``Xu2025Alljoined``
     - Accept the dataset's license and export ``ALLJOINED_ACCEPT_LICENCE=1``.
   * - ``eeg emotion``
     - FACED (``Chen2023Large``, on Synapse)
     - Create a `Synapse <https://www.synapse.org/>`__ account, accept its
       data-use terms and export a personal access token (View and Download
       scopes) as ``NEURALFETCH_SYNAPSE_TOKEN``.
   * - ``eeg video``
     - BOLD Moments stimuli (``Gifford2026Large``)
     - Accept the `terms of use
       <https://boldmomentsdataset.csail.mit.edu/stimuli_metadata/stimuli_access.txt>`__
       and unzip the stimulus zip with its password where the study's
       ``download`` error says.
   * - MOABB datasets with a license, e.g. ``eeg mental_arithmetic``
       (``Shin2017OpenB``)
     - MOABB
     - Accept the dataset's license and export ``MOABB_ACCEPT_LICENCE=1``.
   * - ``eeg speech``
     - ``Brennan2019Hierarchical`` (Deep Blue Data, through Globus)
     - Register a `Globus service account
       <https://app.globus.org/settings/developers>`__ and export
       ``NEURALFETCH_GLOBUS_CLIENT_ID`` and ``NEURALFETCH_GLOBUS_CLIENT_SECRET``.
   * - ``meg sex``
     - ``Schoffelen2019TwoRest`` (Donders Repository)
     - Create a Donders Repository account, accept the data-use agreement and
       download the files yourself: the study's ``download`` error lists them and their folder layout.
   * - ``meg`` tasks on HCP-MEG
     - ``LarsonPrior2013Adding*``
     - Accept the HCP data-use terms on ConnectomeDB and download the files
       yourself: the study's ``download`` error lists them and their folder layout.
   * - ``ieeg image``
     - ``Woolnough2022Dataset`` (DABI)
     - Create a DABI account, sign the data usage agreement and unpack the
       archive where the study class says.
   * - ``ieeg video``, ``ieeg high_freq_oscillation``
     - ``Keles2024Multimodal``, ``Duan2026OmniIeegHfo``
     - Stimuli or annotations that no deposit ships: obtain them from the
       authors and place them where the study class says.
   * - ``fmri image``, ``fmri visual_category``
     - NSD (``Allen2022MassiveRaw``)
     - Accept the `NSD terms
       <https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions>`__,
       submit the data access form, install the AWS CLI and export
       ``NSD_ACCEPT_LICENCE=1``.
   * - ``fmri`` tasks on HCP-YA
     - ``VanEssen2012HumanRest``, ``VanEssen2012HumanTask``
     - Accept the HCP data-use terms on ConnectomeDB and download the files
       yourself: the study's ``download`` error lists them and their folder layout.
   * - ``fmri dementia_diagnosis``
     - ADNI (``Jack2008Alzheimers``)
     - Apply for access to the `LONI archive <https://adni.loni.usc.edu/>`__,
       download the data by hand and preprocess it as the study class says.
   * - ``fnirs mental_arithmetic``
     - ``Shin2017OpenFnirs``
     - Accept the license and export ``SHIN2017_ACCEPT_LICENCE=1``.
   * - ``ecg age``, ``ecg sex``
     - TDBRAIN (``VanDijk2022Two``)
     - Log in at https://brainclinics.com/resources with ORCID, accept the
       data use agreement and unpack the archive where the study class says.
   * - ``meg speech``, ``meg word``, ``meg sentence``
     - A dataset not named here (review pending)
     - An account and a data-use agreement: the study class gives the step.
