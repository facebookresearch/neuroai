.. raw:: html

   <p class="landing-logo-hero"><img class="only-light" src="../_static/logos/neuralreport-on-light.svg" alt="neuralreport"><img class="only-dark" src="../_static/logos/neuralreport-on-dark.svg" alt="neuralreport"></p>

NeuralReport
============

NeuralReport checks data quality and event alignment and evaluates basic linear
encoding and decoding of stimuli. It produces interactive HTML and a
machine-readable summary. These checks are not a replication of a study.

Quick install
-------------

NeuralReport is a source preview: it is not on PyPI. From ``neuralreport-repo/``
in a clone of the repository, in a Python 3.12+ environment:

.. code-block:: bash

   python -m pip install -r requirements-source.txt .

See :doc:`Installation <install>` for the details.

Quickstart
----------

With study data already available locally, generate and serve a report:

.. code-block:: bash

   neuralreport validate Grootswagers2022Human --study-folder /path/to/studies --output-dir ./reports --tier light --cluster local
   neuralreport serve --output-dir ./reports

Open the local address that ``serve`` prints.

.. grid:: 1 2 3 3
   :gutter: 2

   .. grid-item-card:: :fas:`play` Using NeuralReport
      :link: usage
      :link-type: doc
      :class-card: sd-shadow-sm

      Environment variables, the ``validate`` and ``serve`` commands, the
      Python API, the report and its exports.

   .. grid-item-card:: :fas:`route` Auto-routing
      :link: auto-routing
      :link-type: doc
      :class-card: sd-shadow-sm

      How a study's events become a runnable validation config, with no hand
      authoring.

   .. grid-item-card:: :fas:`layer-group` Cached multi-task reports
      :link: multitask-reports
      :link-type: doc
      :class-card: sd-shadow-sm

      The tabbed study report built from a study's individual task reports.

   .. grid-item-card:: :fas:`sitemap` Architecture
      :link: architecture
      :link-type: doc
      :class-card: sd-shadow-sm

      The validation pipeline, module responsibilities, and the cache and report
      contracts.

   .. grid-item-card:: :fas:`code-branch` Contributing
      :link: contributing
      :link-type: doc
      :class-card: sd-shadow-sm

      Set up a development checkout and verify a change.

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: NeuralReport

   Installation <install>
   Using NeuralReport <usage>
   Auto-routing <auto-routing>
   Cached multi-task reports <multitask-reports>

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Reference

   Architecture <architecture>
   Contributing <contributing>
