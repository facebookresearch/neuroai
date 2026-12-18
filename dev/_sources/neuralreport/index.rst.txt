.. raw:: html

   <p class="landing-logo-hero"><img class="only-light" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralreport-on-light.svg" alt=""><img class="only-dark" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralreport-on-dark.svg" alt=""></p>

NeuralReport
============

NeuralReport checks data quality and event alignment and evaluates basic linear
encoding and decoding of stimuli. It produces interactive HTML and a
machine-readable summary. These checks are not a replication of a study.

Quick install
-------------

NeuralReport is a source preview: it is not on PyPI. From ``neuralreport-repo/``
in a clone of the repository, in a fresh Python 3.12+ Linux environment:

.. code-block:: bash

   python -m pip install -r requirements-source.txt .

See :doc:`Installation <install>` for the details.

Quickstart
----------

Validate ``Fake2025Meg``, a test study built on the MNE sample data (downloaded
on first run), and serve its report:

.. code-block:: bash

   neuralreport validate Fake2025Meg --study-folder data --output-dir reports
   neuralreport serve --output-dir reports

Open the local address that ``serve`` prints.

----

What a report shows
-------------------

One HTML page per study: an automated verdict, the recordings and events, the
evoked responses, and basic linear decoding and encoding of the stimuli.
Example on the synthetic ``Fake2025Meg`` study:

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Events
      :img-top: ../_static/neuralreport/events.webp

      Every recording, stimulus and annotation on one timeline, per participant.

   .. grid-item-card:: Evoked responses
      :img-top: ../_static/neuralreport/evoked.webp

      Sensor responses locked to the stimulus, averaged over participants.

   .. grid-item-card:: Decoding
      :img-top: ../_static/neuralreport/decoding.webp

      Stimulus features predicted from the brain signal over time, per
      participant and on average.

   .. grid-item-card:: Encoding
      :img-top: ../_static/neuralreport/encoding.webp

      The brain signal predicted from the stimulus features, on the sensors.

----

How it works
------------

.. raw:: html

   <div class="pipeline-vertical">
     <div class="pipeline-vcard">
       <div class="pipeline-vcard-icon"><i class="fas fa-route"></i></div>
       <div class="pipeline-vcard-body">
         <div class="pipeline-vcard-title">Auto-routing</div>
         <div class="pipeline-vcard-desc">A study's events become a runnable validation config, without hand authoring.</div>
         <div class="pipeline-sub-links"><a class="pipeline-sub-link" href="auto-routing.html">Guide</a></div>
       </div>
     </div>
     <div class="pipeline-varrow">&#x2193;</div>
     <div class="pipeline-vcard">
       <div class="pipeline-vcard-icon"><i class="fas fa-stethoscope"></i></div>
       <div class="pipeline-vcard-body">
         <div class="pipeline-vcard-title">Validation</div>
         <div class="pipeline-vcard-desc">Data quality, event alignment, and linear decoding and encoding of the stimuli.</div>
         <div class="pipeline-sub-links"><a class="pipeline-sub-link" href="usage.html">Guide</a></div>
       </div>
     </div>
     <div class="pipeline-varrow">&#x2193;</div>
     <div class="pipeline-vcard">
       <div class="pipeline-vcard-icon"><i class="fas fa-file-lines"></i></div>
       <div class="pipeline-vcard-body">
         <div class="pipeline-vcard-title">Report</div>
         <div class="pipeline-vcard-desc">Interactive HTML and a machine-readable verdict; one tabbed report across all of a study's event types.</div>
         <div class="pipeline-sub-links"><a class="pipeline-sub-link" href="usage.html#what-s-in-a-report">Guide</a><a class="pipeline-sub-link" href="multitask-reports.html">Multi-task</a></div>
       </div>
     </div>
   </div>

See also the :doc:`architecture <architecture>` and how to
:doc:`contribute <contributing>`.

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
