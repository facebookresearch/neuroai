.. raw:: html

   <p class="landing-logo-hero"><img class="only-light" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-light.svg" alt=""><img class="only-dark" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-dark.svg" alt=""></p>

NeuralFetch
===========

NeuralFetch connects to **17 public repositories** through a pluggable backend
system and returns the same tidy events DataFrame regardless of the source.

.. raw:: html

   <div class="hub-diagram">
     <div class="hub-sources">
       <span class="hub-source"><i class="fas fa-database"></i> DANDI</span>
       <span class="hub-source"><i class="fas fa-code-branch"></i> DataLad</span>
       <span class="hub-source"><i class="fas fa-server"></i> Dataverse</span>
       <span class="hub-source"><i class="fas fa-university"></i> Donders</span>
       <span class="hub-source"><i class="fas fa-leaf"></i> Dryad</span>
       <span class="hub-source"><i class="fas fa-wave-square"></i> EEGDash</span>
       <span class="hub-source"><i class="fas fa-chart-bar"></i> Figshare</span>
       <span class="hub-source"><i class="fas fa-code-merge"></i> GIN</span>
       <span class="hub-source"><i class="fas fa-globe"></i> Globus</span>
       <span class="hub-source"><i class="fas fa-robot"></i> HuggingFace</span>
       <span class="hub-source"><i class="fas fa-magnet"></i> NEMAR</span>
       <span class="hub-source"><i class="fas fa-brain"></i> OpenNeuro</span>
       <span class="hub-source"><i class="fas fa-flask"></i> OSF</span>
       <span class="hub-source"><i class="fas fa-heartbeat"></i> PhysioNet</span>
       <span class="hub-source"><i class="fas fa-cloud"></i> S3</span>
       <span class="hub-source"><i class="fas fa-key"></i> Synapse</span>
       <span class="hub-source"><i class="fas fa-archive"></i> Zenodo</span>
     </div>
     <div class="hub-arrows">↓ ↓ ↓ ↓ ↓</div>
     <div class="hub-center"><img class="only-light hub-logo" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-light.svg" alt="NeuralFetch"><img class="only-dark hub-logo" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuralfetch-on-dark.svg" alt="NeuralFetch"></div>
     <div class="hub-arrow-down">↓</div>
     <div class="hub-output">
       <i class="fas fa-table"></i>
       NeuralSet <code>Events DataFrame</code>
     </div>
   </div>

----

Quick install
-------------

.. code-block:: bash

   pip install neuralfetch

See :doc:`Installation <install>` for the full breakdown.

Quickstart
----------

Installing NeuralFetch automatically registers all curated studies in
NeuralSet's catalog — no extra imports needed. Downloading needs the
repositories' clients, which the ``quickstart`` extra installs:

.. code-block:: bash

   pip install 'neuralfetch[quickstart]'

.. code-block:: python

   import neuralset as ns

   # MEG + speech, one subject, from OpenNeuro
   study = ns.Study(name="Bel2026PetitListenSample", path="data")
   study.download()
   events = study.run()
   events[["type", "start", "duration", "text"]].head()

.. code-block:: text

          type   start    duration                 text
   0       Meg  42.000  617.000000                  NaN
   1     Audio  43.907  613.517279                  NaN
   2  Sentence  47.195    8.747000  lorsque j avais ...
   3      Text  47.195  607.959000  Lorsque j'avais ...
   4      Word  47.195    0.370000              lorsque

----

Explore Available Studies
-------------------------

Browse the studies that declare ``StudyInfo`` metadata, filter by event
type, and click any study for a ready-to-paste snippet and source link.

.. raw:: html
   :file: _explore_studies.html

----

Tutorials
---------

Each tutorial walks through one building block of the NeuralFetch pipeline.

.. raw:: html

   <div class="pipeline-vertical">

     <div class="pipeline-vcard">
       <div class="pipeline-vcard-icon"><i class="fas fa-search"></i></div>
       <div class="pipeline-vcard-body">
         <div class="pipeline-vcard-title">Fetch a curated study</div>
         <div class="pipeline-vcard-desc">Browse the catalog, download a sample dataset, and preview the events DataFrame.</div>
         <div class="pipeline-sub-links">
           <a class="pipeline-sub-link pipeline-accordion-toggle" href="#" data-target="acc-nh-fetch">Snippet</a>
           <a class="pipeline-sub-link" href="auto_examples/01_plot_fetch_first_study.html">Tutorial</a>
         </div>
         <div class="pipeline-accordion-panel" id="acc-nh-fetch">
           <pre><code>study = ns.Study(name="Grootswagers2022HumanSample",&#10;                    path="./data")&#10;study.download()&#10;events = study.run()&#10;print(events[["type","start","duration"]].head())</code></pre>
           <div class="accordion-footer"><a href="auto_examples/01_plot_fetch_first_study.html">Open full tutorial &#x2192;</a></div>
         </div>
       </div>
     </div>

     <div class="pipeline-varrow">&#x2193;</div>

     <div class="pipeline-vcard">
       <div class="pipeline-vcard-icon"><i class="fas fa-plus-circle"></i></div>
       <div class="pipeline-vcard-body">
         <div class="pipeline-vcard-title">Create or share a study</div>
         <div class="pipeline-vcard-desc">Wrap any local or remote dataset as a Study subclass and register it in the catalog.</div>
         <div class="pipeline-sub-links">
           <a class="pipeline-sub-link pipeline-accordion-toggle" href="#" data-target="acc-nh-extend">Snippet</a>
           <a class="pipeline-sub-link" href="auto_examples/03_create_new_study.html">Tutorial</a>
         </div>
         <div class="pipeline-accordion-panel" id="acc-nh-extend">
           <pre><code>class MyStudy(studies.Study):
    def iter_timelines(self):
        yield {"subject": "sub-01"}
    def _load_timeline_events(self, tl):
        return pd.DataFrame([...])</code></pre>
           <div class="accordion-footer"><a href="auto_examples/03_create_new_study.html">Open full tutorial &#x2192;</a></div>
         </div>
       </div>
     </div>

   </div>

.. raw:: html

   <div class="page-nav">
     <a href="install.html" class="page-nav-btn page-nav-btn--outline">Installation &rarr;</a>
     <a href="auto_examples/index.html" class="page-nav-btn">Start Tutorials &rarr;</a>
   </div>

----

Citation
--------

If you use NeuralFetch in your research, please cite the
`NeuralSet paper <https://arxiv.org/abs/2605.03169>`_:

.. code-block:: bibtex

   @article{king2026neuralset,
     title   = {NeuralSet: A High-Performing Python Package for Neuro-AI},
     author  = {King, Jean-R{\'e}mi and Bel, Corentin and Evanson, Linnea
                and Gadonneix, Julien and Houhamdi, Sophia and L{\'e}vy, Jarod
                and Raugel, Josephine and Santos Revilla, Andrea
                and Zhang, Mingfang and Bonnaire, Julie and Caucheteux, Charlotte
                and D{\'e}fossez, Alexandre and Desbordes, Th{\'e}o
                and Diego-Sim{\'o}n, Pablo and Khanna, Shubh and Millet, Juliette
                and Orhan, Pierre and Panchavati, Saarang and Ratouchniak, Antoine
                and Thual, Alexis and Brooks, Teon L. and Begany, Katelyn
                and Benchetrit, Yohann and Careil, Marl{\`e}ne and Banville, Hubert
                and d'Ascoli, St{\'e}phane and Dahan, Simon and Rapin, J{\'e}r{\'e}my},
     year    = {2026},
     journal = {arXiv preprint arXiv:2605.03169},
     url     = {https://arxiv.org/abs/2605.03169},
   }

.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: NeuralFetch

   Installation <install>
   Tutorials <auto_examples/index>
   Sample Datasets <samples>

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Reference

   API Reference <reference/reference>
   Contributing <contributing>
