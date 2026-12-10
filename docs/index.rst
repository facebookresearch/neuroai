.. meta::
   :description: Brain & AI research at Meta FAIR: AI models that predict and decode human brain activity, for science and medicine.
   :property=og:title: Brain: AI models for neuroscience at Meta
   :property=og:description: AI models that predict and decode human brain activity, for science and medicine.

.. toctree::
   :hidden:

   neuralset/index
   neuralfetch/index
   neuraltrain/index
   neuralbench/index
   neuralreport/index
   Exca <https://facebookresearch.github.io/exca/>


.. raw:: html
   :file: _landing/header.html

.. raw:: html

   <section class="landing-hero" id="top">
     <div class="landing-hero-copy">
       <h1 class="landing-wordmark"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="Brain" width="2196" height="734"></h1>
       <p class="landing-tagline"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-tagline-v2.svg" alt="ai models for neuroscience" width="11945" height="754"></p>
       <p class="landing-section-lead">Open research to predict and decode human brain activity, for science and medicine.</p>
       <p class="landing-buttons"><a class="landing-button landing-button--primary" href="#projects">Explore the research</a><a class="landing-button landing-arrow" href="https://aidemos.atmeta.com/tribev2/">Try the TRIBE v2 demo</a></p>
     </div>
     <video class="landing-head" autoplay muted loop playsinline poster="https://dl.fbaipublicfiles.com/neuroai/site-media/landing/head-brain-v2.poster.webp" width="634" height="622" aria-hidden="true"><source src="https://dl.fbaipublicfiles.com/neuroai/site-media/landing/head-brain-v2.mp4" type="video/mp4"></video>
     <a class="landing-scroll" href="#projects" aria-label="Publications"><svg viewBox="0 0 16 16" width="22" height="22" aria-hidden="true"><path d="m3 6 5 5 5-5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></a>
   </section>
   <section class="landing-section" id="models">
     <h2 class="landing-section-title">Models</h2>
     <ol class="landing-latest landing-models">
       <li class="landing-pub project-card">
         <h3 class="project-card-name"><a href="https://aidemos.atmeta.com/universal-brain/blog/"><span class="project-card-media landing-model-mark"><span class="landing-lockup"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/universal-brain-model-tile-words.svg" alt="Universal Brain Model" width="1000" height="711"><img class="landing-lockup-brain" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"><img class="landing-lockup-brain landing-lockup-lit" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"></span></span></a></h3>
         <p class="project-card-kicker">Foundation model</p>
         <p class="project-card-pitch">One foundation model for the main devices used to record human brain activity.</p>
       </li>
       <li class="landing-pub project-card">
         <h3 class="project-card-name"><a href="https://aidemos.atmeta.com/tribev2/"><span class="project-card-media landing-model-mark"><span class="landing-lockup"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/trimodal-brain-encoder-v2-tile-words.svg" alt="Trimodal Brain Encoder v2" width="1000" height="711"><img class="landing-lockup-brain" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"><img class="landing-lockup-brain landing-lockup-lit" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"></span></span></a></h3>
         <p class="project-card-kicker">Encoding · fMRI</p>
         <p class="project-card-pitch">TRIBE v2: a tri-modal foundation model that predicts brain responses to video, audio and language.</p>
       </li>
       <li class="landing-pub project-card">
         <h3 class="project-card-name"><a href="https://aidemos.atmeta.com/brain-perception-decoder/"><span class="project-card-media landing-model-mark"><span class="landing-lockup"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-perception-decoder-tile-words.svg" alt="Brain Perception Decoder" width="1000" height="711"><img class="landing-lockup-brain" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"><img class="landing-lockup-brain landing-lockup-lit" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"></span></span></a></h3>
         <p class="project-card-kicker">Decoding · fMRI</p>
         <p class="project-card-pitch">Decodes video, audio and text from brain activity alone.</p>
       </li>
       <li class="landing-pub project-card">
         <h3 class="project-card-name"><a href="https://facebookresearch.github.io/brain2qwerty/"><span class="project-card-media landing-model-mark"><span class="landing-lockup"><img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain2qwerty-v2-tile-words.svg" alt="Brain2Qwerty v2" width="1000" height="711"><img class="landing-lockup-brain" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"><img class="landing-lockup-brain landing-lockup-lit" src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/brain-wordmark.svg" alt="" width="2196" height="734"></span></span></a></h3>
         <p class="project-card-kicker">Decoding · MEG</p>
         <p class="project-card-pitch">Decodes natural sentences directly from continuous, non-invasive brain recordings.</p>
       </li>
     </ol>
   </section>
   <section class="landing-section" id="projects">
     <h2 class="landing-section-title"><a href="publications.html">Publications</a></h2>

.. publications:: publications.yaml
   :latest: 3

.. raw:: html

   </section>
   <section class="landing-section landing-section--compact" id="blog">
     <div class="landing-section-head">
       <div>
         <h2 class="landing-section-title"><a href="https://ai.meta.com/blog/">Blog posts</a></h2>
       </div>
       <p class="landing-buttons"><span class="landing-blog-nav" hidden><button type="button" aria-label="Newer posts"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button><button type="button" aria-label="Older posts"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button></span></p>
     </div>

.. publications:: publications.yaml
   :blog:

.. raw:: html

   </section>
   <section class="landing-section landing-section--compact" id="open-source">
     <h2 class="landing-section-title"><a href="packages.html">Packages</a></h2>
     <div class="landing-framework">
       <div>
         <img src="https://dl.fbaipublicfiles.com/neuroai/site-media/logos/neuroai-on-dark.svg" alt="neuroai" width="1805" height="512">
         <p class="landing-section-lead">The Python suite behind our research, from raw recordings to trained and benchmarked models.</p>
       </div>
       <p class="landing-buttons"><a class="landing-button landing-button--primary" href="https://github.com/facebookresearch/neuroai"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path fill="currentColor" d="M6.766 11.328c-2.063-.25-3.516-1.734-3.516-3.656 0-.781.281-1.625.75-2.188-.203-.515-.172-1.609.063-2.062.625-.078 1.468.25 1.968.703.594-.187 1.219-.281 1.985-.281.765 0 1.39.094 1.953.265.484-.437 1.344-.765 1.969-.687.218.422.25 1.515.046 2.047.5.593.766 1.39.766 2.203 0 1.922-1.453 3.375-3.547 3.64.531.344.89 1.094.89 1.954v1.625c0 .468.391.734.86.547C13.781 14.359 16 11.53 16 8.03 16 3.61 12.406 0 7.984 0 3.563 0 0 3.61 0 8.031a7.88 7.88 0 0 0 5.172 7.422c.422.156.828-.125.828-.547v-1.25c-.219.094-.5.156-.75.156-1.031 0-1.64-.562-2.078-1.609-.172-.422-.36-.672-.719-.719-.187-.015-.25-.093-.25-.187 0-.188.313-.328.625-.328.453 0 .844.281 1.25.86.313.452.64.655 1.031.655s.641-.14 1-.5c.266-.265.47-.5.657-.656"/></svg>GitHub</a></p>

.. raw:: html
   :file: _landing/packages.html

.. raw:: html

     </div>
   </section>
   <section class="landing-section" id="mission">
     <h2 class="landing-section-title">Mission</h2>
     <p class="landing-section-lead">Modeling the human brain for science and medicine.</p>
     <ol class="landing-principles">
       <li>
         <p class="landing-principle-index">01</p>
         <h3>Scientific advances</h3>
         <p>We build AI models that predict and decode brain activity, to understand how the human brain processes the world and to open new paths for medicine.</p>
       </li>
       <li>
         <p class="landing-principle-index">02</p>
         <h3>Academic partnerships</h3>
         <p>We work hand in hand with leading research institutions.</p>
       </li>
       <li>
         <p class="landing-principle-index">03</p>
         <h3>Peer-reviewed publications</h3>
         <p>We publish our results in peer-reviewed journals and conferences.</p>
       </li>
       <li>
         <p class="landing-principle-index">04</p>
         <h3>Open source</h3>
         <p>We release the code, models and data behind our research, so others can reproduce and build on it.</p>
       </li>
     </ol>
     <ul class="landing-partners">
       <li><a href="https://www.bcbl.eu/"><abbr title="Basque Center on Cognition, Brain and Language">BCBL</abbr></a></li>
       <li><a href="https://www.cnrs.fr/">CNRS</a></li>
       <li><a href="https://digitalbrainproject.org/">Digital Brain Project</a></li>
       <li><a href="https://www.ens.psl.eu/">ENS-PSL</a></li>
       <li><a href="https://mind.gitlabpages.inria.fr/team_page/">Inria</a></li>
       <li><a href="https://unicog.org/">NeuroSpin (CEA)</a></li>
       <li><a href="https://www.nyu.edu/">New York University</a></li>
       <li><a href="https://bourdillon-titan-lab.fr/">Rothschild Foundation Hospital</a></li>
       <li><a href="https://www.spinozacentre.nl/">Spinoza Centre for Neuroimaging</a></li>
       <li><a href="https://www.umontreal.ca/">Université de Montréal</a></li>
       <li><a href="https://www.nottingham.ac.uk/research/groups/spmic/index.aspx">University of Nottingham</a></li>
     </ul>
   </section>

.. raw:: html
   :file: _landing/footer.html
