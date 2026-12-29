API Reference
=============

Download Backends
-----------------

.. currentmodule:: neuralfetch.download

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseDownload
   Dandi
   Eegdash
   Datalad
   Dataverse
   Donders
   Dryad
   Figshare
   Gin
   Globus
   Huggingface
   Nemar
   NemarCli
   Openneuro
   Osf
   Physionet
   S3
   Synapse
   Zenodo


BIDS study bases
----------------

.. currentmodule:: neuralfetch.bids

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BidsEeg
   BidsFmri
   BidsFnirs
   BidsIeeg
   BidsMeg

Loading BIDS recordings belongs to the source-neutral bases in
``neuralfetch.bids``. Compose an OpenNeuro mixin on the left to add
an automated download without changing the loader:

.. code-block:: python

   import typing as tp

   from neuralfetch import bids, download

   class MyMegStudy(download.OpenneuroMixin, bids.BidsMeg):
       dataset_name: tp.ClassVar[str] = "ds005810"

Use a named subclass, not a generic base as a catalog entry. Install
``neuralfetch[bids]`` for the optional BIDS readers and
``neuralfetch[quickstart]`` for the OpenNeuro download dependency.

.. currentmodule:: neuralfetch.download

.. autosummary::
   :toctree: generated/
   :nosignatures:

   OpenneuroMixin

Utilities
---------

.. currentmodule:: neuralfetch.utils

.. autosummary::
   :toctree: generated/
   :nosignatures:

   compute_study_info
   update_source_info
   root_study_folder


Command-line interface
----------------------

The ``neuralfetch`` console script (``neuralfetch.commands``) exposes
three subcommands: ``download`` (fetch a registered study's raw dataset),
``study-info`` (compute or update :class:`~neuralset.events.study.StudyInfo`),
and ``export-bids`` (export a study to a BIDS directory tree).

.. currentmodule:: neuralfetch.utils.runner

.. autosummary::
   :toctree: generated/
   :nosignatures:

   download_study
   list_downloadable_studies

.. currentmodule:: neuralfetch.bids

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BidsExporter
   study_to_bids
