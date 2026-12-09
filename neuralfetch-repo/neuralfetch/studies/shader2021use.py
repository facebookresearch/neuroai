# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

from neuralfetch import download
from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs
from neuralset.events import study


class Shader2021Use(_OpenNeuroNemarFnirs):
    """Audio & Visual Speech fNIRS: auditory- and visual-cortex fNIRS responses to auditory-only and visual-only speech.

    Normal-hearing adults watch or listen to speech in blocks of auditory-only
    speech, visual-only (lip-read) speech and a control condition, under a
    montage over temporal and occipital cortices. The study compares broad and
    restricted regions of interest for measuring the responses.

    Experimental Design:
        - fNIRS recordings (52 channels x 2 wavelengths, 3.9 Hz, BIDS SNIRF),
          raw continuous-wave intensities
        - 8 participants
        - 1 session per participant (about 34 min)
        - Paradigm: blocks of auditory-only speech, visual-only speech and
          control (``Audio``, ``Video``, ``Control``; 18, 18 and 10 per
          recording)

    Notes:
        - The deposit's ``dataset_description.json`` is not valid JSON (a
          trailing comma), so recordings may be read from the SNIRF file
          alone (the generic class's fallback).
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{shader2021use,
        title={The use of broad vs restricted regions of interest in functional near-infrared spectroscopy for measuring cortical activation to auditory-only and visual-only speech},
        author={Shader, Maureen J. and Luke, Robert and Gouailhardou, Nathalie and McKay, Colette M.},
        journal={Hearing Research},
        volume={406},
        pages={108256},
        year={2021},
        doi={10.1016/j.heares.2021.108256},
        url={https://doi.org/10.1016/j.heares.2021.108256}
    }

    @misc{shader2021usedata,
        title={fNIRS Audio \\& Visual Speech. Broad vs Restricted Regions of Interest},
        author={Shader, Maureen J. and Luke, Robert and Gouailhardou, Nathalie and McKay, Colette M.},
        year={2021},
        publisher={OSF},
        url={https://osf.io/u23rb/}
    }
    """
    url: tp.ClassVar[str] = "https://osf.io/u23rb/"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 8 normal-hearing adults during blocks of "
        "auditory-only speech, visual-only speech and control."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("osfclient>=0.0.5",)
    _info: tp.ClassVar[study.StudyInfo | None] = None

    dataset_name: tp.ClassVar[str] = "osf-u23rb"
    _ARCHIVE: tp.ClassVar[str] = (
        "2021-fNIRS-Audio-visual-speech-Broad-vs-restricted-regions.zip"
    )

    def _download(self, overwrite: bool = False) -> None:
        # ~0.05 GB: one zip holding the BIDS dataset
        download.Osf(study="u23rb", dset_dir=self.path).download(overwrite=overwrite)
        archive = self.path / "download" / self._ARCHIVE
        if archive.exists():
            download.extract_zip(archive, archive.parent)
