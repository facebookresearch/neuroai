# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
import typing as tp
import zipfile
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import fnirs_placement
from neuralfetch.utils.fnirs_mat import device_event, snirf_stimuli
from neuralset.events import study

#: The release's fNIRS archive (PsychArchives bitstream of life-neuro_data_neuro.zip)
#: and its SHA-256.
_ARCHIVE = "https://pada.psycharchives.org/bitstream/3e0500aa-01df-4082-94ba-4e897c404369"
_SHA256 = "f46068bd36a8a4cdfc910e9d5d4a5316589b0ee73712baf8eb99fb951d46be08"
#: Archive members loaded: the SNIRF files (not the Homer ``.nirs`` copies).
_MEMBERS = re.compile(r"life-neuro_data_neuro/[^/]+/s\d{3}/life-neuro_\d{3}\.snirf")
#: SNIRF stimulus name -> description (the authors' life-neuro_analysis_neuro_script.m,
#: RenameStims: as, ac, ss, sc, practice).
_DESCRIPTIONS: dict[str, str] = {
    "1": "addition_simple",
    "2": "addition_complex",
    "3": "subtraction_simple",
    "4": "subtraction_complex",
    "5": "practice",
}


class Artemenko2026No(study.Study):
    """Mental arithmetic across the lifespan (life-neuro): fNIRS responses to
    two-digit addition and subtraction with and without carrying or borrowing, in
    children, younger and older adults.

    Artemenko and Avcil (2026), a registered report, test whether brain activation
    during mental arithmetic shifts from frontal to parietal areas from childhood
    to old age. Children (3rd and 4th grade), younger adults and older adults
    (above 60 years) solve two-digit addition and subtraction problems aloud while
    fNIRS records over the frontal and parietal cortices of both hemispheres.

    Experimental Design:
        - fNIRS recordings (Hitachi ETG-4000, continuous wave, 695 and 830 nm,
          10 Hz; 10 sources and 8 detectors at 30 mm in two probesets fixed at
          P3 / P4 and oriented towards F3 / F4: 16 channels)
        - 148 participants: 40 children (8-10 years), 58 younger adults (18-32
          years) and 50 older adults (60-82 years)
        - 1 recording per participant (21-76 min)
        - Paradigm: verbal production of the solution of two-digit problems,
          shown until a button press (30 s at most), 4-7 s apart
            * 32 problems per condition: addition without or with carrying
              (``addition_simple``, ``addition_complex``), subtraction without or
              with borrowing (``subtraction_simple``, ``subtraction_complex``);
              4 runs of 32 problems in pseudo-random order
            * practice problems before (``practice``)

    Notes:
        - The paper's participants are 183 (60 children, 62 younger and 61 older
          adults); the release's fNIRS files are 148: none for the 25 that its
          ``life-neuro_data_behavioral.csv`` excludes from the fNIRS analysis
          (``exclusion_fNIRS``), nor for 10 others. ``group`` is the release
          folder (``children``, ``younger adults``, ``older adults``).
        - Events are the SNIRF stimuli (each stored twice in the files: once
          here). The release does not name them: ``description`` follows the
          authors' analysis script (1-4 the conditions above, 5 practice); 3
          files hold 50 markers ``6`` that no source defines, kept as ``6``.
          ``code`` keeps the file's number. The practice markers are 4 in 138
          files and none in 10 (the paper: 12 practice trials). Every marker
          lasts 10 s in the files; trials end with the response.
        - Intensities as released (ETG-4000 output): 53 files hold
          non-positive samples, where optical density is undefined.
        - The text of the paper gives 4 parietal and 5 frontal channels per
          hemisphere; its Table 2 and Fig. 1 (and the files) 3 parietal (SMG,
          IPS, AG) and 5 frontal (MFG, IFG). In (source, detector) order, the
          files' pairs are the paper's channels 1-16 (Fig. 1).
        - Positions: the files' flat drawing of the two probesets (``mm``,
          z = 0), not head positions; the paper gives no channel coordinates.
          The recordings carry instead the drawing placed with each probeset's
          center at C3 / C4 (``FNIRS_PLACEMENT``), between P3 and F3 (P4 and F4)
          where the paper's Fig. 1 fixes and orients them.
        - Subjects are the release's 3-digit codes (first digit: 1 children,
          2 younger, 3 older adults). ``_download`` extracts the SNIRF files (0.84 GB)
          from the release's fNIRS archive (0.58 GB, zipped with the Homer
          ``.nirs`` copies), which it deletes.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("life-neuro",)
    bibtex: tp.ClassVar[str] = """
    @article{artemenko2026no,
        title={No developmental fronto-parietal shift in brain activation during mental arithmetic across the lifespan: A registered report},
        author={Artemenko, Christina and Avcil, Mine},
        journal={PLOS One},
        volume={21},
        number={8},
        pages={e0353139},
        year={2026},
        doi={10.1371/journal.pone.0353139},
        url={https://doi.org/10.1371/journal.pone.0353139}
    }

    @misc{artemenko2026data,
        title={Data and analysis of behavioral and fNIRS data on arithmetic across the lifespan},
        author={Artemenko, Christina and Avcil, Mine},
        year={2026},
        publisher={PsychArchives},
        doi={10.23668/psycharchives.21611},
        url={https://doi.org/10.23668/psycharchives.21611}
    }
    """
    url: tp.ClassVar[str] = "https://doi.org/10.23668/psycharchives.21611"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings from 148 participants (40 children, 58 younger adults, 50 "
        "older adults) solving two-digit addition and subtraction problems with and "
        "without carrying or borrowing."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=148,
        num_subjects=148,
        num_events_in_query=133,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(32, 27491),
        frequency=10.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        folder = self.path / "download"
        if any(folder.glob("life-neuro_data_neuro/*/s*/*.snirf")) and not overwrite:
            return
        archive = folder / "life-neuro_data_neuro.zip"
        download.download_file(
            _ARCHIVE,
            archive,
            # PsychArchives answers 502 to the user agents of requests, curl and wget
            headers={"User-Agent": "neuralfetch"},
            show_progress=False,
            file_hash=f"sha256:{_SHA256}",
        )
        with zipfile.ZipFile(archive) as release:
            members = [m for m in release.namelist() if _MEMBERS.fullmatch(m)]
            release.extractall(folder, members=members)
        archive.unlink()

    def _file(self, timeline: dict[str, tp.Any]) -> Path:
        code = timeline["subject"]
        root = self.path / "download" / "life-neuro_data_neuro"
        return root / timeline["group"] / f"s{code}" / f"life-neuro_{code}.snirf"

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        root = self.path / "download" / "life-neuro_data_neuro"
        for fpath in sorted(root.glob("*/s*/life-neuro_*.snirf"), key=lambda f: f.name):
            code = fpath.stem.removeprefix("life-neuro_")
            yield dict(subject=code, task="arithmetic", group=fpath.parent.parent.name)

    # PLOS One 21:e0353139 Fig. 1: probesets at P3/P4 oriented towards F3/F4
    FNIRS_PLACEMENT: tp.ClassVar[fnirs_placement.Placement] = fnirs_placement.Placement(
        anchors=("C3", "C4")
    )

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        # v1: the flat drawing placed at C3 / C4 (FNIRS_PLACEMENT)
        self.version = f"placed-{fnirs_placement.PLACEMENT_VERSION}"

    def _load_raw(
        self, timeline: dict[str, tp.Any], placement: str | None = None
    ) -> mne.io.BaseRaw:
        """The SNIRF recording; with ``placement`` (the events' loader argument), its
        flat drawing placed (:func:`~neuralfetch.utils.fnirs_placement.place`)."""
        raw = mne.io.read_raw_snirf(self._file(timeline), verbose="ERROR")
        if placement:
            fnirs_placement.place(raw, self.FNIRS_PLACEMENT)
        return raw

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Field provenance:
        Fnirs.start              # constant: 0.0
        Fnirs.filepath           # method: `_load_raw` (read_raw_snirf, placed)
        Fnirs.duration|frequency # autoload: neuralset reads the raw
        Stimulus.start|duration  # file: SNIRF stim data (onset, duration)
        Stimulus.code            # file: SNIRF stim name (1-6)
        Stimulus.description     # constant: _DESCRIPTIONS (authors' script; 6 stays)
        group                    # timeline: the release folder
        """
        stimuli = snirf_stimuli(self._file(timeline))
        names = stimuli["description"]
        stimuli["code"] = names.astype(int)
        stimuli["description"] = names.map(lambda name: _DESCRIPTIONS.get(name, name))
        version = fnirs_placement.PLACEMENT_VERSION
        fnirs = pd.DataFrame([device_event(self._load_raw, timeline, placement=version)])
        # `value` is a constant 1 amplitude
        return pd.concat([fnirs, stimuli.drop(columns="value")], ignore_index=True)
