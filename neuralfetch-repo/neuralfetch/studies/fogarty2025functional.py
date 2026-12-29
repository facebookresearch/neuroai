# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neuralfetch.studies.openneuro_nemar_fnirs import _OpenNeuroNemarFnirs, _snirf_clock
from neuralset.events import study


class Fogarty2025Functional(_OpenNeuroNemarFnirs):
    """VHD-DOT System Validation: whole-head very-high-density diffuse optical
    tomography responses to functional localizers and an audiovisual movie.

    Fogarty et al. (2025) validate a whole-head very-high-density diffuse optical
    tomography (VHD-DOT) system against fMRI in the same participants: auditory,
    language, visual and motor localizers map onto the expected cortices, and a
    10 min movie clip, watched twice, gives repeatable responses that identify
    which part of the clip was watched. The release holds the two VHD-DOT sessions
    of each participant and their MRI session; only the VHD-DOT recordings are
    loaded.

    Experimental Design:
        - fNIRS recordings (continuous-wave VHD-DOT, 255 sources at 685 and 830 nm,
          252 avalanche photodiode detectors, ~9.75 mm first-nearest-neighbor
          separation, 7.8125 Hz; 19,086-21,518 channels per recording)
        - 8 participants
        - 2 VHD-DOT sessions on different days, 88 runs: session 1 the four
          localizers, session 2 hearing words, retinotopy and the movie (25 hearing
          words, 15 generate verbs, 17 retinotopy, 15 finger tapping and 16 movie
          runs)
        - Paradigm: functional localizers and naturalistic movie viewing
            * Hearing words (tasks ``HW00<n>``): passive listening to spoken word
              lists, 1 word per second, six 15 s blocks (``WORDS``) separated by
              15 s of silence (``REST``), with central fixation
            * Generate verbs (``GV00<n>``): a noun on screen every second,
              participants imagine saying a matching verb; six 15 s blocks, 15 s of
              rest
            * Retinotopy (``AC00<n>``): a black-and-white checkerboard wedge
              flickering at 8 Hz in the lower left or right quadrant (``LEFT`` /
              ``RIGHT``), 10 s blocks with 24 s of rest, 8 per side in a
              pseudorandom order
            * Finger tapping (``MOT00<n>``): left- or right-hand finger-thumb
              tapping at 2 Hz cued by an ``L`` or ``R`` on screen (``LEFT`` /
              ``RIGHT``), 10 s blocks with 24 s of rest, 8 per hand in a
              pseudorandom order
            * Movie viewing (``MOV00<n>``): an audiovisual clip from The Good, the
              Bad and the Ugly (``MOVIE``, 642 s), watched twice in session 2,
              without fixation

    Notes:
        - The release does not name the tasks: they are the paper's localizers (its
          Supplementary Table S1 lists the same runs per participant), and ``AC`` is
          the visual checkerboard task, as the README of the lab's ds007816
          (Fehner2026Visual) names it. ``description`` keeps ``events.tsv``'s
          ``trial_type``: ``LEFT`` / ``RIGHT`` are the wedge's side in retinotopy
          runs and the tapping hand in finger-tapping runs. Each run ends with a
          zero-length ``REST`` marker.
        - ``code`` is the SNIRF stimulus group holding the onset, named by its pulse
          number (1 rest, 2 words or movie; retinotopy 2 right and 3 left; finger
          tapping 2 left and 3 right). Two retinotopy runs (sub-S03 ses-2 AC001,
          sub-S04 ses-1 AC002) pair ``events.tsv``'s ``LEFT`` with pulse 2 and
          ``RIGHT`` with pulse 3, the opposite of the other 15; ``description``
          stays as released.
        - 13 of the 17 retinotopy runs share one block order; sub-S03 ses-2 AC001
          and sub-S04's three other runs (4 blocks per side each) have their own.
          sub-S04 thus has four retinotopy runs, where the paper's Table S1 lists
          two. The finger-tapping runs use one order per run number.
        - ``events.tsv`` gives onsets and durations in samples (onset 1 = the first
          sample), which the base class converts to seconds since the SNIRF
          stimuli confirm them (``_in_samples``).
        - The SNIRF files store ``probe/landmarkLabels`` as a 2-D (1, 4) array,
          which MNE rejects: they are read through an overlay with the labels
          flattened (``_snirf_fixes``, written once under ``prepare/snirf``; the
          downloaded files stay as they are).
        - ``*_nirs.json`` ``RecordingDuration`` values (2.5-1,387 s) are not the
          recordings' durations, which come from the SNIRF files (207-652 s).
        - Positions: as MNE reads them from the SNIRF, in mm (``coordsystem.json``:
          frame ``Other``), with Nz / Iz / LPA / RPA landmarks; one layout per
          participant, the same in both sessions, not digitized per session.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{fogarty2025functional,
        title={Functional brain mapping using whole-head very high-density diffuse optical tomography},
        author={Fogarty, Morgan and Rafferty, Sean M. and Markow, Zachary E. and O'Sullivan, Anthony C. and Svoboda, Calamity F. and George, Tessa and King, Kelsey and Wilhelm, Dana and Tripathy, Kalyan and Mugler, Emily M. and Naufel, Stephanie and Yin, Allen and Trobaugh, Jason W. and Eggebrecht, Adam T. and Richter, Edward J. and Culver, Joseph P.},
        journal={Imaging Neuroscience},
        volume={3},
        pages={IMAG.a.54},
        year={2025},
        doi={10.1162/imag.a.54},
        url={https://doi.org/10.1162/imag.a.54}
    }

    @misc{fogarty2026data,
        title={Very-High-Density Diffuse Optical Tomography System Validation Dataset},
        author={Fogarty, Morgan and Rafferty, Sean M. and Markow, Zachary E. and O'Sullivan, Anthony C. and Svoboda, Calamity F. and George, Tessa and King, Kelsey and Wilhelm, Dana and Tripathy, Kalyan and Mugler, Emily M. and Naufel, Stephanie and Yin, Allen and Trobaugh, Jason W. and Eggebrecht, Adam T. and Richter, Edward J. and Culver, Joseph P.},
        year={2026},
        doi={10.18112/openneuro.ds007463.v2.0.0},
        publisher={OpenNeuro},
        url={https://openneuro.org/datasets/ds007463}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds007463"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "fNIRS recordings (very-high-density diffuse optical tomography) from 8 "
        "participants during auditory, language, visual and motor localizers and an "
        "audiovisual movie."
    )
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=88,
        num_subjects=8,
        num_events_in_query=36,
        event_types_in_query={"Fnirs", "Stimulus"},
        data_shape=(19426, 4541),
        frequency=7.8125,
    )

    dataset_name: tp.ClassVar[str] = "ds007463"

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Return the SNIRF recording plus its ``_events.tsv`` blocks.

        Field provenance:
            Fnirs.start|filepath     # base: `_load_raw` (the SNIRF, via its overlay)
            Fnirs.duration|frequency # autoload: neuralset reads the recording
            Stimulus.start|duration  # file: *_events.tsv onset / duration (samples -> s: base)
            Stimulus.description     # file: *_events.tsv trial_type
            Stimulus.code            # file: the SNIRF stimulus group holding the onset
        """
        events = super()._load_timeline_events(timeline)
        stimuli = events["type"] == "Stimulus"
        snirf = self._snirf_file(timeline)
        codes = _pulse_codes(snirf, events.loc[stimuli, "start"].to_numpy(float))
        events.loc[stimuli, "code"] = codes
        return events


def _pulse_codes(snirf: Path, starts: np.ndarray) -> np.ndarray:
    """The SNIRF stimulus group (named by its pulse number) holding each onset
    (*starts*, in seconds from the first sample), within half a sample."""
    first, step, _, _ = _snirf_clock(snirf)
    onsets: dict[int, np.ndarray] = {}
    with h5py.File(snirf, "r") as handle:
        for key, group in handle["nirs"].items():
            if key.startswith("stim") and "data" in group:
                name = int(group["name"].asstr()[()])
                onsets[name] = np.atleast_2d(group["data"][()])[:, 0] - first
    codes = []
    for start in starts:
        found = [
            n for n, times in onsets.items() if np.abs(times - start).min() < step / 2
        ]
        if len(found) != 1:
            raise ValueError(f"{snirf}: {len(found)} SNIRF stimulus groups at {start} s")
        codes.append(found[0])
    return np.array(codes, dtype=int)
