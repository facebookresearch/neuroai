# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import typing as tp
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.utils import anatomy
from neuralfetch.utils.hdf5 import H5Raw
from neuralset.events import study


class Keles2024Multimodal(study.Study):
    """Bang! You're Dead (bmovie): intracranial responses to movie watching and recognition.

    Participants with drug-resistant epilepsy watched an 8-min excerpt of
    Hitchcock's "Bang! You're Dead" through hybrid Behnke-Fried depth
    electrodes, then judged whether single movie frames were familiar. This is
    the intracranial half of a multimodal release; the BOLD half is ds004798.

    Experimental Design:
        - iEEG from clinical macroelectrodes (1000 Hz, 40-128 channels) plus
          spike-sorted single neurons from Behnke-Fried microwires
        - 16 participants, 29 sessions (13 ran two runs, 3 ran one)
        - Targets: amygdala, hippocampus, ACC, preSMA, vmPFC; orthogonal shafts
          add dlPFC, vlPFC and MTG at the macroelectrode level
        - Passive movie watching (11971 frames at 25 Hz, ~479 s, English), then
          40 recognition frames per run, 20 familiar and 20 novel, each rated on
          a 1-6 novel-to-familiar confidence scale
            * Stimulus language: English

    Data Format:
        - One NWB file per session: units, microwire LFP, macroelectrode iEEG,
          behavior, eye tracking and electrode coordinates
        - Event types: Ieeg, Spikes, Video, Image
        - Ieeg materialises via a SpecialLoader over a lazy ``H5Raw``, carrying
          an MNI152NLin2009cAsym montage and, as regions, the fsaverage
          ``aparc+aseg`` parcel nearest each contact (the NWB ``location`` is the
          shaft's target, the same for all its contacts)
        - Spikes: the NWB units, each placed as the macroelectrodes are, at its
          microwire bundle's position
        - ``download/stimuli`` holds the movie (``short.avi``, 11971 frames at
          25 Hz) and the 80 recognition frames (``newold/{new,old}NNN.png``)

    Notes:
        - In DANDI 000623 v0.240227.2023, ``sub-CS53`` sessions
          ``ses-P53CSR1`` and ``ses-P53CSR2`` have the same 96 macroelectrode
          names/indices but different coordinates and missing-location coverage
          in ``sub-CS53_ses-P53CSR{1,2}_behavior+ecephys.nwb``. The authors'
          exporter reads separate ``channels_movie{1,2}/macro_MNI.xyz`` tables
          for this case; the difference precedes this loader. The paper warns
          of native-to-MNI template misregistration, but does not establish the
          cause of this session difference or rank either table as canonical.
          Recording-session IDs do not establish separate implantations.
        - For a conservative single-physical-map analysis, retain ``sub-CS53``
          ``ses-P53CSR1`` and exclude ``ses-P53CSR2``; CSR1 also retains more
          finite contact locations. This is an analysis recommendation, not a
          source correction or loader default: all 29 timelines remain
          available. If retaining both sessions, fit them separately with
          session-qualified contacts rather than pooling same-named contacts.
        - The NWB ships 10 s of LFP before movie onset, while units, trials and
          frame times start at movie onset. Timelines keep that pre-roll, so
          every other event is delayed onto the first-LFP-sample clock.
        - Image ``code`` is ground truth, not the answer: 1 familiar, 0 novel,
          read from the stimulus filename. Response and confidence ride along
          as extra columns.
        - Sessions are balanced 20/20 except P53CSR2, which ships 34 (17/17).
        - The movie phase offers an alternative contrast from the companion
          repository's shot annotations (scene change vs continuity cut), but
          those run 13 against 80 per session and decode at chance.
        - The paper's effects are sparse and per-channel: 5-15% of channels
          reach significance under a bootstrap, only in high-frequency
          broadband. A whole-brain multivariate decode should not recover them.
        - Spikes share the timeline with the iEEG; the router excludes
          ``Spikes`` and picks the ``Ieeg`` row, so the units ride along for
          downstream encoding work.
        - The movie and recognition frames are copyrighted and ship with
          neither deposit; they were obtained from the authors, so
          ``download/stimuli`` must be placed by hand.
        - Microwire LFP is in the NWB but not emitted: one continuous-signal row
          per timeline, and the macroelectrodes cover more anatomy.
        - 11 of these 16 participants also contributed fMRI; the release spans
          20 participants overall.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ("nm000357", "nm000422")
    device: tp.ClassVar[str] = "Ieeg"
    url: tp.ClassVar[str] = "https://dandiarchive.org/dandiset/000623"
    bibtex: tp.ClassVar[str] = """
    @article{keles2024multimodal,
        title={Multimodal single-neuron, intracranial {EEG}, and {fMRI} brain responses during movie watching in human patients},
        author={Keles, Umit and Dubois, Julien and Le, Kevin J M and Tyszka, J Michael and Kahn, David A and Reed, Chrystal M and Chung, Jeffrey M and Mamelak, Adam N and Adolphs, Ralph and Rutishauser, Ueli},
        journal={Scientific Data},
        volume={11},
        pages={214},
        year={2024},
        doi={10.1038/s41597-024-03029-1},
        url={https://www.nature.com/articles/s41597-024-03029-1}
    }

    @misc{keles2024dataa,
        author={Keles, Umit and Dubois, Julien and Le, Kevin J M and Tyszka, J Michael and Kahn, David A and Reed, Chrystal M and Chung, Jeffrey M and Mamelak, Adam N and Adolphs, Ralph and Rutishauser, Ueli},
        title={Data for: Multimodal single-neuron, intracranial {EEG}, and {fMRI} brain responses during movie watching in human patients},
        year={2024},
        publisher={DANDI Archive},
        doi={10.48324/dandi.000623/0.240227.2023},
        url={https://dandiarchive.org/dandiset/000623}
    }
    """
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Intracranial EEG and spike-sorted single neurons from 16 participants "
        "with drug-resistant epilepsy watching an 8-minute movie excerpt and "
        "performing a recognition memory test on movie frames"
    )
    species: tp.ClassVar[study.Species] = "human"
    requirements: tp.ClassVar[tuple[str, ...]] = ("dandi", "moviepy")

    DANDISET_ID: tp.ClassVar[str] = "000623"
    DANDISET_VERSION: tp.ClassVar[str] = "0.240227.2023"
    SFREQ_LFP: tp.ClassVar[float] = 1000.0
    SFREQ_SPIKES: tp.ClassVar[float] = 50.0
    MOVIE_ONSET_S: tp.ClassVar[float] = 10.0
    _MACRO_SERIES: tp.ClassVar[str] = "processing/ecephys/LFP_macro/ElectricalSeries"
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=29,
        num_subjects=16,
        num_events_in_query=43,
        event_types_in_query={"Ieeg", "Spikes", "Video", "Image"},
        data_shape=(96, 763964),
        frequency=1000.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Dandi(
            study=self.DANDISET_ID,
            version=self.DANDISET_VERSION,
            dset_dir=self.path,
        ).download(overwrite=overwrite)
        anatomy.download_fsaverage_parcellation(self.path, overwrite=overwrite)
        movie = self._stimuli_dir() / "short.avi"
        frames = list((self._stimuli_dir() / "newold").glob("*.png"))
        if not movie.exists() or len(frames) != 80:
            raise FileNotFoundError(
                f"{self._stimuli_dir()}: expected short.avi and 80 newold/*.png, "
                f"found movie={movie.exists()} and {len(frames)} frames; the "
                "copyrighted stimuli ship with neither deposit, so request them "
                "from the corresponding authors and place them there by hand"
            )

    def _nwb_dir(self) -> Path:
        return self.path / "download" / self.DANDISET_ID

    def _stimuli_dir(self) -> Path:
        return self.path / "download" / "stimuli"

    def _get_nwb_path(self, timeline: dict[str, tp.Any]) -> Path:
        return (
            self._nwb_dir()
            / timeline["subject"]
            / f"{timeline['subject']}_{timeline['session']}_behavior+ecephys.nwb"
        )

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        paths = sorted(self._nwb_dir().glob("sub-*/sub-*_behavior+ecephys.nwb"))
        if not paths:
            raise FileNotFoundError(
                f"{self._nwb_dir()}: no sub-*/*_behavior+ecephys.nwb; dandiset "
                f"{self.DANDISET_ID} ships 29, so re-run Study.download()"
            )
        for path in paths:
            subject, session = path.stem.split("_")[:2]
            yield dict(subject=subject, session=session)

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """One Ieeg, Spikes and Video row, and one Image row per recognition trial.

        Field provenance:
            Ieeg.start            # constant: 0.0 (the timeline is clocked from the first LFP sample)
            Ieeg.filepath         # SpecialLoader over `_MACRO_SERIES` of the session NWB
            Ieeg.frequency        # file: ElectricalSeries `rate`, 1000 Hz for every session
            Ieeg.duration         # file: macroelectrode sample count / rate, pre-roll included
            Spikes.start          # file: movie onset, where the spike-time origin lands
            Spikes.filepath       # SpecialLoader -> _load_units (the session NWB's units)
            Spikes.duration       # file: movie onset to the end of the Ieeg span
            Spikes.frequency      # INFERRED: 50 Hz, the rate SpikesExtractor bins spikes at
            Video.start           # file: movie onset; the movie trial's `start_time` is 0 in every session
            Video.filepath        # file: download/stimuli/short.avi
            Video.duration|freq   # autoload: moviepy reads the AVI (skill 05 rule 9)
            Image.start           # file: `intervals/trials` `start_time`, delayed onto the LFP clock
            Image.duration        # file: `stop_time` - `start_time`, which equals the response
                                  #   latency; the deposit logs no stimulus offset
            Image.filepath        # file: download/stimuli/newold/<`stimulus_file`>
            Image.code            # file: 1 when `stimulus_file` names an `old` frame, 0 for `new`
            Image.description     # INFERRED: "familiar"/"novel", the label of code
            Image.response        # file: `actual_response`, the 1-6 confidence rating
            Image.correct         # file: `response_correct`
        """
        nwb_path = self._get_nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            series = nwb[self._MACRO_SERIES]
            rate = float(series["starting_time"].attrs["rate"])
            if rate != self.SFREQ_LFP:
                raise ValueError(
                    f"{nwb_path}: macroelectrode rate is {rate} Hz, expected "
                    f"{self.SFREQ_LFP}; every session of dandiset "
                    f"{self.DANDISET_ID} is sampled at {self.SFREQ_LFP} Hz"
                )
            duration = series["data"].shape[0] / rate
            onset = self.MOVIE_ONSET_S - float(series["starting_time"][()])
            trials = _read_trials(nwb, onset, self._stimuli_dir() / "newold")

        neural = pd.DataFrame(
            [
                dict(
                    type="Ieeg",
                    start=0.0,
                    filepath=study.SpecialLoader(
                        method=self._load_raw_lfp, timeline=timeline
                    ).to_json(),
                    frequency=rate,
                    duration=duration,
                ),
                dict(
                    type="Spikes",
                    start=onset,
                    filepath=study.SpecialLoader(
                        method=self._load_units, timeline=timeline
                    ).to_json(),
                    frequency=self.SFREQ_SPIKES,
                    duration=duration - onset,
                    subject=timeline["subject"],
                ),
                dict(
                    type="Video",
                    start=onset,
                    filepath=str(self._stimuli_dir() / "short.avi"),
                ),
            ]
        )
        return pd.concat([neural, trials], axis=0).reset_index(drop=True)

    def _load_raw_lfp(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Lazy reader over one session's macroelectrode series, ~0.6 GB per file."""
        nwb_path = self._get_nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            series = nwb[self._MACRO_SERIES]
            # DynamicTableRegion: every per-channel column is indexed by rows
            rows = series["electrodes"][:]
            table = nwb["general/extracellular_ephys/electrodes"]
            names = [name.decode() for name in table["origchannel_name"][:][rows]]
            xyz = np.stack([table[axis][:][rows] for axis in "xyz"], axis=1)
            info = mne.create_info(
                names,
                sfreq=float(series["starting_time"].attrs["rate"]),
                ch_types="seeg",
            )
            conversion = float(series["data"].attrs["conversion"])  # already volts
        raw = H5Raw(
            nwb_path,
            info,
            f"{self._MACRO_SERIES}/data",
            cal=conversion,
            orig_format="double",
        )
        return self._set_anatomy(raw, xyz)

    def _load_units(self, timeline: dict[str, tp.Any]) -> h5py.File:
        """The session's units, each on its microwire's position and region."""
        nwb_path = self._get_nwb_path(timeline)
        with h5py.File(nwb_path, "r") as nwb:
            table = nwb["general/extracellular_ephys/electrodes"]
            xyz = np.stack([table[axis][:] for axis in "xyz"], axis=1)
        return anatomy.nwb_units(nwb_path, lambda wires: self._set_anatomy(wires, xyz))

    def _set_anatomy(self, raw: mne.io.BaseRaw, xyz: np.ndarray) -> mne.io.BaseRaw:
        """The montage of *raw*'s channels at *xyz* (mm, MNI), and as regions the
        fsaverage parcel nearest each."""
        raw.set_montage(
            mne.channels.make_dig_montage(
                ch_pos={name: pos * 1e-3 for name, pos in zip(raw.ch_names, xyz)},
                coord_frame="mni_tal",
            ),
            on_missing="ignore",
        )
        regions = anatomy.channel_regions(raw, anatomy.fsaverage_parcellation(self.path))
        return anatomy.set_channel_regions(raw, regions)


def _read_trials(nwb: tp.Any, onset: float, frames_dir: Path) -> pd.DataFrame:
    """Recognition trials of one session as Image rows, dropping the movie trial.

    ``onset`` shifts the movie-referenced trial clock onto the timeline's, which
    starts ``onset`` seconds earlier at the first LFP sample.
    """
    trials = nwb["intervals/trials"]
    phase = np.array([v.decode() for v in trials["stim_phase"][:]])
    stimulus = np.array([v.decode() for v in trials["stimulus_file"][:]])
    keep = phase == "recognition"
    familiar = np.char.startswith(stimulus[keep], "old")
    start = trials["start_time"][:][keep]
    return pd.DataFrame(
        dict(
            type="Image",
            start=start + onset,
            duration=trials["stop_time"][:][keep] - start,
            filepath=[str(frames_dir / name) for name in stimulus[keep]],
            code=familiar.astype(int),
            description=np.where(familiar, "familiar", "novel"),
            response=trials["actual_response"][:][keep],
            correct=trials["response_correct"][:][keep],
        )
    )
