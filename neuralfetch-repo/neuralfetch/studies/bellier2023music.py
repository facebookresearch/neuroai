# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io
from mne.io.constants import FIFF

from neuralfetch import download
from neuralfetch.utils import anatomy
from neuralset.events import study

_SUBJECTS = tuple(f"P{i}" for i in range(1, 30))


class Bellier2023Music(study.Study):
    """Song listening: continuous ECoG high-frequency activity (HFA).

    Participants with pharmacoresistant epilepsy listen to one song. The public
    release contains the whole song-aligned HFA trace, not the original
    broadband voltage recording.

    Experimental Design:
        - Ad-Tech subdural grids/strips, g.USBamp/BCI2000 acquisition at 1200 Hz
        - 29 participants, one selected recording per participant
        - Paradigm: passive listening to a single 190.72 s song
            * Mono auditory waveform, 44100 Hz
            * Stimulus language: English (vocals)

    Data Format:
        - Zenodo 7876019, v1: MATLAB ecog and artifacts (19072 x contacts),
          dataInfo.fs = 100 Hz; raw WAV and aligned 32/128-bin spectrograms
        - Per-contact numeric labels, MNI coordinates in mm and anatomical
          labels; the exact MNI template variant is unspecified
        - Converted FIF preserves dimensionless HFA without voltage scaling,
          original contact order, bad contacts and the MNI montage

    Notes:
        - Only derived HFA (70-150 Hz) ships; no raw broadband ECoG or
          acquisition trigger stream in the deposit or companion code repo.
          Do not re-extract high gamma or interpret its amplitudes as volts.
        - Authors apply notch/high-pass filtering, median common reference,
          bandpass-Hilbert envelopes and whole-recording robust scaling before
          release. This preprocessing cannot be re-fit inside a held-out split.
        - Time zero is song onset, as documented by the release's alignment;
          hardware timing cannot be independently rechecked without raw data.
        - P2 omits the coordinate unit; mm is inferred from the authors' MNI
          normalization pipeline and the other 28 coordinate files. P10, P21
          and P28 coordinate rows are joined by numeric contact label; their
          anatomical labels follow the contact number, not the coordinate row
          (agreement with the fsaverage parcel at the position: 44/96 vs 1/96 on
          P10).
        - Channel regions: the shipped anatomical label (FreeSurfer Desikan).
        - Bad-contact indices are one-based. Per-sample, per-contact artifact
          masks remain in source_mat; they are not global BAD intervals.
        - No MIDI, transcript or word alignment ships.
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @article{bellier2023music,
        title={Music can be reconstructed from human auditory cortex activity using nonlinear decoding models},
        author={Bellier, Ludovic and Llorens, Anaïs and Marciano, Déborah and Gunduz, Aysegul and Schalk, Gerwin and Brunner, Peter and Knight, Robert T.},
        journal={PLOS Biology},
        volume={21},
        number={8},
        pages={e3002176},
        year={2023},
        doi={10.1371/journal.pbio.3002176},
        url={https://doi.org/10.1371/journal.pbio.3002176}
    }
    @misc{bellier2023data,
        title={Data from: Nonlinear decoding models enable music reconstruction from human auditory cortex activity},
        author={Bellier, Ludovic and Llorens, Anais and Marciano, Deborah and Gunduz, Aysegul and Schalk, Gerwin and Brunner, Peter and Knight, Robert T.},
        publisher={Zenodo},
        year={2023},
        doi={10.5281/zenodo.7876019},
        url={https://zenodo.org/records/7876019}
    }
    """
    url: tp.ClassVar[str] = "https://zenodo.org/records/7876019"
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "ECoG HFA from 29 participants with pharmacoresistant epilepsy listening "
        "to one song; continuous derived activity, not raw voltage."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("scipy",)
    _info: tp.ClassVar[study.StudyInfo | None] = study.StudyInfo(
        num_timelines=29,
        num_subjects=29,
        num_events_in_query=2,
        event_types_in_query={"Audio", "Ieeg"},
        data_shape=(64, 19072),
        frequency=100.0,
    )

    def _download(self, overwrite: bool = False) -> None:
        names = [
            f"{sub}_{suffix}.mat"
            for sub in _SUBJECTS
            for suffix in ("HFA_data", "MNI_electrode_coordinates")
        ] + ["thewall1_stim32.mat", "thewall1_stim128.mat"]
        download.Zenodo(
            study=type(self).__name__,
            record_id="7876019",
            dset_dir=self.path,
            include=names,
        ).download(overwrite=overwrite)
        download.Zenodo(
            study=type(self).__name__,
            record_id="7876019",
            dset_dir=self.path,
            folder="download/stimuli",
            include=["thewall1.wav"],
        ).download(overwrite=overwrite)
        self._prepare(overwrite=overwrite)

    def _prepare(self, overwrite: bool = False) -> None:
        prep = self.path / "prepare"
        prep.mkdir(exist_ok=True)
        marker = prep / "success.txt"
        if marker.exists() and not overwrite:
            return
        marker.unlink(missing_ok=True)
        for sub in _SUBJECTS:
            src = self.path / "download" / f"{sub}_HFA_data.mat"
            data = scipy.io.loadmat(src, simplify_cells=True)
            coords = scipy.io.loadmat(
                self.path / "download" / f"{sub}_MNI_electrode_coordinates.mat",
                simplify_cells=True,
            )["elec_mni_frvr"]
            hfa = np.asarray(data["ecog"], dtype=float)
            labels = [str(x) for x in np.atleast_1d(coords["label"])]
            names = [str(i + 1) for i in range(hfa.shape[1])]
            assert len(labels) == len(names) and set(labels) == set(names), (
                f"{src}: contact labels do not match one-based HFA column identities"
            )
            order = [labels.index(name) for name in names]
            frequency = float(data["dataInfo"]["fs"])
            assert frequency == 100 and hfa.shape == (19072, len(names)), (
                f"{src}: expected continuous (19072, contacts) at 100 Hz, "
                f"got {hfa.shape} at {frequency} Hz"
            )
            assert np.shape(data["artifacts"]) == hfa.shape, f"{src}: artifact shape"
            assert np.isfinite(hfa).all(), f"{src}: non-finite HFA samples"
            unit = coords.get("unit")
            assert coords["coordsys"] == "mni" and (
                unit == "mm" or (unit is None and sub == "P2")
            ), f"{sub}: unexpected coordinate frame/unit; inspect the release"
            xyz = np.asarray(coords["chanpos"], dtype=float)[order]
            assert xyz.shape == (len(names), 3), (
                f"{sub}: coordinates do not match contacts"
            )
            assert np.isfinite(xyz).all(), f"{sub}: missing MNI coordinates"
            info = mne.create_info(names, frequency, "ecog")
            info["description"] = json.dumps(
                dict(signal_kind="HFA_70_150Hz", unit="dimensionless", coordsys="mni")
            )
            for channel in info["chs"]:
                channel["unit"] = FIFF.FIFF_UNIT_NONE
            raw = mne.io.RawArray(hfa.T, info, verbose="ERROR")
            bad = np.unique(
                np.concatenate(
                    [
                        np.atleast_1d(data["dataInfo"][key]).astype(int)
                        for key in ("idxRefElec", "idxNoisyElecs", "idxEpilepticElecs")
                    ]
                )
            )
            assert np.isin(bad, np.arange(1, len(names) + 1)).all(), f"{sub}: bad indices"
            raw.info["bads"] = [names[i - 1] for i in bad]
            raw.set_montage(
                mne.channels.make_dig_montage(
                    ch_pos=dict(zip(names, xyz * 1e-3)), coord_frame="mni_tal"
                ),
                verbose="ERROR",
            )
            raw.save(self._fif(sub), fmt="double", overwrite=True, verbose="ERROR")
            table = pd.DataFrame(xyz, columns=["x", "y", "z"]).assign(
                name=names,
                anatomical_label=np.atleast_1d(coords["anatLabels"]),  # by contact number
                bad=[name in raw.info["bads"] for name in names],
            )
            table.to_csv(prep / f"{sub}_electrodes.tsv", sep="\t", index=False)
        marker.write_text("done\n", encoding="utf8")

    def _fif(self, sub: str) -> Path:
        return self.path / "prepare" / f"{sub}_hfa_ieeg.fif"

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        sub = timeline["subject"]
        raw = mne.io.read_raw_fif(self._fif(sub), verbose="ERROR")
        electrodes = pd.read_csv(
            self.path / "prepare" / f"{sub}_electrodes.tsv",
            sep="\t",
            dtype={"name": str},
        ).set_index("name")
        # the FIF reads its montage back in the head frame
        montage = mne.channels.make_dig_montage(
            ch_pos=dict(zip(electrodes.index, electrodes[list("xyz")].to_numpy() * 1e-3)),
            coord_frame="mni_tal",
        )
        raw.set_montage(montage, verbose="ERROR")
        labels = electrodes.anatomical_label.to_dict()
        regions = anatomy.channel_regions(raw, None, labels=labels)
        assert len(regions) == len(raw.ch_names), (
            f"{sub}: no region for {sorted(set(raw.ch_names) - set(regions))}"
        )
        return anatomy.set_channel_regions(raw, regions)

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        for sub in _SUBJECTS:
            path = self._fif(sub)
            assert path.exists(), f"Missing {path}; run study.download()"
            yield dict(subject=sub, task="music")

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Field provenance:
        Ieeg.start, Audio.start: constant 0, release-aligned song onset.
        Ieeg.filepath: prepare/<participant>_hfa_ieeg.fif, unchanged HFA, with
        channel regions.
        Ieeg.duration, frequency: autoload from FIF.
        source_mat, electrodes_tsv: original mask and converted contact metadata.
        signal_kind, signal_unit, coord_system: release HFA and MNI metadata.
        Audio.filepath: release thewall1.wav; duration/frequency autoloaded.
        Audio.modality, stimulus_id: constant heard, thewall1.
        """
        sub = timeline["subject"]
        return pd.DataFrame(
            [
                dict(
                    type="Ieeg",
                    start=0.0,
                    filepath=study.SpecialLoader(
                        method=self._load_raw, timeline=timeline
                    ).to_json(),
                    source_mat=str(self.path / "download" / f"{sub}_HFA_data.mat"),
                    electrodes_tsv=str(self.path / "prepare" / f"{sub}_electrodes.tsv"),
                    signal_kind="HFA_70_150Hz",
                    signal_unit="dimensionless",
                    coord_system="mni",
                ),
                dict(
                    type="Audio",
                    start=0.0,
                    filepath=str(self.path / "download/stimuli/thewall1.wav"),
                    modality="heard",
                    stimulus_id="thewall1",
                ),
            ]
        )
