# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import re
import typing as tp
from pathlib import Path

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.studies import duan2026omniieeg as omni
from neuralset.events import study


def _label_from_row(
    real_hfo: int, spike: int
) -> tp.Literal["spkHFO", "nonSpkHFO", "artifact"]:
    if not real_hfo:
        return "artifact"
    if spike:
        return "spkHFO"
    return "nonSpkHFO"


class Duan2026OmniIeegHfo(study.Study):
    """Omni-iEEG: expert-labeled HFO events on their source iEEG recordings.

    One timeline per annotated recording: the raw EDF section the clinicians
    reviewed, with one ``Hfo`` event per candidate on its channel, labeled
    ``spkHFO``, ``nonSpkHFO`` or ``artifact`` by four board-certified
    epileptologists (Fleiss' κ = 0.93).

    Experimental Design:
        - iEEG recordings (sEEG / ECoG, 1000 or 2000 Hz)
        - 54 recordings from 49 participants with drug-resistant epilepsy,
          36177 HFO candidates
        - HFO candidates detected with STE, MNI, or Hilbert algorithm and
          reviewed by four board-certified epileptologists
        - Labels: spkHFO (spike-associated HFO), nonSpkHFO, artifact

    Data Format:
        - One raw EDF per recording from the authors' companion deposit
          (Dadaism6/Omni-iEEG-Raw-Event-EDF), named as the annotations'
          ``edf_file``; 10-min sections for the UCLA cohort
        - Labels from the Omni-iEEG deposit's derivatives/hfo_annotation/
          {train,test}/ parquets, read in the Duan2026OmniIeeg folder; their
          ``hfo_waveforms`` column is not used
        - Channel, onset and offset from per-recording annotation CSVs, and
          the recording → participant map ``patient_2_edf.json``; the authors
          provide both on request, under the Duan2026OmniIeeg folder's
          derivatives/extra/, which ``_prepare()`` checks at download time.
          CSV rows follow the parquet rows one-to-one;
          the ``mni`` rows of sub-UCLA02/08/20 sit in hiroki_old_annotation.csv
          and follow the file's own
        - Official train/test split: 33 train / 21 test recordings
        - Label mapping: artifact=0 → "artifact"; else spike=1 → "spkHFO"; else
          "nonSpkHFO". The ``artifact`` column is 1 for a real HFO: read that way,
          every split × cohort count reproduces the paper's Table 2 exactly

    Notes:
        - hup-cohort recordings get the positions and regions of their ds004100
          contacts, as in :class:`Duan2026OmniIeeg`.
        - Labels: 9288 artifact / 7711 nonSpkHFO / 19178 spkHFO. Table 2's total
          row says 19180 spkHFO, but its own per-cohort rows sum to 19178
        - 57 artifact events also carry ``spike=1``; they stay ``artifact``
        - Pt1-5 are extra sections of sub-UCLA01-05, re-annotated with the
          ``hil`` detector (each in its twin's split), hence 54 recordings for
          Table 2's 49 participants
        - The CSVs mark 240 Zurich real HFOs ``spike=0`` where the parquets say
          1; labels follow the parquets, whose counts reproduce Table 2
        - sub-UCLA EDFs label contacts ``POL G1`` / ``EEG G1-Ref`` and the
          annotations ``G1``; ``_load_raw`` renames them so that ``Hfo.channel``
          indexes the ``Ieeg`` channels
        - Every channel takes its participant's BIDS ``_channels.tsv`` type (one
          per participant). The parquets' ``method`` is not the modality: it
          reads ``grid`` for the sEEG HUP, NIH1 and PY18N013 recordings
        - 36036 of the 36177 parquet windows reappear in their EDF on the CSV
          channel within 2 s of the event's center (r>0.95 once the EDF is
          resampled to the parquet's 1 kHz). The rest are events over 0.5 s,
          events at a recording's edge, and Pt51's ``RIFG1-RIFG2``, whose
          windows correlate at 0.56-0.94 at their annotated time
        - 238 ``mni`` events of sub-UCLA02/08/20 run past the recording's end,
          and 923 events last over 0.5 s (``mni``, up to 60 s); durations stay
          as annotated
        - Clinical metadata is the ``final_split.csv`` row of the recording,
          or of its participant for sections the BIDS release does not ship
    """

    aliases: tp.ClassVar[tuple[str, ...]] = ()
    bibtex: tp.ClassVar[str] = """
    @misc{duan2026omni,
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        year={2026},
        doi={10.48550/arXiv.2602.16072},
        url={https://arxiv.org/abs/2602.16072}
    }

    @inproceedings{duan2026omniicrl,
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        booktitle={International Conference on Learning Representations},
        year={2026},
        url={https://openreview.net/forum?id=rv9lQpY5cG}
    }

    @misc{duan2026omnidata,
        author={Duan, Chenda and Zhang, Yipeng and Kanai, Sotaro and Ding, Yuanyi and Daida, Atsuro and Yu, Pengyue and Zheng, Tiancheng and Kuroda, Naoto and Hussain, Shaun A. and Asano, Eishi and Nariai, Hiroki and Roychowdhury, Vwani},
        title={Omni-{iEEG}: A Large-Scale, Comprehensive {iEEG} Dataset and Benchmark for Epilepsy Research},
        year={2026},
        publisher={Hugging Face},
        url={https://huggingface.co/datasets/Omni-iEEG/Omni-iEEG}
    }
    """
    url: tp.ClassVar[str] = (
        "https://huggingface.co/datasets/Dadaism6/Omni-iEEG-Raw-Event-EDF"
    )
    licence: tp.ClassVar[str] = "CC-BY-4.0"
    description: tp.ClassVar[str] = (
        "Raw iEEG recordings of 54 sections from 49 participants with 36K expert "
        "spkHFO / nonSpkHFO / artifact HFO labels for the Omni-iEEG HFO benchmark."
    )
    requirements: tp.ClassVar[tuple[str, ...]] = ("huggingface_hub",)
    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=54,
        num_subjects=49,
        num_events_in_query=137,
        event_types_in_query={"Ieeg", "Hfo"},
        data_shape=(106, 300000),
        frequency=1000.0,
    )

    _BIDS_TO_CH_TYPE: tp.ClassVar[dict[str, str]] = {"SEEG": "seeg", "ECOG": "ecog"}

    _SPLIT_COLS: tp.ClassVar[tuple[str, ...]] = (
        "outcome",  # 1 Engel I, 0 Engel II+, -1 unknown
        "has_soz",
        "has_resection",
        "soz_count",
        "resection_count",
        "has_anatomical",
        "dataset",  # source cohort: openieeg | hup | sourcesink | zurich | Multicenter
    )

    def _download(self, overwrite: bool = False) -> None:
        download.Huggingface(
            org="Dadaism6", study="Omni-iEEG-Raw-Event-EDF", dset_dir=self.path
        ).download(overwrite=overwrite)
        omni.download_hup_sidecars(self.path, overwrite=overwrite)
        self._prepare(overwrite=overwrite)

    def _prepare(self, overwrite: bool = False) -> None:
        """Check that the authors' annotation files are in :meth:`_author_annotations_dir`.

        The Omni-iEEG authors provide them on request and neither deposit ships
        them, so this step can only verify them, under its own success marker.
        """
        with download.success_writer(
            self.path / "author_annotations", overwrite=overwrite
        ) as already_done:
            if already_done:
                return
            annot_dir = self._author_annotations_dir()
            expected = [
                "patient_2_edf.json",
                "csv/hiroki_old_annotation.csv",
                *(f"csv/{Path(edf).stem}.csv" for _, edf, _ in self._annot_parquets()),
            ]
            missing = [name for name in expected if not (annot_dir / name).exists()]
            if missing:
                raise FileNotFoundError(
                    f"{annot_dir}: missing {len(missing)} of {len(expected)} annotation "
                    f"files, e.g. {missing[:3]}; the Omni-iEEG authors provide "
                    f"patient_2_edf.json and csv/<recording>.csv on request (neither "
                    f"deposit ships them); place them there and re-run "
                    f"`Study.download()`"
                )

    def _omni_derivatives(self) -> Path:
        """``derivatives/`` of the Duan2026OmniIeeg download, next to this study's folder."""
        path = (
            self.path.parent / omni.Duan2026OmniIeeg.__name__ / "download" / "derivatives"
        )
        if not (path / "hfo_annotation").is_dir():
            raise FileNotFoundError(
                f"{path / 'hfo_annotation'}: the HFO labels ship in the Omni-iEEG "
                f"deposit; download Duan2026OmniIeeg into {path.parents[1]}"
            )
        return path

    def _author_annotations_dir(self) -> Path:
        return self._omni_derivatives() / "extra"

    def _annot_parquets(self) -> tp.Iterator[tuple[Path, str, str]]:
        """Yield ``(parquet_path, edf_name, split)`` over the official train/test split."""
        for split in ("train", "test"):
            annot_dir = self._omni_derivatives() / "hfo_annotation" / split
            for parquet_path in sorted(annot_dir.glob("*.parquet")):
                yield parquet_path, parquet_path.stem, split

    def _edf_subjects(self) -> dict[str, str]:
        """Map each annotated EDF name onto its bare participant ID."""
        mapping = json.loads(
            (self._author_annotations_dir() / "patient_2_edf.json").read_text("utf8")
        )
        return {
            edf: subject.removeprefix("sub-")
            for subject, edfs in mapping.items()
            for edf in edfs
        }

    def _participant_ch_type(self, subject: str) -> str:
        """The single iEEG type of the participant's BIDS ``_channels.tsv`` files."""
        bids_root = self._omni_derivatives().parent
        tsvs = sorted(bids_root.glob(f"sub-{subject}/**/*_channels.tsv"))
        types = {
            str(t).upper() for tsv in tsvs for t in pd.read_csv(tsv, sep="\t")["type"]
        }
        if len(types) != 1 or not types <= set(self._BIDS_TO_CH_TYPE):
            raise ValueError(
                f"sub-{subject}: {len(tsvs)} _channels.tsv in {bids_root} with types "
                f"{sorted(types)}; expected a single one of {sorted(self._BIDS_TO_CH_TYPE)}"
            )
        return self._BIDS_TO_CH_TYPE[types.pop()]

    def _annotations(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Parquet labels joined row-by-row to their CSV channel and timing."""
        edf_name = timeline["edf_file"]
        csv_dir = self._author_annotations_dir() / "csv"
        old = pd.read_csv(csv_dir / "hiroki_old_annotation.csv")
        timing = pd.concat(
            [
                pd.read_csv(csv_dir / f"{Path(edf_name).stem}.csv"),
                old[old["edf_file"] == edf_name],
            ],
            ignore_index=True,
        )
        parquet_path = (
            self._omni_derivatives()
            / "hfo_annotation"
            / timeline["split"]
            / f"{edf_name}.parquet"
        )
        labels = pd.read_parquet(parquet_path, columns=["artifact", "spike", "detector"])
        if (
            len(timing) != len(labels)
            or (timing["detector"].to_numpy() != labels["detector"].to_numpy()).any()
        ):
            raise ValueError(
                f"{edf_name}: {len(timing)} CSV rows for {len(labels)} parquet rows, or "
                f"their detectors disagree; the CSV rows (then its "
                f"hiroki_old_annotation.csv rows) must follow the parquet rows"
            )
        return labels.assign(
            channel=timing["name"].astype(str).to_numpy(),
            start=(timing["start"] / timing["freq"]).to_numpy(),
            duration=((timing["end"] - timing["start"]) / timing["freq"]).to_numpy(),
        )

    @staticmethod
    def _annotation_ch_names(ch_names: list[str]) -> dict[str, str]:
        """Map EDF channel names onto the annotations' names.

        The annotations drop the ``POL ``/``EEG `` prefix and ``-Ref`` suffix of
        sub-UCLA contacts, and name the first of the duplicated EDF labels that
        MNE suffixes ``-0``, ``-1``, ...
        """
        stripped = [re.sub(r"^(POL|EEG) |-Ref$", "", ch) for ch in ch_names]
        names = [
            s[:-2] if s.endswith("-0") and f"{s[:-2]}-1" in stripped else s
            for s in stripped
        ]
        if len(set(names)) != len(names):
            dups = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"channel names {dups} collide once normalised: {ch_names}")
        return dict(zip(ch_names, names))

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        """Read the raw EDF with channels named and typed as in the annotations."""
        raw = mne.io.read_raw_edf(
            self.path / "download" / timeline["edf_file"], preload=False, verbose=False
        )
        raw.rename_channels(self._annotation_ch_names(raw.ch_names))
        raw.set_channel_types(
            dict.fromkeys(raw.ch_names, timeline["ch_type"]), verbose="ERROR"
        )
        omni.set_hup_positions(raw, self.path, str(timeline["subject"]))
        return raw

    def _load_split_metadata(self) -> pd.DataFrame:
        """Load ``derivatives/datasplit/final_split.csv``, indexed by BIDS EDF basename.

        The index joins against :meth:`_bids_edf_name` of each parquet's stem.
        """
        csv_path = self._omni_derivatives() / "datasplit" / "final_split.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"{csv_path}: the Omni-iEEG deposit ships the official split under "
                f"derivatives/datasplit; re-run `Study.download()`"
            )
        df = pd.read_csv(csv_path)
        df["edf_basename"] = df["edf_name"].apply(lambda x: Path(x).name)
        return df.set_index("edf_basename")

    @staticmethod
    def _bids_edf_name(annot_name: str) -> str:
        """Map an annotation parquet's EDF name onto its ``final_split.csv`` key.

        The annotations keep each cohort's pre-harmonization name, so the
        re-referencing suffix and the ``openieeg`` cohort prefix have to be
        restored before the join.  Legacy ``Pt*`` sections have no BIDS
        counterpart and come back unmatched.
        """
        name = re.sub(
            r"_(bipolar_mne|bipolar|original_mne_griddep)(_10min)?\.edf$",
            ".edf",
            annot_name,
        )
        return name.replace("sub-UCLA", "sub-openieegUCLA")

    def iter_timelines(self) -> tp.Iterator[dict[str, tp.Any]]:
        """Yield one timeline per annotated recording.

        ``subject`` comes from ``patient_2_edf.json``; ``split`` from the parquet's
        folder; ``ch_type`` from the participant's BIDS ``_channels.tsv``.  The clinical columns
        of :attr:`_SPLIT_COLS` come from the recording's ``final_split.csv`` row,
        else from its participant's single row.
        """
        split_meta = self._load_split_metadata()
        edf_subjects = self._edf_subjects()
        for _, edf_name, split in self._annot_parquets():
            if edf_name not in edf_subjects:
                raise ValueError(
                    f"{edf_name}: missing from patient_2_edf.json, which should list "
                    f"every annotated recording; ask the Omni-iEEG authors for an "
                    f"up-to-date map"
                )
            subject = edf_subjects[edf_name]
            bids_name = self._bids_edf_name(edf_name)
            if bids_name in split_meta.index:
                rows = split_meta.loc[[bids_name]]
            else:
                rows = split_meta[split_meta["patient_name"] == f"sub-{subject}"]
            if len(rows) != 1:
                raise ValueError(
                    f"{edf_name} (sub-{subject}): {len(rows)} final_split.csv rows "
                    f"under edf_name {bids_name!r} or patient_name 'sub-{subject}'; "
                    f"expected one; check final_split.csv and patient_2_edf.json"
                )
            recording_meta = {
                col: v.item() if hasattr(v := rows.iloc[0][col], "item") else v
                for col in self._SPLIT_COLS
            }
            yield {
                "subject": subject,
                "split": split,
                "edf_file": edf_name,
                "ch_type": self._participant_ch_type(subject),
                **recording_meta,
            }

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        """Emit the recording's ``Ieeg`` event and one ``Hfo`` event per candidate.

        Field provenance:
            Ieeg.start           # constant: 0.0 (the recording is the timeline)
            Ieeg.filepath        # method: _load_raw on the raw EDF
            Ieeg.duration|frequency # autoload: neuralset reads the EDF
            Hfo.start|duration   # file: CSV ``start``/``end`` samples at ``freq``
            Hfo.channel          # file: CSV ``name``
            Hfo.state            # file: parquet ``artifact``/``spike``, via _label_from_row
            Hfo.detector         # file: parquet ``detector``
        """
        annot = self._annotations(timeline)
        ieeg = {
            "type": "Ieeg",
            "start": 0.0,
            "filepath": study.SpecialLoader(
                method=self._load_raw, timeline=timeline
            ).to_json(),
        }
        hfo = pd.DataFrame(
            {
                "type": "Hfo",
                "start": annot["start"],
                "duration": annot["duration"],
                "channel": annot["channel"],
                # the `artifact` column is 1 for a real HFO, despite its name
                "state": [
                    _label_from_row(int(a), int(s))
                    for a, s in zip(annot["artifact"], annot["spike"])
                ],
                "detector": annot["detector"].astype(str),
            }
        )
        return pd.concat([pd.DataFrame([ieeg]), hfo], ignore_index=True)
