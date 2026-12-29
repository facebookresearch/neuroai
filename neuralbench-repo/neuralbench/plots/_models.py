# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-model metadata (:data:`MODELS`) behind the plot constants
(:mod:`neuralbench.plots._constants`), the registry's model lists, the backbone
parameter counts (``scripts/count_model_params.py`` -> ``model_params.json``,
:func:`load_param_counts`).  Builders import torch / braindecode lazily.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import logging
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# the input shape of the task-specific braindecode models' backbone counts

_REPR_N_CHANS = 22
_REPR_N_TIMES = 256
_REPR_N_OUTPUTS = 4


# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelEntry:
    """Metadata for a single model in the NeuralBench plotting / paper stack.

    Parameters
    ----------
    name
        Display name (e.g. ``"BENDR"``), the key of every downstream constant
        (``MODEL_PARAMS``, ``MODEL_YEAR``, ``FM_DISPLAY``, ...).
    family
        ``"classic"`` for end-to-end task models, ``"foundation"`` for
        pretrained foundation models.
    device
        Recording modality the model targets.
    year
        Publication year.  ``None`` for entries (e.g. baselines) that do not
        appear in :data:`neuralbench.plots._constants.MODEL_YEAR`.
    release
        Date of the first public version (arXiv v1, else the online
        publication, or the conference month for a conference-only paper),
        ``YYYY-MM-DD`` or ``YYYY-MM``.  The plots order models by it.
    bibtex
        BibTeX citation key (used by the LaTeX tables).
    config_name
        ``brain_model_config.name`` as written in the neuralbench YAML
        configs (e.g. ``"NtBendr"``).  Used to derive
        :data:`neuralbench.plots._constants.MODEL_DISPLAY_NAMES`.
    cli_name
        Slug-style identifier used as a CLI argument and as the YAML
        filename stem in ``neuralbench/models/`` (e.g. ``"bendr"``,
        ``"shallow_fbcsp_net"``).  Used to derive
        :data:`neuralbench.registry.CLASSIC_MODELS` /
        :data:`neuralbench.registry.FM_MODELS`.
    variant
        Foundation-model variant label for the LaTeX table (e.g. ``"Base"``,
        ``"Large"``, ``"---"``).
    pretrain_strategy
        Short description of the pretraining objective (foundation only).
    pretrain_data
        Short description of the pretraining corpus (foundation only).
    architecture
        Coarse backbone family shown as a categorical dimension in the model
        scatter (e.g. ``"Convolutional"``, ``"Transformer"``).  ``None`` when
        unknown / not applicable.
    pretrain_n_subjects
        Number of subjects in the pretraining corpus (foundation only).
        ``None`` when not reported by the source paper.
    pretrain_n_hours
        Hours of signal in the pretraining corpus (foundation only).
        ``None`` when not reported by the source paper.
    fmri_space
        For fMRI models only, the representation space (e.g. ``"surface"``,
        ``"volume"``, ``"flatmap"``).  ``None`` for non-fMRI models.
    pretraining_overlap
        Set of ``neuralfetch`` study class names the model was pretrained on,
        including studies whose test subjects or examples were held out.
        Drives downstream-bar hatching (dataset exposure, not test leakage) via
        :data:`neuralbench.plots._constants.PRETRAINING_OVERLAP`.
    builder
        Zero-argument callable returning an instantiated ``nn.Module`` for
        parameter counting.  Imports are done lazily inside the callable.
    backbone_subtract
        Tuple of dotted attribute paths whose parameters are subtracted from
        the total to obtain the "backbone" count.  Empty tuple = count the
        whole model.
    param_count
        Backbone parameter count for entries without a :attr:`builder`
        (e.g. plugin entries), merged into :func:`load_param_counts`.
    eeg_only
        Keep an EEG entry out of the devices that reuse the EEG models (MEG,
        ECG), e.g. because it only resolves EEG channel names.
    """

    name: str
    family: Literal["classic", "foundation"]
    device: Literal["eeg", "meg", "fmri", "emg", "ieeg", "fnirs", "spikes"]
    bibtex: str | None = None
    year: int | None = None
    release: str | None = None
    config_name: str | None = None
    cli_name: str | None = None
    variant: str | None = None
    pretrain_strategy: str | None = None
    pretrain_data: str | None = None
    architecture: str | None = None
    pretrain_n_subjects: int | None = None
    pretrain_n_hours: float | None = None
    fmri_space: str | None = None
    pretraining_overlap: frozenset[str] | None = None
    builder: Callable[[], torch.nn.Module] | None = None
    backbone_subtract: tuple[str, ...] = field(default_factory=tuple)
    param_count: int | None = None
    eeg_only: bool = False


# ---------------------------------------------------------------------------
# Builder helpers (lazy imports)
# ---------------------------------------------------------------------------


def _make_classic_braindecode_builder(cls_name: str) -> Callable[[], torch.nn.Module]:
    def _build() -> torch.nn.Module:
        import braindecode.models as bdm

        cls = getattr(bdm, cls_name)
        return cls(
            n_chans=_REPR_N_CHANS,
            n_times=_REPR_N_TIMES,
            n_outputs=_REPR_N_OUTPUTS,
        )

    return _build


def _build_emg2qwerty() -> torch.nn.Module:
    import braindecode.models as bdm

    # ``n_chans`` must equal ``num_bands * electrodes_per_band`` (2 * 16 = 32),
    # and ``n_times`` must exceed the encoder's receptive field; 10000 matches
    # the emg/typing 5 s @ 2 kHz window.  ``final_layer`` is the CTC head and is
    # subtracted to report the backbone count.
    return bdm.EMG2QwertyNet(
        n_chans=32,
        n_times=10000,
        n_outputs=99,
    )


def _build_vemg2pose() -> torch.nn.Module:
    import braindecode.models as bdm

    # 16 EMG channels at 2 kHz over the paper's 5 s evaluation window.
    return bdm.VEMG2Pose(
        n_chans=16,
        n_times=10000,
        n_outputs=20,
        sfreq=2000.0,
    )


def _build_simpleconv_time_agg() -> torch.nn.Module:
    import torch

    from neuraltrain.models.common import ChannelMerger, FourierEmb, Mlp
    from neuraltrain.models.simpleconv import SimpleConvTimeAgg

    config = SimpleConvTimeAgg(
        hidden=320,
        depth=4,
        linear_out=False,
        kernel_size=3,
        dilation_period=5,
        skip=True,
        glu=2,
        glu_context=1,
        gelu=True,
        batch_norm=True,
        merger_config=ChannelMerger(
            n_virtual_channels=270,
            fourier_emb_config=FourierEmb(
                n_freqs=None,
                total_dim=2000,
                n_dims=3,
            ),
            dropout=0.2,
            embed_ref=False,
        ),
        initial_linear=270,
        backbone_out_channels=512,
        time_agg_out="linear",
        output_head_config=Mlp(hidden_sizes=[-1]),
    )
    model = config.build(
        n_spatial_locations=_REPR_N_CHANS,
        n_outputs=_REPR_N_OUTPUTS,
    )
    # Materialize lazy layers via a forward pass.
    with torch.no_grad():
        model.eval()
        x = torch.randn(1, _REPR_N_CHANS, _REPR_N_TIMES)
        pos = torch.randn(1, _REPR_N_CHANS, 3)
        model(x, channel_positions=pos)
    return model


_FNIRS_CH_NAMES = [f"S{i}_D{i} {chromo}" for chromo in ("hbo", "hbr") for i in range(24)]
_FNIRS_N_TIMES = 150  # 30 s at 5 Hz


def _make_fnirs_braindecode_builder(
    cls_name: str, n_times: int = _FNIRS_N_TIMES, sfreq: float = 5.0, **kwargs: object
) -> Callable[[], torch.nn.Module]:
    """*kwargs*: the ``brain_model_config.kwargs`` of the model's yaml."""

    def _build() -> torch.nn.Module:
        import braindecode.models as bdm

        return getattr(bdm, cls_name)(
            n_chans=len(_FNIRS_CH_NAMES),
            n_times=n_times,
            n_outputs=_REPR_N_OUTPUTS,
            chs_info=[{"ch_name": name} for name in _FNIRS_CH_NAMES],
            sfreq=sfreq,
            **kwargs,
        )

    return _build


def _build_bendr() -> torch.nn.Module:
    import braindecode.models as bdm

    # Architectural instantiation only (no pretrained-weight loading): the
    # parameter count is independent of loaded weights, and the
    # "braindecode-bendr" checkpoint has 20-channel input weights that would
    # mismatch n_chans=19 under recent braindecode versions. The benchmark's
    # actual config uses the 19-channel input via the wrapper-level channel
    # adapter, which is what this counts (the encoder's 19-channel input
    # weights only differ from the 20-channel checkpoint by 1,536 params).
    return bdm.BENDR(
        n_chans=19,
        n_times=1536,
        n_outputs=1,
        final_layer=False,
    )


def _build_biot() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.BIOT.from_pretrained(
        "braindecode/biot-pretrained-six-datasets-18chs",
        n_times=1000,
        return_feature=True,
    )


def _build_labram() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.Labram.from_pretrained(
        "braindecode/labram-pretrained",
        n_times=3000,
        n_chans=128,
        n_outputs=0,
    )


def _build_cbramod() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.CBraMod.from_pretrained(
        "braindecode/cbramod-pretrained",
        return_encoder_output=True,
    )


def _build_reve() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.REVE.from_pretrained(
        "brain-bzh/reve-base",
        n_chans=_REPR_N_CHANS,
        n_times=_REPR_N_TIMES,
        n_outputs=2,
    )


def _build_luna() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.LUNA(
        n_chans=_REPR_N_CHANS,
        n_times=_REPR_N_TIMES,
        n_outputs=1,
        patch_size=40,
        num_queries=6,
        embed_dim=96,
        depth=10,
        num_heads=2,
        mlp_ratio=4.0,
        drop_path=0.1,
    )


def _build_axon() -> torch.nn.Module:
    import braindecode.models as bdm

    return bdm.AXON(
        n_chans=1, chs_info=[{"ch_name": "Cz"}], n_times=_REPR_N_TIMES, n_outputs=2
    )


# ---------------------------------------------------------------------------
# Pretraining corpora (ModelEntry.pretraining_overlap), checked against each paper
# ---------------------------------------------------------------------------

# TUEG, the superset of every labeled TUH subset (BENDR, CBraMod, CodeBrain, EEG-DINO)
_PT_TUEG = frozenset(
    {
        "Lopez2017Tuab",
        "Hamid2020Tuar",
        "Harati2015Tuev",
        "Veloso2017Tuep",
        "Shah2018Tusz",
        "VonWeltin2017Tusl",
    }
)
# TUH subsets; TUAB/TUEV left out, patient filtering unverified
_PT_LABRAM = frozenset(
    {
        "Schalk2004Bci2000",
        "Hamid2020Tuar",
        "Veloso2017Tuep",
        "Shah2018Tusz",
        "VonWeltin2017Tusl",
        "Detti2020Eeg",
    }
)
# BIOT: TUAB/TUEV train splits only (run_supervised_pretrain.py)
_PT_BIOT = frozenset(
    {
        "Dan2023Bids",
        "Lopez2017Tuab",
        "Harati2015Tuev",
    }
)
# LUNA: only TUAB patients filtered (BioFoundation make_tueg_bipolar.py)
_PT_LUNA = frozenset(
    {
        "Hamid2020Tuar",
        "Harati2015Tuev",
        "Detti2020Eeg",
    }
)
# REVE: downstream recordings excluded, patients' other sessions kept
_PT_REVE = frozenset(
    {
        "Lopez2017Tuab",
        "Hamid2020Tuar",
        "Harati2015Tuev",
        "Veloso2017Tuep",
        "Shah2018Tusz",
        "VonWeltin2017Tusl",
        "Detti2020Eeg",
        "Shirazi2024Hbn",
        "Barachant2012Robust",
        "Cho2017Supporting",
        "Dreyer2023Large",
        "Faller2012Autocalibration",
        "Guger2009How",
        "Kalunga2016Online",
        "Korczowski2019BrainBi2014A",
        "Korczowski2019BrainBi2014B",
        "Korczowski2019BrainBi2015A",
        "Korczowski2019BrainBi2015B",
        "Lee2019EegErp",
        "Lee2019EegMi",
        "Lee2019EegSsvep",
        "Leeb2007Brain",
        "Liu2024Eeg",
        "Nakanishi2015Comparison",
        "Ofner2017Upper",
        "Ofner2017UpperExecution",
        "Riccio2013Attention",
        "Scherer2015Individually",
        "Schirrmeister2017Deep",
        "Shin2017OpenA",
        "Shin2017OpenB",
        "Sosulski2019Electroencephalogram",
        "Yi2014Evaluation",
        "Zhou2016Fully",
        "Hoffmann2008Efficient",
        "Arico2014Influence",
        "Khan2022Nmt",
        "VanDijk2022Two",
        "Gifford2022Large",
        "Grootswagers2022Human",
        "Grootswagers2024Mapping",
        "Daly2020Neural",
        "Accou2024Sparrkulee",
    }
)

#: GeoNIRS-Base's 8 pretraining datasets (Supplementary Table 1, "Type-I(a)")
_PT_GEONIRS_BASE = frozenset(
    {
        "Ds006459",
        "Ds006460",
        "Moffat2026Longitudinal",
        "Ds007473",
        "Fogarty2025Functional",
        "Yucel2025Quantifying",
        "Ds007719",
        "Ds007714",
        "Dubois2024Reliability",
    }
)


#: Brain Treebank, which BaRISTA, PopT and BrainBERT (before its release) pretrain on
_PT_BRAIN_TREEBANK = frozenset({"Wang2024Brain"})
#: Universal Brain Model's pretraining studies (every device)
_PT_UNIVERSAL_BRAIN = frozenset(
    """
    Accou2024Sparrkulee Acqualagna2013Gaze AiIsOutThere2026Example AlRoumi2023BrainMeg
    Alagapan2019Network Albrecht2019Increased Alvarez2022Haaglanden
    Andrzejak2001Indications Andrzejak2012Nonrandomness Angrick2024Online
    Arico2014Influence Asman2021Unsupervised Bandt2017Impact Barborica2021Extracting
    Bel2026PetitListen Bel2026PetitRead Bellec2024Mario Bellec2024Shinobi
    Berezutskaya2022Open Bernabei2022Normative Bickel2022Hbml Boran2019High
    Boran2022Persistent Bougou2023Human Bougou2025Mesoscale Bratu2021Network
    Brennan2019Hierarchical Brinkmann2016Crowdsourcing Broderick2018Electrophysiological
    CabreraCastillos2023BurstCvep100 CabreraCastillos2023BurstCvep40
    CabreraCastillos2023BurstVep100 CabreraCastillos2023BurstVep40 Cai2022Brainquake
    Caldwell2020Signal Carlton2026Surface Carzaniga2025Foundation Cattan2018Eeg
    Cattan2019Dataset Cattan2019Passive Cavanagh2019Erps Cerrahoglu2025Neural
    Chang2019Bold5000 Cho2017Supporting Choi2026Cortical Choi2026CorticalLfp
    Chopra2024Transdiagnostic Cimbalnik2022Intracranial Cimbalnik2025Human Cowan2025Cell
    Cox2026Ieeg Creery2022Electrophysiological Crell2024Handwritten Daly2020Neural
    Das2022Spontaneous Daume2024Control Demuru2022PracticalIntraoperative
    Demuru2022PracticalLongterm Detti2020Eeg Diesburg2021Cortico
    Dimakopoulos2022Information Dimakopoulos2023Low Dold2025Dareplane Dreyer2026Proteus
    Ds000003Fslr Ds000117 Ds000140Fslr Ds000158Fslr Ds000201Fslr
    Ds000246 Ds000247 Ds002312 Ds002550 Ds002712 Ds002761 Ds002766Fslr Ds002843Fslr
    Ds002908 Ds003346Fslr Ds003352 Ds003392 Ds003481Fslr Ds003483 Ds003688Fslr Ds003694
    Ds003701Fslr Ds003703 Ds003798Fslr Ds003823Fslr Ds003922 Ds004012 Ds004024Fslr
    Ds004044Fslr Ds004078Fslr Ds004107 Ds004169Fslr Ds004276 Ds004285Fslr Ds004299Fslr
    Ds004466Fslr Ds004514 Ds004541 Ds004544Fslr Ds004636Fslr Ds004711Fslr Ds004830
    Ds004856Fslr Ds004884Fslr Ds004965Fslr Ds005016Fslr Ds005026Fslr Ds005065
    Ds005123Fslr Ds005127Fslr Ds005191Fslr Ds005241 Ds005256Fslr Ds005261 Ds005270Fslr
    Ds005279 Ds005346 Ds005405Fslr Ds005449Fslr Ds005713Fslr Ds005747Fslr Ds005776
    Ds005777 Ds005896Fslr Ds005901Fslr Ds005929 Ds005947Fslr Ds005963 Ds006012
    Ds006131Fslr Ds006148Fslr Ds006334 Ds006459 Ds006460 Ds006576Fslr
    Ds006629 Ds006720 Ds007286Fslr Ds007354Fslr Ds007393Fslr Ds007473 Ds007474Fslr
    Ds007522Fslr Ds007694Fslr Ds007714 Ds007719 Ds007763 Ds007857Fslr Ds007870 Ds008017
    Ds008462 Ds008725 Ds008798 Ds008894 Duan2013Differential
    Duan2025Electrophysiological Dubois2024Reliability Fadeev2024Attenuated
    Fadeev2026Meg Falach2024Annotated Faller2012Autocalibration Fang2024Involvement
    FazliBesheli2024High Fedele2021Dataset Fehner2026Visual Feng2026Dataset
    Fischer2018Alternating Frauscher2018Atlas Frauscher2018High Fuglsang2017Noise
    Gao2023Short Garcia2020Time Gerber2016Nonsinusoidal Ghassemi2018You
    Ghita2026Negative Gifford2022Large Gifford2025AlgonautsBold Gifford2026Large
    Gimple2025Decoding Goldblum2026Implantable Groen2022Temporal Grootswagers2022Human
    Grootswagers2024Mapping Groppe2015Episurg GrosseWentrup2009Beamforming
    Grundler2009Task Guevara2024Parkinson Guger2009How Gwilliams2022Neural
    Habersetzer2025Megscans Hamilton2024Wired Hanke2016StudyForrest
    Hatano2026InternalPart1 Hatano2026InternalPart2 Hatano2026InternalPart3 Haufe2011Eeg
    He2020Subthalamic He2021Closed He2021Gait He2024Cortico Hebart2023ThingsBold
    Hebart2023ThingsMeg Hermes2015Stimulus Hermes2025Hierarchical Herrema2024Catfr1
    Herrema2024Catfr2 Herrema2024Catfr3 Herrema2024Fr1 Herrema2024Fr2 Herrema2024Fr3
    Herrema2024Pal1 Herrema2024Pal2 Herrema2024Pyfr Herrema2024Repfr1 Herrema2024Yc1
    Herrema2024Yc2 Hinss2021Open Hohne2011Novel Holdgraf2016Rapid Hollenstein2018Zuco
    Hoy2023Asymmetric Hoy2024Beta Huang2023Electrical Huang2024Carla Huang2024Theta
    Hubner2016Eeg Hubner2017Learning Huth2012Continuous Imtiaz2026Multimodal
    Interaxon2026Muse Isaev2024Multiple Jacques2026Concurrent Jao2023Eeg
    Jelsma2025Structural Jensen2023Motor Jensen2025Seeg Johnson2018Dynamic
    Johnson2023Rapid Jonas2016Face Kahana2024Penn Kalinova2026Temporal Kalunga2016Online
    Kang2018Prediction Kanno2025Dynamic Kappenman2021ErpErn Kappenman2021ErpLrp
    Kappenman2021ErpMmn Kappenman2021ErpN170 Kappenman2021ErpN400 Kauvar2025Conserved
    Kaya2018Large Khan2022Nmt Khan2025Neural Kitazawa2025Visualization Kleen2021Accuracy
    Klocke2024Supraspinal Kochi2025Whole Kocsis2023Immediate Koessler2023Intracerebral
    Kojima2024ReplicationA Kojima2024ReplicationB Korczowski2019BrainBi2014A
    Korczowski2019BrainBi2014B Korczowski2019BrainBi2015A Korczowski2019BrainBi2015B
    Kragel2021Rapid Kragel2025Closed Kuroda2025Localization LarsonPrior2013AddingRest
    LarsonPrior2013AddingStoryMath LarsonPrior2013AddingWorkingMemory Lee2019EegErp
    Lee2019EegMi Lee2019EegSsvep Leeb2007Brain Leriche2025Pcs Lesser2019Cognitive
    Levy2026NoninvasiveEeg Levy2026NoninvasiveMeg Li2022Petit Lin2025Somatomotor
    Lin2025SomatomotorEeg Litt2019Intracranial Litvak2011Resting Liu2020Stable
    Liu2022Comparing Liu2022StudyForrest Liu2024Eeg Liu2024Eeg2video
    Liuzzi2021Magnetoencephalographic Lochy2018Selective LopezCaballero2024Source
    Louie2026Adaptive Lu2026Intracranial Lurie2022Human Mai2024Acoustic
    Man2024Temporally Mantegna2026Libribrain100 Martinez2020Seizure
    MartinezCagigal2023Dataset MartinezCagigal2024Dataset McNabb2025Wand
    Melland2023Attractor Merk2022Electrocorticography Mihai2025Multi Mikulan2025Dataset
    Miles2026Developmental Miller2021Basis Miltiadous2023Dice MindSentences2025
    Mirpour2026Linking Mishra2021Dataset Mishra2025Hippocampal Momenian2024PetitEeg
    Mumtaz2018Machine Murphy2016Contributions Nakanishi2015Comparison Ngo2020Sleep
    Nieuwland2018Large Nm000175 Nm000637 Nm000638 Nm000644 Nm000645 Nm000646 Nm000647
    Nm000655 Nm000660 Nm000661 Nm000662 Nm000663 Nm000667 Nm000668 Nm000670 Nm000671
    Nm000678 Nm000679 Nm000684 Nm000690 Nm000691 Nm000692 Nm000693 Nm000694 Nm000696
    Nm000699 Nm000700 Nm000711 Nm000715 Nm000716 Nm000717 Nm000718 Nm000721 Nm000733
    Nm000736 Nm000740 Nm000743 Nm000746 Nm000750 Nm000762 Nm000766 Nm000772 Nm000775
    Nm000778 Nm000779 Nm000781 Nm000783 Nm000791 Nm000804 Nm000887 Nm000912 Nm000913
    Nm000920 Nm000926 Nm000931 Nm000932 Nm000935 Nm000936 Noor2026Localizing
    Nugent2022NimhAirpuff Nugent2022NimhGonogo Nugent2022NimhHariri
    Nugent2022NimhOddball Nugent2022NimhRest Obeid2016Tueg Oehrn2024Chronic
    Ofner2017UpperExecution Ofner2019Attempted Oikonomou2016ComparativeA
    Oikonomou2016ComparativeB Oikonomou2016ComparativeC OjedaValencia2023Signatures
    Ojemann2026Multi Omelyusik2026Frontotemporal Opri2019Functional
    Ottenhoff2023Decoding Ottenhoff2025Decoding Ozdogan2025LibriBrain
    Pahwa2015Optimizing Panchavati2026Distinct Pang2025Interictal
    PardoValencia2023Oscillatory Pattnaik2023Seizure Pattnaik2023SeizureProcessed
    Pattnaik2025Normative Paulk2022Local Perry2021Ccep Peterson2022Ajile12
    Piastra2024How Pirrung2025Hypoactivation Poldrack2016Phenome Provenza2021Long
    Pulferer2022Continuous Qin2023Predictability Qiu2026Ieeg Ramayya2025Human
    Rao2018Direct Rassoulou2024Exploring Rathee2021Magnetoencephalography Regev2018Human
    Reichert2020Impact Ren2019Redaction Revers2022Decoding Rockhill2022Intracranial
    Rockhill2023Stereo Rockhill2024Investigating Romani2025Brainform Saggio2020Taxonomy
    Sakakura2023Developmental Sakakura2024Dynamic Satish2026Subjective Sato2026Thousand
    Scafa2026Activity Schaeff2012Exploring Schalk2004Bci2000 Scherer2012Brain
    Schirrmeister2017Deep Schmidt2023Home Schoffelen2019TwoListen Schoffelen2019TwoRead
    Schreuder2010New Schwarz2020Analyzing Seedat2025Open Seger2023Memory
    Seger2025Precise Shen2019Deep Sherman2023Intracranial Shin2017OpenA Shin2017OpenB
    Shin2018Eyes Shirazi2024Hbn Shirvalkar2023First Si2017Cooperative
    Singer2023SpatiotemporalMeg Singh2021Timing Sinha2026Pennepi Soh2026Cortico
    Sosulski2019Electroencephalogram StLaurent2025Cneuromod Stacey2023Michigan
    Starkweather2026Rapid Staveland2026Cortical Stieger2021Continuous Stillova2015Role
    Stoll2025Auditory Sundrani2025Deep Tangermann2012Review Taquet2023Synchronization
    Teichmann2022Nature Thenaisie2022Principles Thielen2015Broad Tian2026Task
    Torrecillos2018Modulation Treder2011Gaze Treder2014Decoding Treder2021Hippocampus
    Ueda2024Cortical Ueda2025Millisecond Vaineau2018Brain Vakilna2025Time
    VanBlooijs2023Developmental VanBlooijs2024Effect VanDenBoom2025Erdetect
    VanDijk2022Two VanEssen2012HumanMovie VanVeen2019Building Vansteensel2010Brain
    Vansteensel2016Fully Verwoert2022Dataset Verwoert2025Speechtargets
    Volfart2020Neurophysiological Wagenaar2015CollaboratingMayo
    Wagenaar2015CollaboratingMicro Wagenaar2015CollaboratingPenn
    Wagenaar2015CollaboratingShort Wang2022SynchronizedMeg Wang2023Delineating
    Wang2024Brain Wang2025Drelzsh Wang2025PetitEeg Wang2026Week Weger2025Insular
    Weiss2022Delta Wen2018Neural Wessel2019Non Wiest2022Subthalamic Wiest2023Aperiodic
    Wilson2023Eeg Wise2021ModelMeg Won2022Eeg Wu2026Biophysically Xiao2026Pkueeg
    Xu2024Seeg Yeh2020Waveform Yi2014Evaluation YilmazBalban2021Human Yoo2026Emotion
    Yucel2025Quantifying Zada2025Podcast Zhang2024Chisco Zhang2025Self Zhang2026Fine
    Zhang2026LargeEeg Zhang2026LargeMeg Zheng2024Theta Zubair2026Eye
    """.split()
)

#: DIVER-1's public pretraining corpora (Table 3): iEEG AJILE12; scalp TUEG and HBN
#: (NCHSDB and PEERS are not NeuralBench studies)
_PT_DIVER1 = frozenset(
    {"Peterson2022Ajile12", "Shirazi2024Hbn", "Shirazi2024HbnVideo"} | _PT_TUEG
)


_BRAINOMNI: dict[str, Any] = dict(
    name="BrainOmni",
    family="foundation",
    year=2025,
    release="2025-05-18",
    bibtex="xiao2025brainomni",
    config_name="NtBrainOmni",
    variant="Base",
    pretrain_strategy="VQ tokenizer + masked token prediction",
    pretrain_data=r"EEG + MEG, ${\sim}$2.7K h",
    architecture="Transformer",
    pretraining_overlap=frozenset(
        {
            "Shirazi2024Hbn",
            "Shirazi2024HbnVideo",
            "Armeni2022Ten",
            "Gwilliams2022Neural",
            "Hebart2023ThingsMeg",
        }
    ),
    param_count=31836992,
)

_BRAINOF: dict[str, Any] = dict(
    name="Brain-OF",
    family="foundation",
    year=2026,
    release="2026-02-26",
    bibtex="guo2026brainof",
    config_name="NtBrainOF",
    variant="Base",
    pretrain_strategy="Masked temporal-frequency modeling",
    pretrain_data="fMRI + EEG + MEG, 37 datasets",
    architecture="Transformer",
    pretrain_n_subjects=32278,
    # TUEG (filtered of the TUAB evaluation subjects), PhysioNet MI, FACED,
    # TDBRAIN, SEED-DV, HCP-YA MEG and fMRI (rest and task), MOUS MEG rest, WAND,
    # ABIDE I and II and UCLA CNP, rest and task (configs/BrainOF_Base_Pretraining.yaml,
    # dataset_maker/make_UCLA_CNP.py); ADHD-200 is a downstream set
    pretraining_overlap=_PT_TUEG
    | {
        "Schalk2004Bci2000",
        "Chen2023Large",
        "VanDijk2022Two",
        "Liu2024Eeg2video",
        "LarsonPrior2013AddingMotor",
        "LarsonPrior2013AddingStoryMath",
        "LarsonPrior2013AddingWorkingMemory",
        "McNabb2025Wand",
        "Schoffelen2019TwoRest",
        "VanEssen2012HumanRest",
        "VanEssen2012HumanTask",
        "DiMartino2014Autism",
        "Poldrack2016Phenome",
    },
    param_count=47538744,
)

#: One joint iEEG/EEG checkpoint.  The iEEG entry predates the EEG one and keeps
#: the plain ``diver1`` name, and with it its cached results.
_DIVER1: dict[str, Any] = dict(
    name="DIVER-1",
    family="foundation",
    year=2025,
    release="2025-12-22",
    bibtex="han2025diver1",
    config_name="NtDiver1",
    variant="1s-Small",
    pretrain_strategy="Multi-domain masked reconstruction",
    pretrain_data="AJILE12 + private ECoG/sEEG, scalp EEG",
    architecture="Transformer",
    pretraining_overlap=_PT_DIVER1,
    param_count=50640964,
)


def _fnirs_entry(
    name: str,
    family: Literal["classic", "foundation"],
    year: int,
    release: str,
    architecture: str,
) -> ModelEntry:
    return ModelEntry(
        name=name,
        family=family,
        device="fnirs",
        year=year,
        release=release,
        config_name=name,
        cli_name=name.lower(),
        architecture=architecture,
    )


# ---------------------------------------------------------------------------
# The registry, year-sorted within each (family, device) group: the paper tables'
# row order (the plots sort by release date)
# ---------------------------------------------------------------------------

MODELS: list[ModelEntry] = [
    # Task-specific EEG/MEG models, year-sorted.
    ModelEntry(
        name="ShallowFBCSPNet",
        family="classic",
        device="eeg",
        year=2017,
        release="2017-03-15",
        bibtex="schirrmeister2017deep",
        config_name="ShallowFBCSPNet",
        cli_name="shallow_fbcsp_net",
        architecture="Convolutional",
        builder=_make_classic_braindecode_builder("ShallowFBCSPNet"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="Deep4Net",
        family="classic",
        device="eeg",
        year=2017,
        release="2017-03-15",
        bibtex="schirrmeister2017deep",
        config_name="Deep4Net",
        cli_name="deep4net",
        architecture="Convolutional",
        builder=_make_classic_braindecode_builder("Deep4Net"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="EEGNet",
        family="classic",
        device="eeg",
        year=2018,
        release="2016-11-23",
        bibtex="lawhern2018eegnet",
        config_name="EEGNet",
        cli_name="eegnet",
        architecture="Convolutional",
        builder=_make_classic_braindecode_builder("EEGNet"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="BDTCN",
        family="classic",
        device="eeg",
        year=2020,
        release="2020-02-11",
        bibtex="gemein2020bdtcn",
        config_name="BDTCN",
        cli_name="bdtcn",
        architecture="Convolutional",
        builder=_make_classic_braindecode_builder("BDTCN"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="EEGConformer",
        family="classic",
        device="eeg",
        year=2022,
        release="2022-12-16",
        bibtex="song2022eegconformer",
        config_name="EEGConformer",
        cli_name="eegconformer",
        architecture="Transformer",
        builder=_make_classic_braindecode_builder("EEGConformer"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="ATCNet",
        family="classic",
        device="eeg",
        year=2022,
        release="2022-08-09",
        bibtex="altaheri2022atcnet",
        config_name="ATCNet",
        cli_name="atcnet",
        architecture="Transformer",
        builder=_make_classic_braindecode_builder("ATCNet"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="SimpleConvTimeAgg",
        family="classic",
        device="eeg",
        year=2022,
        release="2022-08-25",
        bibtex="defossez2022decoding",
        config_name="SimpleConvTimeAgg",
        cli_name="simpleconv_time_agg",
        architecture="Convolutional",
        builder=_build_simpleconv_time_agg,
        backbone_subtract=("output_head",),
    ),
    ModelEntry(
        name="CTNet",
        family="classic",
        device="eeg",
        year=2024,
        release="2024-08-30",
        bibtex="zhao2024ctnet",
        config_name="CTNet",
        cli_name="ctnet",
        architecture="Transformer",
        builder=_make_classic_braindecode_builder("CTNet"),
        backbone_subtract=("final_layer",),
    ),
    # Task-specific EMG model (emg/typing CTC task).
    ModelEntry(
        name="EMG2QwertyNet",
        family="classic",
        device="emg",
        year=2024,
        release="2024-10-26",
        bibtex="sivakumar2024emg2qwerty",
        config_name="EMG2QwertyNet",
        cli_name="emg2qwerty",
        architecture="Convolutional",
        builder=_build_emg2qwerty,
        backbone_subtract=("final_layer",),
    ),
    # Task-specific EMG model (emg/pose regression task).
    ModelEntry(
        name="VEMG2Pose",
        family="classic",
        device="emg",
        year=2024,
        release="2024-12-02",
        bibtex="salter2024emg2pose",
        config_name="VEMG2Pose",
        cli_name="vemg2pose",
        builder=_build_vemg2pose,
        backbone_subtract=("final_layer",),
    ),
    # fMRI baselines. Backbone counts without the task head, at NB-fMRI's default
    # input: fsaverage5 (20,484 vertices) over an 8-s window at 1 Hz (8 TRs).
    ModelEntry(
        name="FmriLinear",
        family="classic",
        device="fmri",
        config_name="FmriLinear",
        cli_name="fmri_linear",
        architecture="Linear",
        param_count=0,  # no backbone: its one linear layer is the task head
    ),
    ModelEntry(
        name="FmriMlp",
        family="classic",
        device="fmri",
        config_name="FmriMlp",
        cli_name="fmri_mlp",
        architecture="MLP",
        param_count=2655877,  # 20,484 vertices -> 128, then 2 residual blocks (fMRI defaults)
    ),
    ModelEntry(
        name="SiT",
        family="classic",
        device="fmri",
        year=2022,
        release="2022-03-30",
        bibtex="dahan2022surface",
        config_name="SiTConfig",
        cli_name="sit",
        architecture="Transformer",
        fmri_space="surface",
        param_count=5564544,  # 160 patches of 153 vertices x 8 TRs; 12 layers, width 192
    ),
    ModelEntry(
        name="MS-SiT",
        family="classic",
        device="fmri",
        year=2024,
        release="2023-03-21",
        bibtex="dahan2024multiscale",
        config_name="MSSiTConfig",
        cli_name="ms_sit",
        architecture="Transformer",
        fmri_space="surface",
        param_count=25354134,  # 2 x 5,120 patches of 6 vertices x 8 TRs; 4 stages, width 96 to 768
    ),
    # Task-specific fNIRS models (braindecode), year-sorted.
    ModelEntry(
        name="fNIRS-CNN1D",
        family="classic",
        device="fnirs",
        year=2018,
        release="2017-09-14",
        bibtex="trakoolwilaiwan2018cnn",
        config_name="FNIRSCNN1D",
        cli_name="fnirs_cnn1d",
        architecture="Convolutional",
        builder=_make_fnirs_braindecode_builder("FNIRSCNN1D"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="fNIRS-T",
        family="classic",
        device="fnirs",
        year=2022,
        release="2022-01-05",
        bibtex="wang2022fnirst",
        config_name="NtFnirsT",
        cli_name="fnirs_transformer",
        architecture="Transformer",
        builder=_make_fnirs_braindecode_builder("FNIRST"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="fNIRS-PreT",
        family="classic",
        device="fnirs",
        year=2022,
        release="2022-01-05",
        bibtex="wang2022fnirst",
        config_name="NtFnirsPreT",
        cli_name="fnirs_pret",
        architecture="Transformer",
        builder=_make_fnirs_braindecode_builder("FNIRSPreT"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="fNIRSNet",
        family="classic",
        device="fnirs",
        year=2023,
        release="2023-11-07",
        bibtex="wang2023fnirsnet",
        config_name="FNIRSNet",
        cli_name="fnirsnet",
        architecture="Convolutional",
        builder=_make_fnirs_braindecode_builder(
            "FNIRSNet", n_dhr_filters=8, n_pw_filters=16
        ),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="fNIRS4D",
        family="classic",
        device="fnirs",
        year=2026,
        release="2026-05-15",
        bibtex="wang2026fnirs4d",
        config_name="NtFnirs4D",
        cli_name="fnirs4d",
        architecture="State space",
        builder=_make_fnirs_braindecode_builder("FNIRS4D"),
        backbone_subtract=("final_layer",),
    ),
    # Foundation models, year-sorted.
    ModelEntry(
        name="BENDR",
        family="foundation",
        device="eeg",
        year=2021,
        release="2021-01-28",
        bibtex="kostas2021bendr",
        config_name="NtBendr",
        cli_name="bendr",
        variant="---",
        pretrain_strategy="Contrastive (wav2vec 2.0-style)",
        pretrain_data="TUEG",
        architecture="Transformer",
        pretraining_overlap=_PT_TUEG,
        builder=_build_bendr,
        backbone_subtract=(),
    ),
    ModelEntry(
        name="BIOT",
        family="foundation",
        device="eeg",
        year=2023,
        release="2023-05-10",
        bibtex="yang2023biot",
        config_name="BIOT",
        cli_name="biot",
        variant="---",
        pretrain_strategy="Contrastive + reconstruction",
        pretrain_data="6 datasets",
        architecture="Transformer",
        pretraining_overlap=_PT_BIOT,
        builder=_build_biot,
        backbone_subtract=("final_layer", "classifier", "head"),
    ),
    ModelEntry(
        name="LaBraM",
        family="foundation",
        device="eeg",
        year=2024,
        release="2024-05-29",
        bibtex="jiang2024labram",
        config_name="NtLabram",
        cli_name="labram",
        variant="Base",
        pretrain_strategy="VQ-VAE masked prediction",
        pretrain_data=r"16 datasets, ${\sim}$2.5K h",
        architecture="Transformer",
        pretrain_n_hours=2500,
        pretraining_overlap=_PT_LABRAM,
        builder=_build_labram,
        backbone_subtract=(),
    ),
    ModelEntry(
        name="CBraMod",
        family="foundation",
        device="eeg",
        year=2025,
        release="2024-12-10",
        bibtex="wang2025cbramod",
        config_name="CBraMod",
        cli_name="cbramod",
        variant="---",
        pretrain_strategy="Masked patch reconstruction",
        pretrain_data="TUEG",
        architecture="Transformer",
        pretraining_overlap=_PT_TUEG,
        builder=_build_cbramod,
        backbone_subtract=("final_layer", "classifier", "head"),
    ),
    ModelEntry(
        name="LUNA",
        family="foundation",
        device="eeg",
        year=2025,
        release="2025-10-25",
        bibtex="doner2025luna",
        config_name="NtLunaLarge",
        cli_name="luna",
        variant="Large",
        pretrain_strategy="Contrastive + MAE",
        pretrain_data="TUEG + Siena",
        architecture="Transformer",
        pretraining_overlap=_PT_LUNA,
        builder=_build_luna,
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="REVE",
        family="foundation",
        device="eeg",
        year=2025,
        release="2025-10-24",
        bibtex="elouahidi2025reve",
        config_name="NtReve",
        cli_name="reve",
        variant="Base",
        pretrain_strategy="Masked autoencoding",
        pretrain_data=r"92 datasets, ${\sim}$60K h",
        architecture="Transformer",
        pretrain_n_subjects=25000,
        pretrain_n_hours=60000,
        pretraining_overlap=_PT_REVE,
        builder=_build_reve,
        backbone_subtract=("final_layer",),
    ),
    # Additional braindecode fNIRS classic architectures
    _fnirs_entry("FNIRSStatNet", "classic", 2016, "2016-01", "MLP"),
    _fnirs_entry("FNIRSLSTM", "classic", 2020, "2020-01", "Recurrent"),
    _fnirs_entry("FNIRSMLP", "classic", 2023, "2023-01", "MLP"),
    _fnirs_entry("FNIRSGCN", "classic", 2023, "2023-01", "Graph"),
    ModelEntry(
        name="AXON",
        family="foundation",
        device="eeg",
        year=2026,
        release="2026-09-08",
        bibtex="jain2026axon",
        config_name="NtAxon",  # no cli_name: run with -m axon, not in -m all
        variant="Base",
        pretrain_strategy="Masked autoencoding",
        pretrain_data="TUEG + I-CARE + 2 private sets",
        architecture="Transformer",
        pretrain_n_subjects=21000,  # paper Table 5 (TUEG, I-CARE rounded)
        pretrain_n_hours=61000,
        # all of TUEG; I-CARE and its two internal sets are in no NeuralBench task
        pretraining_overlap=_PT_TUEG,
        builder=_build_axon,
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="Jung-MAE",
        family="foundation",
        device="fnirs",
        year=2025,
        release="2025-02",
        bibtex="jung2025mae",
        config_name="JungMae",
        cli_name="jung_mae",
        variant="Base",
        pretrain_strategy="Masked autoencoding",
        pretrain_data="fNIRS, 8 datasets",
        pretrain_n_subjects=443,  # GeoNIRS-Base's corpus, as for GeoNIRS
        architecture="Transformer",
        # GeoNIRS-Base's corpus, per jung_mae.pt's first release (GeoNIRS ae767aa)
        pretraining_overlap=_PT_GEONIRS_BASE,
        builder=_make_fnirs_braindecode_builder("JungMAE"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="GeoNIRS",
        family="foundation",
        device="fnirs",
        year=2026,
        release="2026-10-13",
        bibtex="li2026geonirs",
        config_name="GeoNirs",
        cli_name="geonirs",
        variant="Base",
        pretrain_strategy="Masked cross-chromophore reconstruction",
        pretrain_data="fNIRS, 8 datasets",
        architecture="Transformer",
        pretrain_n_subjects=443,  # Supplementary Table 1, Type-I(a)
        pretraining_overlap=_PT_GEONIRS_BASE,
        # the encoder: the HbO <-> HbR pretraining decoders never run on the features
        builder=_make_fnirs_braindecode_builder("GeoNIRS"),
        backbone_subtract=("final_layer",),
    ),
    ModelEntry(
        name="MtReNIRS",
        family="foundation",
        device="fnirs",
        year=2026,
        release="2026-10-26",
        bibtex="chae2026mtrenirs",
        config_name="NtMtReNirs",
        cli_name="mtrenirs",
        variant="Base",
        pretrain_strategy="Masked reconstruction",
        pretrain_data=r"fNIRS, ${\sim}$565 h",
        architecture="Transformer",
        pretrain_n_subjects=266,  # subject-dataset entries of its 12 datasets
        pretrain_n_hours=565.1,
        # the 9 of its 12 pretraining datasets (MODEL_CARD.md 4.1) with a study class
        pretraining_overlap=frozenset(
            {
                "Ajra2026Multimodal",
                "Duwadi2026Decoding",
                "Gao2023Short",
                "Ds004541",
                "Ds004973",
                "Li2020Brain",
                "Ds007473",
                "Shin2018SimultaneousFnirs",
                "Spape2024Nemo",
            }
        ),
        # 10 s tokens at 10 Hz; an MLP position embedding: montage-independent count
        builder=_make_fnirs_braindecode_builder("MtReNIRS", n_times=100, sfreq=10.0),
        backbone_subtract=("final_layer",),
    ),
]


def _plugin_entry_modules() -> list[types.ModuleType]:
    """The ``model_entries`` module of each ``neuralbench.tasks`` plugin that has one."""
    modules: list[types.ModuleType] = []
    for ep in importlib.metadata.entry_points(group="neuralbench.tasks"):
        name = f"{ep.value}.model_entries"
        try:
            if importlib.util.find_spec(name) is None:
                continue
            modules.append(importlib.import_module(name))
        except ImportError:
            logger.warning("Failed to import plugin model entries: %s", name)
    return modules


def _plugin_model_entries() -> list[ModelEntry]:
    """Collect the model entries shipped by ``neuralbench.tasks`` plugins.

    A plugin registers models by shipping a ``model_entries`` module in its
    entry-point package, whose ``MODEL_ENTRIES`` lists :class:`ModelEntry`
    keyword dicts (plain dicts, so the plugin never imports this module).
    """
    return [
        ModelEntry(**kwargs)
        for module in _plugin_entry_modules()
        for kwargs in module.MODEL_ENTRIES
    ]


def plugin_handcrafted_baselines() -> dict[str, dict[str, str]]:
    """``{device: {task: sklearn pipeline}}`` of the plugins' own pipelines, from the
    optional ``HANDCRAFTED_BASELINES`` of their ``model_entries`` modules."""
    baselines: dict[str, dict[str, str]] = {}
    for module in _plugin_entry_modules():
        for device, by_task in getattr(module, "HANDCRAFTED_BASELINES", {}).items():
            baselines.setdefault(device, {}).update(by_task)
    return baselines


def _insert_by_year(models: list[ModelEntry], entry: ModelEntry) -> None:
    """Insert *entry* into *models*, keeping its ``(family, device)`` group year-sorted.

    The paper tables follow registry order, so appending a plugin entry would
    place it after every built-in entry of its group (the plots sort by release).
    """
    group = [
        i
        for i, m in enumerate(models)
        if (m.family, m.device) == (entry.family, entry.device)
    ]
    if not group:
        models.append(entry)
        return
    later = [i for i in group if (models[i].year or 0) > (entry.year or 0)]
    models.insert(later[0] if later else group[-1] + 1, entry)


# Each placed at its year in its (family, device) group, as a plugin entry is.
_BY_YEAR_MODELS: list[ModelEntry] = [
    ModelEntry(
        name="BrainBERT",
        family="foundation",
        device="ieeg",
        year=2023,
        release="2023-02-28",
        bibtex="wang2023brainbert",
        config_name="NtBrainBERT",
        cli_name="brainbert",
        variant="Large",
        pretrain_strategy="Masked spectrogram modeling",
        pretrain_data="Brain Treebank",
        architecture="Transformer",
        pretrain_n_subjects=10,
        pretrain_n_hours=44,
        pretraining_overlap=_PT_BRAIN_TREEBANK,
        param_count=42560256,
    ),
    ModelEntry(
        name="Brant",
        family="foundation",
        device="ieeg",
        year=2023,
        release="2023-12",
        bibtex="zhang2023brant",
        config_name="NtBrant",
        cli_name="brant",
        variant="Large",
        pretrain_strategy="Masked reconstruction",
        pretrain_data="Private clinical sEEG",
        architecture="Transformer",
        param_count=505653724,
        # private clinical sEEG: no NeuralBench dataset
        pretraining_overlap=frozenset(),
    ),
    ModelEntry(
        name="EEGPT",
        family="foundation",
        device="eeg",
        year=2024,
        release="2024-12",
        bibtex="wang2024eegpt",
        config_name="NtEegpt",
        cli_name="eegpt",
        variant="---",
        pretrain_strategy="Dual SSL (alignment + MAE)",
        pretrain_data="5 datasets",
        pretraining_overlap=frozenset({"Schalk2004Bci2000", "Schirrmeister2017Deep"}),
        param_count=25287168,
        architecture="Transformer",
    ),
    ModelEntry(
        name="Signal-JEPA",
        family="foundation",
        device="eeg",
        year=2024,
        release="2024-03-18",
        bibtex="guetschel2024sjepa",
        config_name="NtSignalJepa",
        cli_name="signaljepa",
        variant="---",
        pretrain_strategy="JEPA (latent masked prediction)",
        pretrain_data="Lee2019 / OpenBMI (62-ch, 54 subj)",
        pretraining_overlap=frozenset(
            {"Lee2019EegMi", "Lee2019EegErp", "Lee2019EegSsvep"}
        ),
        param_count=13840,  # the local encoder (readout: local), not the 3.5 M SSL model
        architecture="Convolutional",
    ),
    ModelEntry(
        name="PopT",
        family="foundation",
        device="ieeg",
        year=2024,
        release="2024-06-05",
        bibtex="chau2024population",
        config_name="NtPopulationTransformer",
        cli_name="popt",
        variant="---",
        pretrain_strategy="Channel and ensemble discrimination",
        pretrain_data="Brain Treebank",
        architecture="Transformer",
        pretraining_overlap=_PT_BRAIN_TREEBANK,
        param_count=61869312,
    ),
    ModelEntry(
        name="Du-IN",
        family="foundation",
        device="ieeg",
        year=2024,
        release="2024-05-19",
        bibtex="zheng2024duin",
        config_name="NtDuIN",
        cli_name="duin",
        variant="MAE (subject 001)",
        pretrain_strategy="VQ-VAE + masked code prediction",
        pretrain_data="One subject's sEEG (subject 001 of 12)",
        architecture="Transformer",
        pretrain_n_subjects=1,
        pretraining_overlap=frozenset(),
        param_count=3560416,
    ),
    ModelEntry(
        name="Brain-JEPA",
        family="foundation",
        device="fmri",
        year=2024,
        release="2024-09-28",
        bibtex="dong2024brainjepa",
        config_name="NtBrainJepaVitB",
        cli_name="brainjepa",
        variant="ViT-B",
        pretrain_strategy="JEPA (latent masked prediction)",
        pretrain_data="UK Biobank",
        architecture="Transformer",
        fmri_space="parcels",
        param_count=86808960,
        # UK Biobank only: no NB-fMRI dataset
        pretraining_overlap=frozenset(),
    ),
    ModelEntry(
        name="BrainMass",
        family="foundation",
        device="fmri",
        year=2024,
        release="2024-03-03",
        bibtex="yang2024brainmass",
        config_name="NtBrainMass",
        cli_name="brainmass",
        # the released checkpoint, not the 32-layer model of the paper
        variant="16 layers",
        pretrain_strategy="Masked-ROI modeling + latent alignment (BYOL)",
        pretrain_data="26 rs-fMRI datasets, 64.6K scans",
        architecture="Transformer",
        fmri_space="parcels",
        # HCP-YA rest; ADHD-200, ABIDE I and ADNI for 70% of their scans (the others
        # are held out for the authors' evaluation)
        pretraining_overlap=frozenset(
            {
                "VanEssen2012HumanRest",
                "Brown2012Adhd200",
                "DiMartino2014Autism",
                "Jack2008Alzheimers",
            }
        ),
        # the 16 encoder layers and the readout, without the BYOL projection head
        param_count=7241576,
    ),
    ModelEntry(
        name="CodeBrain",
        family="foundation",
        device="eeg",
        year=2025,
        release="2025-06-10",
        bibtex="ding2025codebrain",
        config_name="NtCodeBrain",
        cli_name="codebrain",
        variant="---",
        pretrain_strategy="VQ-VAE masked token prediction",
        pretrain_data=r"TUEG, ${\sim}$9.2K h",
        pretraining_overlap=_PT_TUEG,
        param_count=15167600,
        architecture="State space",
    ),
    ModelEntry(
        name="EEG-DINO",
        family="foundation",
        device="eeg",
        year=2025,
        release="2025-09-21",
        bibtex="wang2025eegdino",
        config_name="EEGDINO",
        cli_name="eegdino",
        variant="Medium",
        pretrain_strategy="DINO-v2 self-distillation",
        pretrain_data=r"TUEG, ${\sim}$9K h",
        pretraining_overlap=_PT_TUEG,
        param_count=33755456,
        architecture="Transformer",
    ),
    ModelEntry(**_BRAINOMNI, device="eeg", cli_name="brainomni"),
    ModelEntry(**_BRAINOMNI, device="meg", cli_name="brainomni_meg"),
    ModelEntry(
        name="NeuroRVQ",
        family="foundation",
        device="eeg",
        year=2025,
        release="2025-10-15",
        bibtex="barmpas2025neurorvq",
        config_name="NtNeuroRVQ",
        cli_name="neurorvq",
        variant="---",
        pretrain_strategy="Masked RVQ code prediction",
        pretrain_data=r"12 datasets + ${\sim}$235 h private motor",
        architecture="Transformer",
        pretraining_overlap=frozenset(
            {
                "Hamid2020Tuar",
                "Veloso2017Tuep",
                "Shah2018Tusz",
                "Detti2020Eeg",
                "Schalk2004Bci2000",
                "Korczowski2019BrainBi2015A",
            }
        ),
        param_count=5869088,
        # resolves EEG channel names only; neurorvq_ecg.yaml is a placeholder
        eeg_only=True,
    ),
    ModelEntry(
        name="BBL",
        family="foundation",
        device="meg",
        year=2025,
        release="2024-06-06",
        bibtex="jayalath2025bbl",
        config_name="NtBbl",
        cli_name="bbl",
        variant="---",
        pretrain_strategy="Band / phase / amplitude pretext tasks",
        pretrain_data="Cam-CAN",
        architecture="Convolutional",
        pretrain_n_subjects=641,
        pretrain_n_hours=160,
        # released checkpoint is Cam-CAN only (no Cam-CAN study in neuralhub)
        pretraining_overlap=frozenset(),
        # 306-channel input, without bbl.yaml's trainable ChannelProjection
        param_count=31841920,
    ),
    ModelEntry(
        name="BaRISTA",
        family="foundation",
        device="ieeg",
        year=2025,
        release="2025-12-13",
        bibtex="oganesian2025barista",
        config_name="NtBaRISTA",
        cli_name="barista",
        variant="Coords",
        pretrain_strategy="Masked latent reconstruction",
        pretrain_data="Brain Treebank",
        architecture="Transformer",
        pretrain_n_subjects=10,
        pretraining_overlap=_PT_BRAIN_TREEBANK,
        param_count=869800,
    ),
    ModelEntry(
        name="MVPFormer",
        family="foundation",
        device="ieeg",
        year=2025,
        release="2025-06-25",
        bibtex="carzaniga2025foundation",
        config_name="NtMVPFormer",
        cli_name="mvpformer",
        variant="Small",
        pretrain_strategy="Causal next-segment prediction",
        pretrain_data="SWEC iEEG",
        architecture="Transformer",
        pretraining_overlap=frozenset(),
        param_count=73577778,
    ),
    ModelEntry(**_DIVER1, device="ieeg", cli_name="diver1"),
    # MEG and ECG reuse the EEG models, but DIVER-1 encodes EEG and iEEG channels only
    ModelEntry(**_DIVER1, device="eeg", cli_name="diver1_eeg", eeg_only=True),
    ModelEntry(
        name="EpiNT",
        family="foundation",
        device="ieeg",
        year=2025,
        release="2025-06-20",
        bibtex="zhang2025epint",
        config_name="NtEpiNT",
        cli_name="epint",
        variant="---",
        pretrain_strategy="Masked frequency-domain code prediction",
        pretrain_data=r"13 scalp and iEEG datasets, ${\sim}$2.7K h",
        architecture="Transformer",
        pretrain_n_subjects=1199,
        pretrain_n_hours=2714,
        pretraining_overlap=frozenset(),
        param_count=19193858,
    ),
    ModelEntry(
        name="STEEGFormer",
        family="foundation",
        device="eeg",
        year=2026,
        release="2026-04",
        bibtex="yang2026steegformer",
        config_name="NtSteegformer",
        cli_name="steegformer",
        variant="Base",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="12 datasets, >8M segments",
        pretraining_overlap=frozenset(
            {
                "Cho2017Supporting",
                "Schirrmeister2017Deep",
                "Tangermann2012Review",
                "Stieger2021Continuous",
            }
        ),
        param_count=85181184,
        architecture="Transformer",
    ),
    ModelEntry(
        name="MEG-XL",
        family="foundation",
        device="meg",
        year=2026,
        release="2026-02-02",
        bibtex="jayalath2026megxl",
        config_name="NtMegXl",
        cli_name="megxl",
        variant="Med",
        pretrain_strategy="Masked token prediction",
        pretrain_data=r"CamCAN + MOUS + SMN4Lang, ${\sim}$300 h",
        architecture="Transformer",
        pretrain_n_subjects=800,
        pretrain_n_hours=300,
        # MOUS auditory subjects; CamCAN and SMN4Lang are not NeuralBench studies
        pretraining_overlap=frozenset(
            {"Schoffelen2019TwoListen", "Schoffelen2019TwoMeg"}
        ),
        param_count=22913408,  # includes the frozen BioCodec tokenizer
    ),
    ModelEntry(
        name="MEG-XL v2",
        family="foundation",
        device="meg",
        year=2026,
        release="2026-02-02",
        bibtex="jayalath2026megxl",
        config_name="NtMegXlV2",
        cli_name="megxl_v2",
        variant="Med (v2)",
        pretrain_strategy="Masked token prediction",
        pretrain_data="CamCAN + MOUS + SMN4Lang + OMEGA + THINGS-MEG",
        architecture="Transformer",
        # no pretrain_n_subjects / pretrain_n_hours: not reported for v2
        # MOUS auditory subjects and THINGS-MEG (all subjects, sessions 1-11)
        pretraining_overlap=frozenset(
            {"Schoffelen2019TwoListen", "Schoffelen2019TwoMeg", "Hebart2023ThingsMeg"}
        ),
        param_count=22913408,
    ),
    ModelEntry(
        name="REVE (EEG positions)",
        family="foundation",
        device="meg",
        year=2025,
        release="2025-10-24",
        bibtex="elouahidi2025reve",
        config_name="NtReveMeg",
        cli_name="reve_meg",
        variant="Base",
        pretrain_strategy="Masked autoencoding",
        pretrain_data=r"92 EEG datasets, ${\sim}$60K h",
        architecture="Transformer",
        pretrain_n_subjects=25000,
        pretrain_n_hours=60000,
        # REVE with each recording's MEG sensors snapped to their nearest REVE electrode;
        # pretrained on EEG only, so no MEG study
        pretraining_overlap=frozenset(),
        param_count=69189120,
    ),
    ModelEntry(
        name="MEG-GPT",
        family="foundation",
        device="meg",
        year=2026,
        release="2025-10-20",
        bibtex="huang2026meggpt",
        config_name="NtMegGpt",
        cli_name="meggpt",
        variant="---",
        pretrain_strategy="Next-token prediction (source space)",
        pretrain_data="Cam-CAN rest, Glasser52 parcels",
        architecture="Transformer",
        pretrain_n_subjects=612,
        # released checkpoint is Cam-CAN only (no Cam-CAN study in neuralhub)
        pretraining_overlap=frozenset(),
        # includes the frozen tokenizer, without meggpt.yaml's ChannelProjection
        param_count=4072480,
    ),
    # average-referenced: ECG's single lead would cancel to zeros
    ModelEntry(**_BRAINOF, device="eeg", cli_name="brainof", eeg_only=True),
    ModelEntry(**_BRAINOF, device="meg", cli_name="brainof_meg"),
    ModelEntry(**_BRAINOF, device="fmri", cli_name="brainof_fmri", fmri_space="parcels"),
    ModelEntry(
        name="Brain-Semantoks",
        family="foundation",
        device="fmri",
        year=2026,
        release="2025-12-12",
        bibtex="gijsen2026brainsemantoks",
        config_name="NtBrainSemantoks",
        cli_name="brainsemantoks",
        variant="---",
        pretrain_strategy="Self-distillation (SimDINO) + masked network tokens",
        pretrain_data="UK Biobank rest, 37.5K recordings",
        architecture="Transformer",
        fmri_space="parcels",
        pretrain_n_hours=3751,
        # UK Biobank only: no NB-fMRI dataset
        pretraining_overlap=frozenset(),
        # the teacher encoder: 9 network tokenizers and the transformer
        param_count=58720931,
    ),
    ModelEntry(
        name="SwiFT",
        family="foundation",
        device="fmri",
        year=2023,
        release="2023-07-12",
        bibtex="kim2023swift",
        config_name="NtSwift",
        cli_name="swift",
        variant="---",
        pretrain_strategy="Contrastive (spatiotemporal)",
        pretrain_data="HCP-YA + UK Biobank + ABCD",
        architecture="Transformer",
        fmri_space="volume",
        # HCP-YA resting-state runs (SwiFT's pretraining data)
        pretraining_overlap=frozenset({"VanEssen2012HumanRest"}),
        # the 4-D Swin encoder without the contrastive head
        param_count=4314636,
    ),
    ModelEntry(
        name="NeuroSTORM",
        family="foundation",
        device="fmri",
        year=2025,
        release="2025-06-11",
        bibtex="wang2025neurostorm",
        config_name="NtNeuroStorm",
        cli_name="neurostorm",
        variant="---",
        pretrain_strategy="Masked autoencoding",
        pretrain_data="HCP-YA + HCP-A + HCP-D + ABCD + UK Biobank",
        architecture="Mamba",
        fmri_space="volume",
        # HCP-YA resting-state runs (part of NeuroSTORM's pretraining data)
        pretraining_overlap=frozenset({"VanEssen2012HumanRest"}),
        param_count=5173020,
    ),
    ModelEntry(
        name="Omni-fMRI",
        family="foundation",
        device="fmri",
        year=2026,
        release="2026-01-30",
        bibtex="wang2026omnifmri",
        config_name="NtOmniFmri",
        cli_name="omnifmri",
        variant="ViT-B",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="UK Biobank + ABCD + HCP-YA + 6 more, 49.5K sessions",
        architecture="Transformer",
        fmri_space="volume",
        # 70 % of the HCP-YA rest and ABIDE subjects (the rest held out by the authors)
        pretraining_overlap=frozenset({"VanEssen2012HumanRest", "DiMartino2014Autism"}),
        # the encoder, without the MAE decoder
        param_count=110041344,
    ),
    ModelEntry(
        name="CortexMAE-F",
        family="foundation",
        device="fmri",
        year=2026,
        release="2025-10-15",
        bibtex="lane2026scaling",
        config_name="NtCortexMae",
        cli_name="cortexmae",
        variant="ViT-B",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="HCP-YA rest and task, 2.1K h",
        architecture="Transformer",
        fmri_space="flatmap",
        pretrain_n_hours=2100,
        # HCP-YA 3T rest and task runs (subjects of 2 of the 20 batches held out)
        pretraining_overlap=frozenset({"VanEssen2012HumanRest", "VanEssen2012HumanTask"}),
        # the encoder, without the MAE decoder
        param_count=86223360,
    ),
    ModelEntry(
        name="CortexMAE-V",
        family="foundation",
        device="fmri",
        year=2026,
        release="2025-10-15",
        bibtex="lane2026scaling",
        config_name="NtCortexMaeVolume",
        cli_name="cortexmae_volume",
        variant="ViT-B",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="HCP-YA rest and task, 2.1K h",
        architecture="Transformer",
        fmri_space="volume",
        pretrain_n_hours=2100,
        # the same HCP-YA runs as CortexMAE-F
        pretraining_overlap=frozenset({"VanEssen2012HumanRest", "VanEssen2012HumanTask"}),
        # the encoder, without the MAE decoder
        param_count=86990592,
    ),
    ModelEntry(
        name="CortexMAE-P",
        family="foundation",
        device="fmri",
        year=2026,
        release="2025-10-15",
        bibtex="lane2026scaling",
        config_name="NtCortexMaeParcel",
        cli_name="cortexmae_parcel",
        variant="ViT-B",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="HCP-YA rest and task, 2.1K h",
        architecture="Transformer",
        fmri_space="parcels",
        pretrain_n_hours=2100,
        # the same HCP-YA runs as CortexMAE-F
        pretraining_overlap=frozenset({"VanEssen2012HumanRest", "VanEssen2012HumanTask"}),
        # the encoder, without the MAE decoder
        param_count=85370880,
    ),
    ModelEntry(
        name="CortexMAE-ReadyNeuro",
        family="foundation",
        device="fmri",
        year=2026,
        release="2026-11-25",
        bibtex="liu2026scaling",
        config_name="NtCortexMaeReadyNeuro",
        cli_name="cortexmae_readyneuro",
        variant="ViT-L",
        pretrain_strategy="Masked autoencoding (MAE)",
        pretrain_data="ReadyNeuro: 837 OpenNeuro studies, 22.4K h",
        architecture="Transformer",
        fmri_space="volume",
        pretrain_n_hours=22373,
        # NeuralBench datasets among the OpenNeuro studies of its corpus (the authors'
        # manifests/corpus_manifest.tsv): Lebel ds003020, NOD ds004496, BOLD Moments
        # ds005165, Sachs ds006583, IBC ds000244 and ds002685, MDTB ds002105, UCLA CNP
        # ds000030, ds004044 (54 + 1 subjects), BOLD5000 ds001499, THINGS-fMRI ds004192,
        # Shen ds001506, Le Petit Prince ds003643, HAD ds004488, StudyForrest ds000113,
        # TCP ds005237
        pretraining_overlap=frozenset(
            {
                "Lebel2023Natural",
                "Gong2023Large",
                "Lahner2024Modeling",
                "Sachs2025Emotions",
                "Pinho2018Individual",
                "King2019Functional",
                "Poldrack2016Phenome",
                "Ma2022Fmri",
                "Chang2019Bold5000",
                "Hebart2023ThingsBold",
                "Shen2019Deep",
                "Li2022Petit",
                "Zhou2023Large",
                "Hanke2016StudyForrest",
                "Chopra2024Transdiagnostic",
            }
        ),
        # the encoder, without the MAE decoder
        param_count=302927872,
    ),
    # fMRI baselines: backbone counts without the probe; BNT and BrainNetCNN at
    # their default space, mni2schaefer100 (100 regions)
    ModelEntry(
        name="Identity",
        family="classic",
        device="fmri",
        config_name="NtIdentity",
        cli_name="fmri_identity",
        architecture="Identity",
        param_count=0,  # no weights: the raw BOLD goes to the probe
    ),
    ModelEntry(
        name="Connectome",
        family="classic",
        device="fmri",
        config_name="NtConnectome",
        cli_name="fmri_connectome",
        architecture="Connectome",
        param_count=0,  # no weights: the region correlations go to the probe
    ),
    ModelEntry(
        name="BNT",
        family="classic",
        device="fmri",
        year=2022,
        release="2022-10-13",
        bibtex="kan2022bnt",
        config_name="NtBrainNetworkTransformer",
        cli_name="fmri_bnt",
        architecture="Transformer",
        fmri_space="parcels",
        param_count=1145344,
    ),
    ModelEntry(
        name="BrainNetCNN",
        family="classic",
        device="fmri",
        year=2017,
        release="2016-10-01",
        bibtex="kawahara2017brainnetcnn",
        config_name="NtBrainNetCNN",
        cli_name="fmri_brainnetcnn",
        architecture="Convolutional",
        fmri_space="parcels",
        param_count=448449,
    ),
]
_UNIVERSAL_BRAIN_ENCODERS: tuple[
    tuple[Literal["eeg", "meg", "fmri", "ieeg", "fnirs"], str, int], ...
] = (
    ("eeg", "EEG", 308817195),
    ("meg", "MEG", 308822315),
    ("ieeg", "iEEG", 309199147),
    ("fmri", "fMRI", 352138475),
    ("fnirs", "fNIRS", 308479659),
)
#: Universal Brain Model's encoders: run with -m universal_brain_<device>, not in -m all
_UNIVERSAL_BRAIN_MODELS: list[ModelEntry] = [
    ModelEntry(
        name=f"Universal Brain Model-{label}",
        family="foundation",
        device=device,
        year=2026,
        release="2026-12",
        bibtex=None,
        config_name=f"UniversalBrain{device.title()}",
        variant="Large",
        pretrain_strategy="Masked reconstruction, 5 devices + speech/text/image features",
        pretrain_data="526 studies of 5 devices",  # 3 of the 529 have no full window
        architecture="Transformer",
        # Ds004044Fslr's runs are motor_execution's (Ma2022Fmri)
        pretraining_overlap=_PT_UNIVERSAL_BRAIN | {"Ma2022Fmri"},
        param_count=param_count,
        fmri_space="surface" if device == "fmri" else None,
    )
    for device, label, param_count in _UNIVERSAL_BRAIN_ENCODERS
]

for _entry in [*_BY_YEAR_MODELS, *_UNIVERSAL_BRAIN_MODELS]:
    _insert_by_year(MODELS, _entry)
for _entry in _plugin_model_entries():
    _insert_by_year(MODELS, _entry)


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------


def lookup_by_name(name: str) -> ModelEntry | None:
    """Return the registry entry whose display ``name`` matches *name*, else
    ``None``."""
    return _BY_NAME.get(name)


def lookup_by_cli_name(name: str) -> ModelEntry | None:
    """Return the registry entry whose ``cli_name`` matches *name*, else
    ``None``."""
    return _BY_CLI.get(name)


_BY_NAME: dict[str, ModelEntry] = {m.name: m for m in MODELS}
_BY_CLI: dict[str, ModelEntry] = {m.cli_name: m for m in MODELS if m.cli_name is not None}


# ---------------------------------------------------------------------------
# Parameter-count cache (round-trip with count_model_params.py)
# ---------------------------------------------------------------------------

PARAM_COUNT_CACHE_PATH: Path = Path(__file__).parent / "model_params.json"


def load_param_counts() -> dict[str, int]:
    """Load the cached backbone parameter counts produced by
    ``count_model_params.py`` (missing file -> none), plus each entry's
    :attr:`ModelEntry.param_count`."""
    counts: dict[str, int] = {}
    if PARAM_COUNT_CACHE_PATH.exists():
        with PARAM_COUNT_CACHE_PATH.open(encoding="utf8") as f:
            counts = {str(k): int(v) for k, v in json.load(f).items()}
    counts.update({m.name: m.param_count for m in MODELS if m.param_count is not None})
    return counts


def write_param_counts(counts: dict[str, int]) -> None:
    """Write the given backbone parameter counts to the JSON cache.

    Keys are written in :data:`MODELS` iteration order so the file is stable
    across runs regardless of dict insertion order at the call site.
    """
    name_order = {m.name: i for i, m in enumerate(MODELS)}
    ordered = dict(
        sorted(
            counts.items(),
            key=lambda kv: (name_order.get(kv[0], len(name_order)), kv[0]),
        )
    )
    with PARAM_COUNT_CACHE_PATH.open("w", encoding="utf8") as f:
        json.dump(ordered, f, indent=2)
        f.write("\n")
