# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Crosswalk of the anatomical labels studies ship to ``DKT_ATLAS`` parcels.

Each table maps a source label to its candidate parcels, hemisphere-less
(``"precentral"``, or an aseg structure, ``"Hippocampus"``), main one first (largest
overlap for the atlas tables, unless noted);
:func:`neuralfetch.utils.anatomy.dkt_label` picks among several the one whose
fsaverage parcellation voxels lie nearest the contact, else the first.
"""

import functools
import re

import mne

from neuralset.extractors.channels import DKT_ATLAS

#: ``L`` / ``R`` hemisphere -> (cortical prefix, aseg prefix) of its ``DKT_ATLAS`` labels.
HEMISPHERES = {"L": ("lh", "Left"), "R": ("rh", "Right")}
#: ``DKT_ATLAS`` structures without a side (``"Brain-Stem"``, ``"CC_Central"``, ``"CSF"``).
MIDLINE_PARCELS = frozenset(
    label
    for label in DKT_ATLAS
    if not label.startswith(("ctx-lh-", "ctx-rh-", "Left-", "Right-"))
    and label != "Unknown"
)
#: Hemisphere-less ``DKT_ATLAS`` parcels: ``"precentral"``, ``"Hippocampus"``, and the
#: midline structures.
DKT_PARCELS = (
    frozenset(
        label.removeprefix("ctx-lh-").removeprefix("Left-")
        for label in DKT_ATLAS
        if label.startswith(("ctx-lh-", "Left-"))
    )
    | MIDLINE_PARCELS
)
#: The cortical ones (``ctx-`` labels); the others are aseg structures, whatever their
#: case (``"choroid-plexus"``).
CORTICAL_PARCELS = frozenset(
    label.removeprefix("ctx-lh-") for label in DKT_ATLAS if label.startswith("ctx-lh-")
)
#: Shipped labels placing a contact outside the brain, as :func:`split_label` keys them.
OUTSIDE_BRAIN = frozenset(
    {
        "outside-brain",
        "outside brain",
        "outside the brain",
        "out of brain",
        "out of the brain",
        "lesion/out of brain",
        "lesion/out of the brain",
    }
)

#: Source label -> candidate parcels: Desikan-only parcels, Talairach Daemon gyri.
DKT_CANDIDATES: dict[str, tuple[str, ...]] = {
    # Desikan-only ind.region parcels, split by DKT among their neighbors
    "bankssts": ("superiortemporal", "middletemporal"),
    "frontalpole": (
        "superiorfrontal",
        "rostralmiddlefrontal",
        "medialorbitofrontal",
        "lateralorbitofrontal",
    ),
    "temporalpole": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "entorhinal",
    ),
    # pyFR region1 Talairach Daemon gyri
    "Superior Temporal Gyrus": ("superiortemporal",),
    "Middle Temporal Gyrus": ("middletemporal",),
    "Inferior Temporal Gyrus": ("inferiortemporal",),
    "Transverse Temporal Gyrus": ("transversetemporal",),
    "Fusiform Gyrus": ("fusiform",),
    "Parahippocampal Gyrus": ("parahippocampal", "entorhinal"),
    "Uncus": ("entorhinal", "parahippocampal", "Amygdala", "Hippocampus"),
    "Superior Frontal Gyrus": ("superiorfrontal",),
    "Middle Frontal Gyrus": ("rostralmiddlefrontal", "caudalmiddlefrontal"),
    "Inferior Frontal Gyrus": (
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
        "lateralorbitofrontal",
    ),
    "Medial Frontal Gyrus": ("superiorfrontal", "medialorbitofrontal", "paracentral"),
    "Orbital Gyrus": ("lateralorbitofrontal", "medialorbitofrontal"),
    "Rectal Gyrus": ("medialorbitofrontal",),
    "Precentral Gyrus": ("precentral",),
    "Postcentral Gyrus": ("postcentral",),
    "Paracentral Lobule": ("paracentral",),
    "Superior Parietal Lobule": ("superiorparietal",),
    "Inferior Parietal Lobule": ("inferiorparietal", "supramarginal"),
    "Supramarginal Gyrus": ("supramarginal",),
    "Angular Gyrus": ("inferiorparietal",),
    "Precuneus": ("precuneus",),
    "Superior Occipital Gyrus": ("superiorparietal", "lateraloccipital"),
    "Middle Occipital Gyrus": ("lateraloccipital",),
    "Inferior Occipital Gyrus": ("lateraloccipital",),
    "Cuneus": ("cuneus",),
    "Lingual Gyrus": ("lingual",),
    "Insula": ("insula",),
    "Cingulate Gyrus": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "Anterior Cingulate": ("rostralanteriorcingulate", "caudalanteriorcingulate"),
    "Posterior Cingulate": ("posteriorcingulate", "isthmuscingulate"),
    "Lentiform Nucleus": ("Putamen", "Pallidum"),
    "Caudate": ("Caudate",),
    "Sub-Gyral": ("Cerebral-White-Matter",),
    "Extra-Nuclear": ("Cerebral-White-Matter",),
}

#: AAL3v1 region (no ``_L`` / ``_R``) -> parcels holding >= 12% of it, by overlap.
AAL3_DKT: dict[str, tuple[str, ...]] = {
    "ACC_pre": (
        "rostralanteriorcingulate",
        "superiorfrontal",
    ),
    "ACC_sub": ("rostralanteriorcingulate",),
    "ACC_sup": ("caudalanteriorcingulate",),
    "Amygdala": ("Amygdala",),
    "Angular": ("inferiorparietal",),
    "Calcarine": (
        "pericalcarine",
        "lingual",
        "cuneus",
    ),
    "Caudate": ("Caudate",),
    "Cerebellum_10": ("Cerebellum-Cortex",),
    "Cerebellum_3": ("Cerebellum-Cortex",),
    "Cerebellum_4_5": ("Cerebellum-Cortex",),
    "Cerebellum_6": ("Cerebellum-Cortex",),
    "Cerebellum_7b": ("Cerebellum-Cortex",),
    "Cerebellum_8": ("Cerebellum-Cortex",),
    "Cerebellum_9": ("Cerebellum-Cortex",),
    "Cerebellum_Crus1": ("Cerebellum-Cortex",),
    "Cerebellum_Crus2": ("Cerebellum-Cortex",),
    "Cingulate_Mid": (
        "posteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "Cingulate_Post": ("isthmuscingulate",),
    "Cuneus": (
        "cuneus",
        "superiorparietal",
        "precuneus",
    ),
    "Frontal_Inf_Oper": (
        "parsopercularis",
        "precentral",
    ),
    "Frontal_Inf_Orb_2": (
        "lateralorbitofrontal",
        "parsorbitalis",
        "parstriangularis",
    ),
    "Frontal_Inf_Tri": (
        "parstriangularis",
        "parsopercularis",
        "rostralmiddlefrontal",
    ),
    "Frontal_Med_Orb": ("medialorbitofrontal",),
    "Frontal_Mid_2": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
    ),
    "Frontal_Sup_2": (
        "superiorfrontal",
        "rostralmiddlefrontal",
    ),
    "Frontal_Sup_Medial": ("superiorfrontal",),
    "Fusiform": ("fusiform",),
    "Heschl": ("transversetemporal",),
    "Hippocampus": ("Hippocampus",),
    "Insula": ("insula",),
    "Lingual": ("lingual",),
    "N_Acc": ("Accumbens-area",),
    "OFCant": (
        "lateralorbitofrontal",
        "rostralmiddlefrontal",
    ),
    "OFClat": ("parsorbitalis",),
    # medial orbital gyrus, lateral of the olfactory sulcus: DKT lateral OFC (overlap 0.40 vs 0.03)
    "OFCmed": ("lateralorbitofrontal",),
    "OFCpost": ("lateralorbitofrontal",),
    "Occipital_Inf": ("lateraloccipital",),
    "Occipital_Mid": (
        "lateraloccipital",
        "inferiorparietal",
    ),
    "Occipital_Sup": (
        "superiorparietal",
        "lateraloccipital",
    ),
    "Olfactory": ("medialorbitofrontal",),
    "Pallidum": ("Pallidum",),
    "ParaHippocampal": (
        "parahippocampal",
        "entorhinal",
        "Hippocampus",
    ),
    "Paracentral_Lobule": (
        "paracentral",
        "precentral",
        "postcentral",
    ),
    "Parietal_Inf": (
        "supramarginal",
        "inferiorparietal",
        "superiorparietal",
    ),
    "Parietal_Sup": ("superiorparietal",),
    "Postcentral": ("postcentral",),
    "Precentral": ("precentral",),
    "Precuneus": ("precuneus",),
    "Putamen": ("Putamen",),
    "Rectus": ("medialorbitofrontal",),
    "Red_N": ("VentralDC",),
    "Rolandic_Oper": (
        "precentral",
        "postcentral",
        "supramarginal",
    ),
    "SN_pc": ("VentralDC",),
    "SN_pr": ("VentralDC",),
    "Supp_Motor_Area": ("superiorfrontal",),
    "SupraMarginal": ("supramarginal",),
    "Temporal_Inf": ("inferiortemporal",),
    "Temporal_Mid": ("middletemporal",),
    "Temporal_Pole_Mid": (
        "middletemporal",
        "superiortemporal",
    ),
    "Temporal_Pole_Sup": ("superiortemporal",),
    "Temporal_Sup": ("superiortemporal",),
    "Thal_AV": ("Thalamus",),
    "Thal_IL": (
        "Thalamus",
        "VentralDC",
    ),
    "Thal_LGN": ("VentralDC",),
    "Thal_LP": ("Thalamus",),
    "Thal_MDl": ("Thalamus",),
    "Thal_MDm": ("Thalamus",),
    "Thal_MGN": ("VentralDC",),
    "Thal_PuA": ("Thalamus",),
    "Thal_PuI": ("Thalamus",),
    "Thal_PuL": ("Thalamus",),
    "Thal_PuM": ("Thalamus",),
    "Thal_Re": (
        "VentralDC",
        "Thalamus",
    ),
    "Thal_VA": ("Thalamus",),
    "Thal_VL": ("Thalamus",),
    "Thal_VPL": ("Thalamus",),
    "VTA": ("VentralDC",),
    "Vermis_10": ("Cerebellum-Cortex",),
    "Vermis_1_2": ("Cerebellum-Cortex",),
    "Vermis_3": ("Cerebellum-Cortex",),
    "Vermis_4_5": ("Cerebellum-Cortex",),
    "Vermis_6": ("Cerebellum-Cortex",),
    "Vermis_7": ("Cerebellum-Cortex",),
    "Vermis_8": ("Cerebellum-Cortex",),
    "Vermis_9": ("Cerebellum-Cortex",),
}

#: Destrieux (``aparc.a2009s``) parcel -> DKT parcels, by overlap as :data:`AAL3_DKT`.
DESTRIEUX_DKT: dict[str, tuple[str, ...]] = {
    "G_Ins_lg_and_S_cent_ins": ("insula",),
    "G_and_S_cingul-Ant": (
        "rostralanteriorcingulate",
        "superiorfrontal",
        "medialorbitofrontal",
    ),
    "G_and_S_cingul-Mid-Ant": (
        "caudalanteriorcingulate",
        "superiorfrontal",
    ),
    "G_and_S_cingul-Mid-Post": ("posteriorcingulate",),
    "G_and_S_frontomargin": ("rostralmiddlefrontal",),
    "G_and_S_occipital_inf": ("lateraloccipital",),
    "G_and_S_paracentral": ("paracentral",),
    "G_and_S_subcentral": ("postcentral",),
    "G_and_S_transv_frontopol": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "G_cingul-Post-dorsal": (
        "isthmuscingulate",
        "posteriorcingulate",
    ),
    "G_cingul-Post-ventral": ("isthmuscingulate",),
    "G_cuneus": ("cuneus",),
    "G_front_inf-Opercular": (
        "parsopercularis",
        "precentral",
    ),
    "G_front_inf-Orbital": (
        "parsorbitalis",
        "parstriangularis",
        "lateralorbitofrontal",
    ),
    "G_front_inf-Triangul": ("parstriangularis",),
    "G_front_middle": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
    ),
    "G_front_sup": ("superiorfrontal",),
    "G_insular_short": ("insula",),
    "G_oc-temp_lat-fusifor": ("fusiform",),
    "G_oc-temp_med-Lingual": ("lingual",),
    "G_oc-temp_med-Parahip": (
        "parahippocampal",
        "entorhinal",
    ),
    "G_occipital_middle": (  # main parcel first, not by overlap
        "lateraloccipital",
        "inferiorparietal",
    ),
    "G_occipital_sup": ("superiorparietal",),
    "G_orbital": ("lateralorbitofrontal",),
    "G_pariet_inf-Angular": ("inferiorparietal",),
    "G_pariet_inf-Supramar": ("supramarginal",),
    "G_parietal_sup": ("superiorparietal",),
    "G_postcentral": ("postcentral",),
    "G_precentral": ("precentral",),
    "G_precuneus": ("precuneus",),
    "G_rectus": ("medialorbitofrontal",),
    "G_subcallosal": (
        "rostralanteriorcingulate",
        "medialorbitofrontal",
    ),
    "G_temp_sup-G_T_transv": ("transversetemporal",),
    "G_temp_sup-Lateral": ("superiortemporal",),
    "G_temp_sup-Plan_polar": ("superiortemporal",),
    "G_temp_sup-Plan_tempo": (
        "superiortemporal",
        "supramarginal",
    ),
    "G_temporal_inf": ("inferiortemporal",),
    "G_temporal_middle": ("middletemporal",),
    "Lat_Fis-ant-Horizont": ("parstriangularis",),
    "Lat_Fis-ant-Vertical": (
        "parsopercularis",
        "parstriangularis",
    ),
    "Lat_Fis-post": (
        "supramarginal",
        "insula",
        "superiortemporal",
    ),
    "Pole_occipital": ("lateraloccipital",),
    "Pole_temporal": (
        "inferiortemporal",
        "fusiform",
        "middletemporal",
        "superiortemporal",
        "entorhinal",
    ),
    "S_calcarine": (
        "pericalcarine",
        "lingual",
        "isthmuscingulate",
        "precuneus",
    ),
    "S_central": (
        "precentral",
        "postcentral",
    ),
    "S_cingul-Marginalis": (
        "paracentral",
        "precuneus",
        "posteriorcingulate",
    ),
    "S_circular_insula_ant": (
        "lateralorbitofrontal",
        "insula",
    ),
    "S_circular_insula_inf": (
        "superiortemporal",
        "insula",
    ),
    "S_circular_insula_sup": ("insula",),
    "S_collat_transv_ant": (
        "inferiortemporal",
        "fusiform",
    ),
    "S_collat_transv_post": (
        "fusiform",
        "lateraloccipital",
        "lingual",
    ),
    "S_front_inf": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "parsopercularis",
    ),
    "S_front_middle": ("rostralmiddlefrontal",),
    "S_front_sup": ("superiorfrontal",),
    "S_interm_prim-Jensen": ("supramarginal",),
    "S_intrapariet_and_P_trans": (
        "superiorparietal",
        "inferiorparietal",
    ),
    "S_oc-temp_lat": (
        "fusiform",
        "inferiortemporal",
    ),
    "S_oc-temp_med_and_Lingual": (
        "fusiform",
        "lingual",
        "parahippocampal",
    ),
    "S_oc_middle_and_Lunatus": ("lateraloccipital",),
    "S_oc_sup_and_transversal": (
        "superiorparietal",
        "inferiorparietal",
        "lateraloccipital",
    ),
    "S_occipital_ant": ("lateraloccipital",),
    "S_orbital-H_Shaped": ("lateralorbitofrontal",),
    "S_orbital_lateral": (
        "rostralmiddlefrontal",
        "parstriangularis",
        "parsorbitalis",
    ),
    "S_orbital_med-olfact": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "S_parieto_occipital": ("precuneus",),
    "S_pericallosal": (
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "rostralanteriorcingulate",
        "isthmuscingulate",
    ),
    "S_postcentral": (
        "postcentral",
        "supramarginal",
        "superiorparietal",
    ),
    "S_precentral-inf-part": (
        "precentral",
        "caudalmiddlefrontal",
        "parsopercularis",
    ),
    "S_precentral-sup-part": ("precentral",),
    "S_suborbital": ("medialorbitofrontal",),
    "S_subparietal": ("precuneus",),
    "S_temporal_inf": (
        "inferiortemporal",
        "middletemporal",
    ),
    "S_temporal_sup": (  # main parcels first, not by overlap
        "superiortemporal",
        "middletemporal",
        "inferiorparietal",
    ),
    "S_temporal_transverse": ("superiortemporal",),
}

#: Brainnetome gyrus, the abbreviation before the comma of its labels -> parcels.
BRAINNETOME_DKT: dict[str, tuple[str, ...]] = {
    "SFG": ("superiorfrontal",),
    "MFG": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
    ),
    "IFG": (
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
    ),
    "OrG": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
        "parsorbitalis",
    ),
    "PrG": ("precentral",),
    "PCL": ("paracentral",),
    "STG": (
        "superiortemporal",
        "transversetemporal",
    ),
    "MTG": ("middletemporal",),
    "ITG": ("inferiortemporal",),
    "FuG": ("fusiform",),
    "PhG": (
        "parahippocampal",
        "entorhinal",
    ),
    "pSTS": (
        "superiortemporal",
        "middletemporal",
    ),
    "SPL": ("superiorparietal",),
    "IPL": (
        "supramarginal",
        "inferiorparietal",
    ),
    "Pcun": ("precuneus",),
    "PoG": ("postcentral",),
    "INS": ("insula",),
    "CG": (
        "caudalanteriorcingulate",
        "rostralanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "MVOcC": (
        "pericalcarine",
        "cuneus",
        "lingual",
    ),
    "LOcC": ("lateraloccipital",),
    "Amyg": ("Amygdala",),
    "Hipp": ("Hippocampus",),
    "BG": (
        "Putamen",
        "Caudate",
        "Pallidum",
        "Accumbens-area",
    ),
    "Tha": ("Thalamus",),  # codespell:ignore tha
}

#: Free-text structure name, as :func:`split_label` lowercases it -> parcels.
GYRUS_DKT: dict[str, tuple[str, ...]] = {
    "superior frontal gyrus": ("superiorfrontal",),
    "superior frontal gyrus and frontal pole": (
        "superiorfrontal",
        "rostralmiddlefrontal",
    ),
    "middle frontal gyrus": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
    ),
    "inferior frontal gyrus": (
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
    ),
    "inferior frontal gyrus pars opercularis": ("parsopercularis",),
    "inferior frontal gyrus pars triangularis": ("parstriangularis",),
    "inferior frontal gyrus pars orbitalis": ("parsorbitalis",),
    "frontal operculum": (
        "parsopercularis",
        "parstriangularis",
    ),
    "central operculum": (
        "precentral",
        "postcentral",
    ),
    "orbital gyri": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "orbitofrontal cortex": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "gyrus rectus": ("medialorbitofrontal",),
    "anterior frontal": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "precentral gyrus": ("precentral",),
    "primary motor cortex": ("precentral",),
    "primary somatosensory cortex": ("postcentral",),
    "postcentral gyrus": ("postcentral",),
    "pre and postcentral gyri": (
        "precentral",
        "postcentral",
    ),
    "supplementary motor area": ("superiorfrontal",),
    "paracentral lobule": ("paracentral",),
    "anterior cingulate": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "anterior cingulate cortex": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "middle cingulate": (
        "caudalanteriorcingulate",
        "posteriorcingulate",
    ),
    "posterior cingulate": (
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "posterior cingulate cortex": (
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "anterior and middle cingulate": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
    ),
    "insula": ("insula",),
    "anterior insula": ("insula",),
    "posterior insula": ("insula",),
    "superior temporal gyrus": ("superiortemporal",),
    "middle temporal gyrus": ("middletemporal",),
    "inferior temporal gyrus": ("inferiortemporal",),
    "transverse temporal gyrus": ("transversetemporal",),
    "heschl gyrus": ("transversetemporal",),
    "planum temporale": (
        "superiortemporal",
        "supramarginal",
    ),
    "planum polare": ("superiortemporal",),
    "temporal pole": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "entorhinal",
    ),
    "fusiform gyrus": ("fusiform",),
    "parahippocampal gyrus": (
        "parahippocampal",
        "entorhinal",
    ),
    "parahippocampal cortex": ("parahippocampal",),
    "entorhinal cortex": ("entorhinal",),
    "enthorhinal cortex": ("entorhinal",),
    "hippocampus": ("Hippocampus",),
    "anterior hippocampus": ("Hippocampus",),
    "posterior hippocampus": ("Hippocampus",),
    "amygdala": ("Amygdala",),
    "basal amygdala": ("Amygdala",),
    "supramarginal gyrus": ("supramarginal",),
    "angular gyrus": ("inferiorparietal",),
    "inferior parietal lobule": (
        "supramarginal",
        "inferiorparietal",
    ),
    "superior parietal lobule": ("superiorparietal",),
    "precuneus": ("precuneus",),
    "cuneus": ("cuneus",),
    "lingual gyrus": ("lingual",),
    "calcarine cortex": ("pericalcarine",),
    "lateral occipital cortex": ("lateraloccipital",),
    "occipital pole": ("lateraloccipital",),
    "left occipital cortex": (
        "lateraloccipital",
        "cuneus",
        "lingual",
        "pericalcarine",
    ),
    "fusiform and parahippocampal gyri": (
        "fusiform",
        "parahippocampal",
    ),
    "gyrus rectus and orbital gyri": (
        "medialorbitofrontal",
        "lateralorbitofrontal",
    ),
    "inferior ocipital gyrus and occipital pole": ("lateraloccipital",),
    "lingual gyrus and occipital fusiform gyrus": (
        "lingual",
        "fusiform",
    ),
    "medial frontal cortex": (
        "superiorfrontal",
        "medialorbitofrontal",
    ),
    "medial frontal cortex (incl medial segm of sup frontal g)": ("superiorfrontal",),
    "medial segment of precentral gyrus": (
        "paracentral",
        "precentral",
    ),
    "medial segment of superior frontal gyrus": ("superiorfrontal",),
    "opercular part of inferior frontal gyrus": ("parsopercularis",),
    "orbital part of inferior frontal gyrus": ("parsorbitalis",),
    "triangular part of inferior frontal gyrus": ("parstriangularis",),
    "parietal operculum": (
        "supramarginal",
        "postcentral",
    ),
    "postcentral gyrus (including medial segment)": ("postcentral",),
    "superior and middle occipital gyri": (
        "lateraloccipital",
        "superiorparietal",
    ),
    "supplementary motor cortex": ("superiorfrontal",),
    "temporal pole and planum polare": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
    ),
    "central operculum and opercular part of inf frontal g": (
        "precentral",
        "postcentral",
        "parsopercularis",
    ),
    "hippocampus, amygdala, fusiform and parahipocampal g": (
        "Hippocampus",
        "Amygdala",
        "fusiform",
        "parahippocampal",
    ),
    "lateral occipital": ("lateraloccipital",),
    "medial occipital": (
        "pericalcarine",
        "cuneus",
        "lingual",
    ),
    "medial parietal lobe": ("precuneus",),
    "middle and inferior temporal gyrus, temporal pole, and planum polare": (
        "middletemporal",
        "inferiortemporal",
    ),
    "superior, middle, orbital, and anterior part of lateral frontal ctx": (
        "superiorfrontal",
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "lateralorbitofrontal",
    ),
    "transverse temporal gyrus and planum polare": (
        "transversetemporal",
        "superiortemporal",
    ),
    "medial orbital gyrus": ("medialorbitofrontal",),
    "posterior orbital gyrus": ("lateralorbitofrontal",),
    "anterior orbitofrontal gyrus": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "middle orbitofrontal gyrus": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "posterior orbitofrontal gyrus": ("lateralorbitofrontal",),
    "lateral orbitofrontal gyrus": ("lateralorbitofrontal",),
    "orbitofrontal": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "middle frontopolar gyrus": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "transverse frontal gyrus": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "mid cingulate": (
        "caudalanteriorcingulate",
        "posteriorcingulate",
    ),
    "anterior mid cingulate": ("caudalanteriorcingulate",),
    "anterior-mid cingulate": ("caudalanteriorcingulate",),
    "post cingulate": (
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "cingulate gyrus": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "mid insula": ("insula",),
    "inferior precentral gyrus": ("precentral",),
    "inferior postcentral gyrus": ("postcentral",),
    "pars opercularis": ("parsopercularis",),
    "pars triangularis": ("parstriangularis",),
    "pars orbitalis": ("parsorbitalis",),
    "superior parietal gyrus": ("superiorparietal",),
    "middle occipital gyrus": (
        "lateraloccipital",
        "inferiorparietal",
    ),
    "middle occipital": (
        "lateraloccipital",
        "inferiorparietal",
    ),
    "inferior occipital gyrus": ("lateraloccipital",),
    "inferior occipital": ("lateraloccipital",),
    "superior occipital gyrus": (
        "superiorparietal",
        "lateraloccipital",
    ),
    "superior occipital": (
        "superiorparietal",
        "lateraloccipital",
    ),
    "striate cortex": ("pericalcarine",),
    "collateral sulcus": (
        "fusiform",
        "parahippocampal",
        "lingual",
    ),
    "parahippocampal sulcus": ("parahippocampal",),
    "perirhinal cortex": (
        "entorhinal",
        "parahippocampal",
    ),
    "middle hippocampus": ("Hippocampus",),
    "heschl's gyrus": ("transversetemporal",),
    "pre-supplementary motor area": ("superiorfrontal",),
    "middle temporalgyrus": ("middletemporal",),
    "suprior frontal gyrus": ("superiorfrontal",),
    "thalamus": ("Thalamus",),
    "thalamus proper": ("Thalamus",),
    "palladium": ("Pallidum",),
    "ventral dc": ("VentralDC",),
    "cerebellum exterior": ("Cerebellum-Cortex",),
    "cerebellem exterior": ("Cerebellum-Cortex",),
    "caudate": ("Caudate",),
    "putamen": ("Putamen",),
    "pallidum": ("Pallidum",),
    "white matter": ("Cerebral-White-Matter",),
    "wm": ("Cerebral-White-Matter",),
}

#: Coarse region code of Penn-style tables (``ltc``, ``pfc``, ...) -> parcels.
COARSE_DKT: dict[str, tuple[str, ...]] = {
    "ltc": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
    ),
    "stg": (
        "superiortemporal",
        "transversetemporal",
    ),
    "vtc": (
        "fusiform",
        "inferiortemporal",
        "parahippocampal",
    ),
    "mtl": (
        "Hippocampus",
        "Amygdala",
        "entorhinal",
        "parahippocampal",
    ),
    "tpole": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
    ),
    "hippocampus": ("Hippocampus",),
    "amygdala": ("Amygdala",),
    "pfc": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "superiorfrontal",
    ),
    "ifg": (
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
    ),
    "ofc": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "motor": (
        "precentral",
        "paracentral",
    ),
    "somato": ("postcentral",),
    "parietal": (
        "supramarginal",
        "inferiorparietal",
        "superiorparietal",
        "precuneus",
    ),
    "occ": (
        "lateraloccipital",
        "cuneus",
        "lingual",
        "pericalcarine",
    ),
    "cing": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "insula": ("insula",),
    "mtl ctx": (
        "entorhinal",
        "parahippocampal",
    ),
    "basal ganglia": (
        "Putamen",
        "Caudate",
        "Pallidum",
        "Accumbens-area",
    ),
    "amy": ("Amygdala",),
    "hipp": ("Hippocampus",),
    "hip": ("Hippocampus",),
    "ins": ("insula",),
    "ifg;pfc": (
        "parsopercularis",
        "parstriangularis",
        "parsorbitalis",
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "superiorfrontal",
    ),
    "pfc;cing": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "superiorfrontal",
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
        "posteriorcingulate",
        "isthmuscingulate",
    ),
    "pfc;ofc": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "superiorfrontal",
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
}

#: Neuromorphometrics label (``"<abbreviation> <name>"`` as :func:`split_label` reads
#: ``"Left MTG middle temporal gyrus"``; RAM ``wb.region``, SPM's labeled atlas) -> parcels.
NEUROMORPHOMETRICS_DKT: dict[str, tuple[str, ...]] = {
    "acgg anterior cingulate gyrus": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "ains anterior insula": ("insula",),
    "ang angular gyrus": ("inferiorparietal",),
    "aorg anterior orbital gyrus": ("lateralorbitofrontal", "medialorbitofrontal"),
    "calc calcarine cortex": ("pericalcarine",),
    "co central operculum": ("precentral", "postcentral"),
    "cun cuneus": ("cuneus",),
    "ent entorhinal area": ("entorhinal",),
    "fo frontal operculum": ("parsopercularis",),
    "frp frontal pole": (
        "superiorfrontal",
        "rostralmiddlefrontal",
        "medialorbitofrontal",
        "lateralorbitofrontal",
    ),
    "fug fusiform gyrus": ("fusiform",),
    "gre gyrus rectus": ("medialorbitofrontal",),
    "iog inferior occipital gyrus": ("lateraloccipital",),
    "itg inferior temporal gyrus": ("inferiortemporal",),
    "lig lingual gyrus": ("lingual",),
    "lorg lateral orbital gyrus": ("lateralorbitofrontal",),
    "mcgg middle cingulate gyrus": ("caudalanteriorcingulate", "posteriorcingulate"),
    "mfc medial frontal cortex": ("medialorbitofrontal",),
    "mfg middle frontal gyrus": ("rostralmiddlefrontal", "caudalmiddlefrontal"),
    "mog middle occipital gyrus": ("lateraloccipital",),
    "morg medial orbital gyrus": ("medialorbitofrontal",),  # codespell:ignore morg
    "mpog postcentral gyrus medial segment": ("paracentral",),
    "mprg precentral gyrus medial segment": ("paracentral",),
    "msfg superior frontal gyrus medial segment": ("superiorfrontal",),
    "mtg middle temporal gyrus": ("middletemporal",),
    "ocp occipital pole": ("lateraloccipital",),
    "ofug occipital fusiform gyrus": ("fusiform",),
    "opifg opercular part of the inferior frontal gyrus": ("parsopercularis",),
    "orifg orbital part of the inferior frontal gyrus": ("parsorbitalis",),
    "pcgg posterior cingulate gyrus": ("posteriorcingulate", "isthmuscingulate"),
    "pcu precuneus": ("precuneus",),
    "phg parahippocampal gyrus": ("parahippocampal",),
    "pins posterior insula": ("insula",),
    "po parietal operculum": ("supramarginal",),
    "pog postcentral gyrus": ("postcentral",),
    "porg posterior orbital gyrus": ("lateralorbitofrontal", "medialorbitofrontal"),
    "pp planum polare": ("superiortemporal",),
    "prg precentral gyrus": ("precentral",),
    "pt planum temporale": ("superiortemporal", "transversetemporal"),
    "sca subcallosal area": ("medialorbitofrontal",),
    "sfg superior frontal gyrus": ("superiorfrontal",),
    "smc supplementary motor cortex": ("superiorfrontal",),
    "smg supramarginal gyrus": ("supramarginal",),
    "sog superior occipital gyrus": ("superiorparietal", "lateraloccipital"),
    "spl superior parietal lobule": ("superiorparietal",),
    "stg superior temporal gyrus": ("superiortemporal",),
    "tmp temporal pole": (
        "superiortemporal",
        "middletemporal",
        "inferiortemporal",
        "entorhinal",
    ),
    "trifg triangular part of the inferior frontal gyrus": ("parstriangularis",),
    "ttg transverse temporal gyrus": ("transversetemporal",),
    "hippocampus": ("Hippocampus",),
    "amygdala": ("Amygdala",),
    "lateral ventricle": ("Lateral-Ventricle",),
    "inf lat vent": ("Inf-Lat-Vent",),
    "putamen": ("Putamen",),
    "caudate": ("Caudate",),
    "pallidum": ("Pallidum",),
    "thalamus proper": ("Thalamus",),
    "ventral dc": ("VentralDC",),
    "accumbens area": ("Accumbens-area",),
    "cerebellum exterior": ("Cerebellum-Cortex",),
}

#: Medial-temporal labels (RAM ``stein.region``: hippocampal subfields, cortices
#: around them, their white matter) -> parcels.
MTL_DKT: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("ca1", "ca2", "ca3", "dg", "sub"), ("Hippocampus",)),
    "amy": ("Amygdala",),
    "ec": ("entorhinal",),
    "prc": ("entorhinal",),
    "phc": ("parahippocampal",),
    "mtg": ("middletemporal",),
    "middle temporal gyrus": ("middletemporal",),
    "acg": ("rostralanteriorcingulate", "caudalanteriorcingulate"),
    "mcg": ("caudalanteriorcingulate", "posteriorcingulate"),
    "pcg": ("posteriorcingulate", "isthmuscingulate"),
    "mtl wm": ("Cerebral-White-Matter",),
    "temporal wm": ("Cerebral-White-Matter",),
    "dlpfc": ("rostralmiddlefrontal", "caudalmiddlefrontal", "superiorfrontal"),
}

#: Stated DBS target -> its aseg structure (subthalamic nucleus: ``VentralDC``).
TARGET_DKT: dict[str, tuple[str, ...]] = {
    "subthalamic nucleus": ("VentralDC",),
    "stn": ("VentralDC",),
    "zona incerta": ("VentralDC",),
    "gpi": ("Pallidum",),
    "globus pallidus internus": ("Pallidum",),
    "vim": ("Thalamus",),
    "ventral intermediate nucleus": ("Thalamus",),
    "vim thalamus": ("Thalamus",),
}

#: aseg name of older FreeSurfer lookup tables -> its current parcel.
ASEG_DKT: dict[str, tuple[str, ...]] = {
    "Thalamus-Proper": ("Thalamus",),
}

#: VEP atlas region (Wang 2021, NeuroImage), lower-cased and hyphenated (``F2-rostral``,
#: ``Insula-gyri-brevi``) -> parcels, main first; sulci list the gyri on their banks.
#: Periventricular nodular heterotopia (``PNH``), ``Unknown`` and ``CSF`` have none.
VEP_DKT: dict[str, tuple[str, ...]] = {
    "amygdala": ("Amygdala",),
    **dict.fromkeys(
        ("hippocampus", "hippocampus-anterior", "hippocampus-posterior"), ("Hippocampus",)
    ),
    "rhinal-cortex": ("entorhinal", "parahippocampal"),
    "parahippocampal-cortex": ("parahippocampal",),
    "collateral-sulcus": ("parahippocampal", "fusiform", "lingual"),
    "fusiform-gyrus": ("fusiform",),
    "occipito-temporal-sulcus": ("fusiform", "inferiortemporal"),
    "temporal-pole": ("superiortemporal", "middletemporal", "inferiortemporal"),
    **dict.fromkeys(
        ("t1-lateral-anterior", "t1-lateral-posterior", "t1-planum-polare"),
        ("superiortemporal",),
    ),
    "t1-planum-temporale": ("superiortemporal", "transversetemporal"),
    "gyrus-of-heschl": ("transversetemporal",),
    **dict.fromkeys(
        ("sts-anterior", "sts-posterior"), ("superiortemporal", "middletemporal")
    ),
    **dict.fromkeys(("t2-anterior", "t2-posterior"), ("middletemporal",)),
    **dict.fromkeys(
        ("its-anterior", "its-posterior"), ("inferiortemporal", "middletemporal")
    ),
    **dict.fromkeys(("t3-anterior", "t3-posterior"), ("inferiortemporal",)),
    **dict.fromkeys(("insula-gyri-brevi", "insula-gyri-longi"), ("insula",)),
    "claustrum": ("insula", "Putamen", "Cerebral-White-Matter"),
    "orbito-frontal-cortex": ("lateralorbitofrontal", "medialorbitofrontal"),
    "gyrus-rectus": ("medialorbitofrontal",),
    **dict.fromkeys(
        (
            "f1-lateral-prefrontal",
            "f1-lateral-premotor",
            "f1-prefrontal-mesial",
            "sma",
            "presma",
        ),
        ("superiorfrontal",),
    ),
    "sfs-rostral": ("superiorfrontal", "rostralmiddlefrontal"),
    "sfs-caudal": ("superiorfrontal", "caudalmiddlefrontal"),
    "f2-rostral": ("rostralmiddlefrontal",),
    "f2-caudal": ("caudalmiddlefrontal",),
    "middle-frontal-sulcus": ("rostralmiddlefrontal", "caudalmiddlefrontal"),
    "inferior-frontal-sulcus": (
        "rostralmiddlefrontal",
        "caudalmiddlefrontal",
        "parstriangularis",
        "parsopercularis",
    ),
    "f3-pars-opercularis": ("parsopercularis",),
    "f3-pars-triangularis": ("parstriangularis",),
    "f3-pars-orbitalis": ("parsorbitalis",),
    **dict.fromkeys(
        ("precentral-gyrus-head-face", "precentral-gyrus-upper-limb"), ("precentral",)
    ),
    **dict.fromkeys(
        ("precentral-sulcus-inferior-part", "precentral-sulcus-superior-part"),
        ("precentral", "caudalmiddlefrontal"),
    ),
    **dict.fromkeys(
        ("central-sulcus-head-face", "central-sulcus-upper-limb", "central-operculum"),
        ("precentral", "postcentral"),
    ),
    "postcentral-gyrus": ("postcentral",),
    "postcentral-sulcus": ("postcentral", "supramarginal", "superiorparietal"),
    "parietal-operculum": ("supramarginal",),
    **dict.fromkeys(
        ("supramarginal-anterior", "supramarginal-posterior"), ("supramarginal",)
    ),
    "angular-gyrus": ("inferiorparietal",),
    "intraparietal-sulcus": ("superiorparietal", "inferiorparietal", "supramarginal"),
    **dict.fromkeys(
        ("superior-parietal-lobule-p1", "superior-parietal-lobule-p2"),
        ("superiorparietal",),
    ),
    "precuneus": ("precuneus",),
    "parieto-occipital-sulcus": ("precuneus", "cuneus"),
    "marginal-branch-of-the-cingulate-sulcus": ("paracentral", "precuneus"),
    "anterior-cingulate-cortex": ("rostralanteriorcingulate", "caudalanteriorcingulate"),
    "middle-cingulate-cortex-anterior-part": ("caudalanteriorcingulate",),
    "posterior-cingulate-cortex-dorsal": ("posteriorcingulate",),
    "posterior-cingulate-cortex-retrosplenial-gyrus": ("isthmuscingulate",),
    "cuneus": ("cuneus",),
    **dict.fromkeys(("lingual-gyrus", "lingual-sulcus"), ("lingual",)),
    **dict.fromkeys(("o2", "o3"), ("lateraloccipital",)),
    "o4": ("lateraloccipital", "fusiform"),
    "o5": ("lingual", "lateraloccipital"),
    "occipital-pole": ("lateraloccipital", "pericalcarine"),
    "anterior-occipital-sulcus-and-preoccipital-notch": (
        "lateraloccipital",
        "inferiortemporal",
    ),
    **dict.fromkeys(("caudate", "caudate-nucleus"), ("Caudate",)),
    "putamen": ("Putamen",),
    **dict.fromkeys(("thalamus", "thalamus-proper"), ("Thalamus",)),
    **dict.fromkeys(
        ("cerebral-white-matter", "white-matter", "wm-hypointensities"),
        ("Cerebral-White-Matter",),
    ),
}

#: HCP-MMP1 area (``"V1"`` for ``L_V1_ROI``) -> parcels holding >= 10% of its fsaverage
#: vertices: Mills 2016 annotation (figshare 3498446, MNE copy) against the vertex-wise
#: majority ``aparc.DKTatlas`` of 19 FreeSurfer subjects; medial wall: its aseg structure.
HCP_MMP1_DKT: dict[str, tuple[str, ...]] = {
    "1": ("postcentral",),
    "10d": ("superiorfrontal",),
    "10pp": (
        "lateralorbitofrontal",
        "superiorfrontal",
    ),
    "10r": (
        "medialorbitofrontal",
        "superiorfrontal",
    ),
    "10v": (
        "medialorbitofrontal",
        "superiorfrontal",
    ),
    "11l": ("lateralorbitofrontal",),
    "13l": ("lateralorbitofrontal",),
    "2": (
        "postcentral",
        "superiorparietal",
    ),
    "23c": (
        "posteriorcingulate",
        "precuneus",
        "paracentral",
    ),
    "23d": ("posteriorcingulate",),
    "24dd": (
        "paracentral",
        "superiorfrontal",
    ),
    "24dv": (
        "superiorfrontal",
        "posteriorcingulate",
    ),
    "25": (
        "medialorbitofrontal",
        "rostralanteriorcingulate",
    ),
    "31a": (
        "precuneus",
        "posteriorcingulate",
    ),
    "31pd": ("precuneus",),
    "31pv": (
        "isthmuscingulate",
        "precuneus",
    ),
    "33pr": (
        "caudalanteriorcingulate",
        "posteriorcingulate",
    ),
    "3a": (
        "precentral",
        "postcentral",
    ),
    "3b": ("postcentral",),
    "4": (
        "precentral",
        "paracentral",
    ),
    "43": ("precentral",),
    "44": ("parsopercularis",),
    "45": (
        "parstriangularis",
        "parsopercularis",
    ),
    "46": ("rostralmiddlefrontal",),
    "47l": (
        "parsorbitalis",
        "parstriangularis",
    ),
    "47m": (
        "lateralorbitofrontal",
        "parsorbitalis",
    ),
    "47s": ("lateralorbitofrontal",),
    "52": (
        "insula",
        "superiortemporal",
    ),
    "55b": (
        "precentral",
        "caudalmiddlefrontal",
    ),
    "5L": (
        "precuneus",
        "postcentral",
        "paracentral",
    ),
    "5m": ("paracentral",),
    "5mv": (
        "paracentral",
        "precuneus",
    ),
    "6a": (
        "superiorfrontal",
        "caudalmiddlefrontal",
        "precentral",
    ),
    "6d": ("precentral",),
    "6ma": ("superiorfrontal",),
    "6mp": (
        "precentral",
        "superiorfrontal",
        "paracentral",
    ),
    "6r": (
        "precentral",
        "parsopercularis",
    ),
    "6v": ("precentral",),
    "7AL": (
        "superiorparietal",
        "postcentral",
    ),
    "7Am": (
        "precuneus",
        "superiorparietal",
    ),
    "7PC": ("superiorparietal",),
    "7PL": ("superiorparietal",),
    "7Pm": ("precuneus",),
    "7m": ("precuneus",),
    "8Ad": (
        "superiorfrontal",
        "caudalmiddlefrontal",
        "rostralmiddlefrontal",
    ),
    "8Av": ("caudalmiddlefrontal",),
    "8BL": ("superiorfrontal",),
    "8BM": ("superiorfrontal",),
    "8C": (
        "caudalmiddlefrontal",
        "rostralmiddlefrontal",
    ),
    "9-46d": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "9a": ("superiorfrontal",),
    "9m": ("superiorfrontal",),
    "9p": ("superiorfrontal",),
    "A1": ("transversetemporal",),
    "A4": ("superiortemporal",),
    "A5": ("superiortemporal",),
    "AAIC": ("insula",),
    "AIP": (
        "superiorparietal",
        "supramarginal",
    ),
    "AVI": (
        "insula",
        "parsorbitalis",
    ),
    "DVT": (
        "precuneus",
        "cuneus",
        "superiorparietal",
    ),
    "EC": (
        "entorhinal",
        "parahippocampal",
        "Hippocampus",
    ),
    "FEF": (
        "precentral",
        "caudalmiddlefrontal",
    ),
    "FFC": ("fusiform",),
    "FOP1": ("precentral",),
    "FOP2": (
        "precentral",
        "insula",
        "postcentral",
    ),
    "FOP3": (
        "insula",
        "precentral",
        "parsopercularis",
    ),
    "FOP4": (
        "parsopercularis",
        "insula",
    ),
    "FOP5": (
        "parstriangularis",
        "parsopercularis",
    ),
    "FST": (
        "middletemporal",
        "lateraloccipital",
        "inferiortemporal",
    ),
    "H": ("Hippocampus",),
    "IFJa": (
        "parsopercularis",
        "caudalmiddlefrontal",
    ),
    "IFJp": (
        "precentral",
        "caudalmiddlefrontal",
        "parsopercularis",
    ),
    "IFSa": ("parstriangularis",),
    "IFSp": (
        "parsopercularis",
        "parstriangularis",
        "rostralmiddlefrontal",
    ),
    "IP0": ("inferiorparietal",),
    "IP1": (
        "inferiorparietal",
        "superiorparietal",
    ),
    "IP2": (
        "inferiorparietal",
        "supramarginal",
    ),
    "IPS1": ("superiorparietal",),
    "Ig": (
        "insula",
        "postcentral",
    ),
    "LBelt": (
        "superiortemporal",
        "transversetemporal",
    ),
    "LIPd": ("superiorparietal",),
    "LIPv": ("superiorparietal",),
    "LO1": ("lateraloccipital",),
    "LO2": ("lateraloccipital",),
    "LO3": (
        "lateraloccipital",
        "inferiorparietal",
    ),
    "MBelt": (
        "transversetemporal",
        "superiortemporal",
        "insula",
    ),
    "MI": ("insula",),
    "MIP": ("superiorparietal",),
    "MST": (
        "lateraloccipital",
        "middletemporal",
        "inferiorparietal",
    ),
    "MT": (
        "lateraloccipital",
        "inferiorparietal",
    ),
    "OFC": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "OP1": (
        "supramarginal",
        "postcentral",
    ),
    "OP2-3": (
        "postcentral",
        "insula",
    ),
    "OP4": ("postcentral",),
    "PBelt": ("superiortemporal",),
    "PCV": ("precuneus",),
    "PEF": ("precentral",),
    "PF": ("supramarginal",),
    "PFcm": ("supramarginal",),
    "PFm": (
        "inferiorparietal",
        "supramarginal",
    ),
    "PFop": (
        "supramarginal",
        "postcentral",
    ),
    "PFt": (
        "supramarginal",
        "postcentral",
    ),
    "PGi": ("inferiorparietal",),
    "PGp": ("inferiorparietal",),
    "PGs": ("inferiorparietal",),
    "PH": (
        "inferiortemporal",
        "lateraloccipital",
        "fusiform",
    ),
    "PHA1": (
        "parahippocampal",
        "lingual",
    ),
    "PHA2": ("parahippocampal",),
    "PHA3": ("fusiform",),
    "PHT": (
        "middletemporal",
        "inferiortemporal",
    ),
    "PI": ("superiortemporal",),
    "PIT": ("lateraloccipital",),
    "POS1": (
        "precuneus",
        "isthmuscingulate",
    ),
    "POS2": ("precuneus",),
    "PSL": (
        "supramarginal",
        "superiortemporal",
    ),
    "PeEc": (
        "entorhinal",
        "fusiform",
        "parahippocampal",
        "inferiortemporal",
    ),
    "Pir": (
        "insula",
        "superiortemporal",
        "lateralorbitofrontal",
    ),
    "PoI1": (
        "insula",
        "superiortemporal",
    ),
    "PoI2": ("insula",),
    "PreS": (  # codespell:ignore pres
        "parahippocampal",
        "isthmuscingulate",
    ),
    "ProS": (
        "lingual",
        "precuneus",
        "isthmuscingulate",
    ),
    "RI": (
        "supramarginal",
        "superiortemporal",
        "insula",
    ),
    "RSC": (
        "isthmuscingulate",
        "posteriorcingulate",
    ),
    "SCEF": ("superiorfrontal",),
    "SFL": ("superiorfrontal",),
    "STGa": ("superiortemporal",),
    "STSda": ("superiortemporal",),
    "STSdp": (
        "superiortemporal",
        "middletemporal",
    ),
    "STSva": (
        "middletemporal",
        "superiortemporal",
    ),
    "STSvp": ("middletemporal",),
    "STV": (
        "superiortemporal",
        "supramarginal",
    ),
    "TA2": ("superiortemporal",),
    "TE1a": ("middletemporal",),
    "TE1m": ("middletemporal",),
    "TE1p": (
        "middletemporal",
        "inferiortemporal",
    ),
    "TE2a": (
        "inferiortemporal",
        "middletemporal",
    ),
    "TE2p": (
        "inferiortemporal",
        "fusiform",
    ),
    "TF": (
        "inferiortemporal",
        "fusiform",
    ),
    "TGd": (
        "superiortemporal",
        "middletemporal",
    ),
    "TGv": ("inferiortemporal",),
    "TPOJ1": (
        "superiortemporal",
        "middletemporal",
    ),
    "TPOJ2": (
        "middletemporal",
        "inferiorparietal",
    ),
    "TPOJ3": ("inferiorparietal",),
    "V1": (
        "pericalcarine",
        "lingual",
        "lateraloccipital",
    ),
    "V2": (
        "lingual",
        "cuneus",
        "lateraloccipital",
    ),
    "V3": (
        "lateraloccipital",
        "lingual",
        "cuneus",
    ),
    "V3A": (
        "superiorparietal",
        "lateraloccipital",
    ),
    "V3B": (
        "superiorparietal",
        "inferiorparietal",
        "lateraloccipital",
    ),
    "V3CD": (
        "inferiorparietal",
        "lateraloccipital",
    ),
    "V4": (
        "lateraloccipital",
        "lingual",
    ),
    "V4t": ("lateraloccipital",),
    "V6": ("cuneus",),
    "V6A": (
        "superiorparietal",
        "cuneus",
        "precuneus",
    ),
    "V7": ("superiorparietal",),
    "V8": (
        "fusiform",
        "lateraloccipital",
    ),
    "VIP": ("superiorparietal",),
    "VMV1": ("lingual",),
    "VMV2": (
        "lingual",
        "fusiform",
    ),
    "VMV3": ("fusiform",),
    "VVC": ("fusiform",),
    "a10p": (
        "lateralorbitofrontal",
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "a24": ("rostralanteriorcingulate",),
    "a24pr": ("caudalanteriorcingulate",),
    "a32pr": (
        "superiorfrontal",
        "caudalanteriorcingulate",
    ),
    "a47r": (
        "rostralmiddlefrontal",
        "parsorbitalis",
    ),
    "a9-46v": ("rostralmiddlefrontal",),
    "d23ab": (
        "isthmuscingulate",
        "posteriorcingulate",
    ),
    "d32": (
        "superiorfrontal",
        "rostralanteriorcingulate",
    ),
    "i6-8": ("caudalmiddlefrontal",),
    "p10p": (
        "superiorfrontal",
        "rostralmiddlefrontal",
    ),
    "p24": (
        "rostralanteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "p24pr": (
        "posteriorcingulate",
        "caudalanteriorcingulate",
    ),
    "p32": (
        "superiorfrontal",
        "rostralanteriorcingulate",
    ),
    "p32pr": (
        "superiorfrontal",
        "caudalanteriorcingulate",
    ),
    "p47r": (
        "parstriangularis",
        "rostralmiddlefrontal",
    ),
    "p9-46v": ("rostralmiddlefrontal",),
    "pOFC": (
        "lateralorbitofrontal",
        "medialorbitofrontal",
    ),
    "s32": (
        "medialorbitofrontal",
        "rostralanteriorcingulate",
    ),
    "s6-8": ("superiorfrontal",),
    "v23ab": (
        "precuneus",
        "isthmuscingulate",
    ),
}

#: MarsAtlas cortical parcel (full name, as :func:`split_label` lowercases it; Vidal2012's
#: channel descriptions) -> parcels, main one first.
MARSATLAS_DKT: dict[str, tuple[str, ...]] = {
    "anterior cingulate cortex": ("rostralanteriorcingulate", "caudalanteriorcingulate"),
    "caudal dorsolateral prefrontal cortex": (
        "caudalmiddlefrontal",
        "rostralmiddlefrontal",
    ),
    "caudal dorsomedial prefrontal cortex": ("superiorfrontal",),
    "caudal medial visual cortex": ("pericalcarine", "lingual", "cuneus"),
    "caudal middle temporal cortex": ("middletemporal",),
    "caudal superior temporal cortex": ("superiortemporal", "transversetemporal"),
    "cuneus": ("cuneus",),
    "dorsal inferior parietal cortex": ("inferiorparietal", "supramarginal"),
    "dorsolateral motor cortex": ("precentral",),
    "dorsolateral premotor cortex": ("caudalmiddlefrontal", "precentral"),
    "dorsolateral somatosensory cortex": ("postcentral",),
    "dorsomedial motor cortex": ("paracentral", "precentral"),
    "dorsomedial premotor cortex": ("superiorfrontal", "paracentral"),
    "dorsomedial somatosensory cortex": ("paracentral", "postcentral"),
    "insular cortex": ("insula",),
    "isthmus cingulate cortex": ("isthmuscingulate",),
    "lateral visual cortex": ("lateraloccipital",),
    "medial inferior temporal cortex": ("fusiform", "inferiortemporal"),
    "medial parietal cortex": ("precuneus",),
    "medial superior parietal cortex": ("precuneus", "superiorparietal"),
    "mid cingulate cortex": ("caudalanteriorcingulate", "posteriorcingulate"),
    "middle cingulate cortex": ("caudalanteriorcingulate", "posteriorcingulate"),
    "posterior cingulate cortex": ("posteriorcingulate",),
    "rostral dorsal prefrontal cortex": ("superiorfrontal", "rostralmiddlefrontal"),
    "rostral dorsolateral inferior prefrontal cortex": (
        "parstriangularis",
        "rostralmiddlefrontal",
    ),
    "rostral dorsolateral superior prefrontal cortex": (
        "rostralmiddlefrontal",
        "superiorfrontal",
    ),
    "rostral inferior temporal cortex": ("inferiortemporal",),
    "rostral medial prefrontal cortex": ("superiorfrontal", "medialorbitofrontal"),
    "rostral medial visual cortex": ("lingual",),
    "rostral middle temporal cortex": ("middletemporal",),
    "rostral superior temporal cortex": ("superiortemporal",),
    "rostral ventral premotor cortex": ("parsopercularis", "precentral"),
    "rostral ventrolateral prefrontal cortex": ("parsorbitalis", "parstriangularis"),
    "superior parietal cortex": ("superiorparietal",),
    "superior visual cortex": ("lateraloccipital", "cuneus", "superiorparietal"),
    "ventral inferior parietal cortex": ("supramarginal", "inferiorparietal"),
    "ventral motor cortex": ("precentral",),
    "ventral orbito frontal cortex": ("lateralorbitofrontal", "medialorbitofrontal"),
    "ventral somatosensory cortex": ("postcentral",),
    "ventrolateral orbito frontal cortex": ("lateralorbitofrontal", "parsorbitalis"),
    "ventromedial orbito frontal cortex": ("medialorbitofrontal",),
    "ventromedial prefrontal cortex": (
        "medialorbitofrontal",
        "rostralanteriorcingulate",
        "superiorfrontal",
    ),
}

#: Study -> its abbreviations clashing with the shared tables (Jacques' ``MFG``).
STUDY_DKT: dict[str, dict[str, tuple[str, ...]]] = {
    "Miller2019Library": {  # miller2019library._ROLANDIC_CODES / _FACES_CODES
        "dorsal m1": ("precentral",),
        "dorsal s1": ("postcentral",),
        "ventral sensorimotor": (
            "precentral",
            "postcentral",
        ),
        "temporal pole": (
            "superiortemporal",
            "middletemporal",
            "inferiortemporal",
            "entorhinal",
        ),
        "parahippocampal gyrus": (
            "parahippocampal",
            "entorhinal",
        ),
        "inferior temporal gyrus": ("inferiortemporal",),
        "middle temporal gyrus": ("middletemporal",),
        "fusiform gyrus": ("fusiform",),
        "lingual gyrus": ("lingual",),
        "inferior occipital gyrus": ("lateraloccipital",),
        "cuneus": ("cuneus",),
        "post-ventral cingulate gyrus": ("isthmuscingulate",),
        "middle occipital gyrus": ("lateraloccipital",),
        "occipital pole": (
            "lateraloccipital",
            "pericalcarine",
        ),
        "precuneus": ("precuneus",),
        "superior occipital gyrus": (
            "superiorparietal",
            "lateraloccipital",
        ),
        "post-dorsal cingulate gyrus": ("posteriorcingulate",),
    },
    "Jacques2026Concurrent": {
        "hip": ("Hippocampus",),
        "amg": ("Amygdala",),
        "tp": (
            "superiortemporal",
            "middletemporal",
            "inferiortemporal",
        ),
        "phg": (
            "parahippocampal",
            "entorhinal",
        ),
        "antphg": (
            "parahippocampal",
            "entorhinal",
        ),
        "mtg": ("middletemporal",),
        "antmtg": ("middletemporal",),
        "itg": ("inferiortemporal",),
        "antitg": ("inferiortemporal",),
        "antstg": ("superiortemporal",),
        "mtg/itg": (
            "middletemporal",
            "inferiortemporal",
        ),
        "antmtg/itg": (
            "middletemporal",
            "inferiortemporal",
        ),
        "lfg+ots": (
            "fusiform",
            "inferiortemporal",
        ),
        "latfg+ots": (
            "fusiform",
            "inferiortemporal",
        ),
        "mfg+cos": (
            "fusiform",
            "parahippocampal",
        ),
        "mfg+mfs": ("fusiform",),
        "mfs+mfg": ("fusiform",),
        "lfg+mfs": ("fusiform",),
        "mfs+lfg": ("fusiform",),
        "vmo": (  # ventro-medial occipital
            "lingual",
            "pericalcarine",
        ),
        "wm": ("Cerebral-White-Matter",),
        "fg": ("fusiform",),
        "antfg": ("fusiform",),
        "latfg": ("fusiform",),
        "medfg": ("fusiform",),
        "afg": ("fusiform",),
        "pfg": ("fusiform",),
        "lfg": ("fusiform",),
        "mfg": ("fusiform",),
        "iog": ("lateraloccipital",),
        "cos": (
            "fusiform",
            "parahippocampal",
            "lingual",
        ),
        "antcos": (
            "fusiform",
            "parahippocampal",
        ),
        "ots": (
            "fusiform",
            "inferiortemporal",
        ),
        "antots": (
            "fusiform",
            "inferiortemporal",
        ),
        "antits": ("inferiortemporal",),
    },
}
_HEMISPHERE_WORDS = {"left": "L", "right": "R", "lh": "L", "rh": "R", "l": "L", "r": "R"}
#: Lowercased, unspaced parcel name -> parcel, for written-out names ("rostral middle frontal").
_CANONICAL = {
    p.lower().replace("-", "").replace("_", ""): p
    for p in DKT_PARCELS | {k for k in DKT_CANDIDATES if k.islower()}
}


@functools.lru_cache(maxsize=1)
def _lut_names() -> dict[int, str]:
    lut, _ = mne.read_freesurfer_lut()
    return {code: name for name, code in lut.items()}


def split_label(raw: str) -> tuple[str, str]:
    """Key of a shipped region label in the tables above, and its hemisphere.

    Strips atlas prefixes (``AAL3v1:``) and trailing notes (`` (nearest<=8mm)``), reads
    FreeSurfer lookup-table codes (``11138``), AAL ``_L`` / ``_R`` suffixes, FreeSurfer
    ``ctx_lh_`` / ``lh_`` / ``Left-`` prefixes and Brainnetome ``"MTG, Left ..."``
    labels; free text loses a leading hemisphere word and a trailing ``" - anterior"``
    and is lowercased, except written-out parcel names ("rostral middle frontal"),
    which become the parcel.

    Returns:
        The key, and ``"L"`` / ``"R"``, or ``"n/a"`` when the label has no hemisphere.
    """
    label = re.sub(r"\s*\(.*?\)\s*$", "", raw.strip())
    if re.match(r"^[A-Za-z0-9]+:", label):
        label = label.split(":", 1)[1]
    if re.fullmatch(r"\d+(\.0)?", label):
        label = _lut_names().get(int(float(label)), label)
    label = label.replace("&", "_and_")
    if match := re.match(r"^([A-Za-z]+), (Left|Right) ", label):
        return match.group(1), _HEMISPHERE_WORDS[match.group(2).lower()]
    if match := re.match(r"^(?:ctx[-_])?(lh|rh)[-_](.+)$", label):
        return match.group(2), _HEMISPHERE_WORDS[match.group(1)]
    if match := re.match(r"^(Left|Right)[-_](.+)$", label):
        return match.group(2).replace("_", "-"), _HEMISPHERE_WORDS[match.group(1).lower()]
    if match := re.match(r"^(.+)_([LR])$", label):
        return match.group(1), match.group(2)
    if re.match(r"^(G|S|Lat|Pole)_", label):  # Destrieux without hemisphere
        return label, "n/a"
    hemisphere = "n/a"
    words = label.replace("_", " ").split(" - ")[0].strip()
    if match := re.match(r"^(left|right|l|r)\s+(.+)$", words, flags=re.IGNORECASE):
        hemisphere, words = _HEMISPHERE_WORDS[match.group(1).lower()], match.group(2)
    words = re.sub(r"\s+", " ", words.lower()).strip()
    return _CANONICAL.get(words.replace(" ", "").replace("-", ""), words), hemisphere
