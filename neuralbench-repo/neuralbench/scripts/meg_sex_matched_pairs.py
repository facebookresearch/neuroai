# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""meg/sex's test participants: male-female pairs matched on head geometry.

Head geometry predicts sex in MEG (larger heads sit differently in the helmet), so
meg/sex tests on male-female pairs that a model of geometry alone cannot tell apart.
Per study of the task:

1. each participant's head geometry, from the CTF header of the rest recording
   (:func:`geometry`): fiducial width (LPA-RPA), nasion to ear midpoint, and the
   head's position in the helmet (head-to-device translation and rotation);
2. ``P(male | geometry)``, cross-fitted: 5-fold logistic regression over all the
   study's participants;
3. greedy nearest-propensity male-female pairs within ``CALIPER``, drawn from the
   participants that MEG pretraining already holds out (:data:`HELD_OUT`): the test
   and validation participants of WAND's and NIMH's split by participant ID, and
   for MOUS meg/sex's original 44 (matched with the head-shape extent too, by a
   script that was not kept; MOUS's reading and listening studies hold them out).

``main`` prints the test list of the task config, and the balanced accuracy of a
geometry-only model on it, per study and pooled, trained on the other participants
(near 50% on matched pairs, against 75-85% on random ones).

Usage::

    python -m neuralbench.scripts.meg_sex_matched_pairs [--out geometry.csv]
"""

import argparse
import typing as tp

import mne
import numpy as np
import pandas as pd
import pydantic
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import neuralset as ns
from neuralbench.config_manager import _ensure_initialized
from neuralbench.experiment_config import merge_task_config
from neuralset.events.utils import extract_events

FEATURES = ("width", "nasion", "tx", "ty", "tz", "rx", "ry", "rz")
CALIPER = 0.02
SEED = 0
#: The participants of each study that MEG pretraining holds out: the ``test`` (and
#: ``val``) participants of the split step of a NeuralBench task ``(task, dataset)``
HELD_OUT: dict[str, tuple[str, str | None, tuple[str, ...]]] = {
    # meg/sex's original default dataset: its 44 test participants
    "Schoffelen2019TwoRest": ("sex", "Schoffelen2019TwoRest", ("test",)),
    # the split by participant ID of every WAND / NIMH task (strict recipes: + val)
    "McNabb2025Wand": ("age", "McNabb2025Wand", ("test", "val")),
    "Nugent2022NimhRest": ("p3", None, ("test", "val")),  # NIMH oddball's
}


def geometry(info: mne.Info) -> dict[str, float]:
    """Head geometry (mm, degrees) from the measurement *info* of a CTF recording."""
    fid = {d["ident"]: d["r"] * 1000 for d in info["dig"] if d["kind"] == 1}
    lpa, nasion, rpa = (fid[k] for k in (1, 2, 3))  # FIFFV_POINT_LPA, _NASION, _RPA
    head_to_device = np.linalg.inv(info["dev_head_t"]["trans"])
    rot = Rotation.from_matrix(head_to_device[:3, :3]).as_euler("xyz", degrees=True)
    tx, ty, tz = head_to_device[:3, 3] * 1000
    return dict(
        width=float(np.linalg.norm(lpa - rpa)),
        nasion=float(np.linalg.norm(nasion - (lpa + rpa) / 2)),
        tx=tx, ty=ty, tz=tz, rx=rot[0], ry=rot[1], rz=rot[2],
    )  # fmt: skip


def _events(study: dict[str, tp.Any]) -> pd.DataFrame:
    chain = pydantic.TypeAdapter(ns.Step).validate_python(study)
    events = chain.run()
    return events[events.type == "Meg"]


def participants() -> pd.DataFrame:
    """One row per participant of meg/sex (its study chain before the split): study,
    sex (``M`` / ``F``), whether pretraining holds them out, and head geometry."""
    study = dict(merge_task_config("meg", "sex")["data"]["study"])
    study.pop("split")
    meg = _events(study).drop_duplicates("subject").set_index("subject")
    meg["sex"] = meg.sex.str[0].str.upper()
    meg["held_out"] = False
    for name, (task, dataset, splits) in HELD_OUT.items():
        split = merge_task_config("meg", task, dataset)["data.study.split"]
        own = meg[meg.study == name].reset_index()
        own = pydantic.TypeAdapter(ns.Step).validate_python(dict(split)).run(own)
        meg.loc[own.subject[own.split.isin(splits)], "held_out"] = True
    events = extract_events(meg.reset_index())  # each recording, as its study reads it
    infos = [e.read().info for e in events if isinstance(e, ns.events.etypes.Meg)]
    rows = pd.DataFrame([geometry(info) for info in infos], index=meg.index)
    return pd.concat([meg[["study", "sex", "held_out"]], rows], axis=1)


def _model() -> tp.Any:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def propensity(df: pd.DataFrame) -> pd.Series:
    """Cross-fitted ``P(male | geometry)`` over the participants of one study."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    y = (df.sex == "M").to_numpy()
    proba = cross_val_predict(
        _model(), df[list(FEATURES)], y, cv=cv, method="predict_proba"
    )
    return pd.Series(proba[:, 1], index=df.index)


def match(df: pd.DataFrame, caliper: float = CALIPER) -> list[tuple[str, str]]:
    """Greedy male-female pairs on ``df.prop``: each man, lowest propensity first,
    takes the nearest woman left within *caliper*."""
    females = df.prop[df.sex == "F"]
    pairs = []
    for male, prop in df.prop[df.sex == "M"].sort_values().items():
        if females.empty:
            break
        distance = (females - prop).abs()
        if distance.min() <= caliper:
            pairs.append((str(male), str(distance.idxmin())))
            females = females.drop(distance.idxmin())
    return pairs


def test_participants(df: pd.DataFrame) -> list[str]:
    """MOUS's held-out participants, and the matched pairs of the other studies'."""
    out = []
    for name, group in df.groupby("study"):
        held = group[group.held_out]
        if name == "Schoffelen2019TwoRest":  # already matched
            out += list(held.index)
            continue
        group = group.assign(prop=propensity(group))
        out += [s for pair in match(group[group.held_out]) for s in pair]
    assert df.held_out[out].all() and (df.sex[out] == "M").mean() == 0.5
    return sorted(out)


def geometry_baseline(df: pd.DataFrame, test: list[str]) -> pd.Series:
    """Balanced accuracy (%) of geometry alone on the *test* participants, trained on
    the others: per study, and pooled (one model with a study indicator)."""
    is_test = df.index.isin(test)
    y = df.sex == "M"
    scores = {}
    for name, group in df.groupby("study"):
        train, held = ~group.index.isin(test), group.index.isin(test)
        model = _model().fit(group.loc[train, list(FEATURES)], y[group.index][train])
        pred = model.predict(group.loc[held, list(FEATURES)])
        scores[name] = balanced_accuracy_score(y[group.index][held], pred)
    x = pd.concat([df[list(FEATURES)], pd.get_dummies(df.study, dtype=float)], axis=1)
    pred = _model().fit(x[~is_test], y[~is_test]).predict(x[is_test])
    scores["pooled"] = balanced_accuracy_score(y[is_test], pred)
    return 100 * pd.Series(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", help="CSV of the participants' geometry and split")
    args = parser.parse_args()
    _ensure_initialized()
    mne.set_log_level("ERROR")
    df = participants()
    test = test_participants(df)
    if args.out:
        df.assign(test=df.index.isin(test)).to_csv(args.out)
    ids = [s.split("/", 1)[1] for s in test]
    print(
        f"{len(test)} test participants:", df.loc[test].groupby("study").size().to_dict()
    )
    print("subject.str.split('/').str[1] in", ids)
    print(
        "geometry-only balanced accuracy (%):",
        geometry_baseline(df, test).round(1).to_dict(),
    )


if __name__ == "__main__":
    main()
