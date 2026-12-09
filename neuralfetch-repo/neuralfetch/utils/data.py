# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Study data helpers: events annotation, file scanning, and dataset acquisition."""

import logging
import os
import tempfile
import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from tqdm import tqdm

from neuralfetch.download import download_file, extract_zip

logger = logging.getLogger(__name__)


def first_event_in_windows(
    starts: np.ndarray,
    stops: np.ndarray,
    event_times: np.ndarray,
    *,
    closed: tp.Literal["left", "right"] = "left",
) -> np.ndarray:
    """Indices of the first sorted ``event_times`` in each window, or -1 if absent.

    ``closed="left"`` selects [start, stop); ``closed="right"`` selects (start, stop].
    Inputs share a time axis; ``event_times`` must be sorted ascending.
    """
    indices = np.searchsorted(
        event_times, starts, side="left" if closed == "left" else "right"
    )
    paired = indices < len(event_times)
    times = event_times[indices[paired]]
    paired[paired] &= (
        times < stops[paired] if closed == "left" else times <= stops[paired]
    )
    return np.where(paired, indices, -1)


def first_valid_response_per_group(
    responses: pd.DataFrame, group_column: str
) -> pd.DataFrame:
    """First nonpremature response per group, retaining its reaction time and metadata."""
    return (
        responses[responses["reaction_time"] >= 0]
        .sort_values("start", kind="mergesort")
        .drop_duplicates(group_column, keep="first")
    )


def latest_existing_file(paths: tp.Iterable[Path]) -> Path | None:
    """Last file in lexical path order, ignoring directories and broken links."""
    return max((p for p in paths if p.is_file()), default=None)


def add_sentences(
    events: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    column_to_group: str = "sequence_id",
) -> pd.DataFrame:
    """
    Add sentence-level information to the events DataFrame based on the sequence_id column.
    """

    assert column_to_group in events.columns
    assert "Sentence" not in events.type.unique()

    if "timeline" in events.columns and len(events.timeline.unique()) > 1:
        # apply to each timeline
        timelines = []
        for _, df in tqdm(events.groupby("timeline"), "Adding sentences"):
            df = add_sentences(df, ratios, column_to_group)
            timelines.append(df)
        return pd.concat(timelines)
    events["stop"] = events.start + events.duration

    words = events.query('type=="Word"')
    assert all(words.start.diff().dropna() >= 0)  # type: ignore

    # Add sentence-level information
    words = events.query('type=="Word"')
    sentences = []
    for _, sent in words.groupby(column_to_group, sort=False):
        # Find all events within the sentence
        duration = sent.stop.max() - sent.start.min() + 1e-8

        sentence = " ".join(sent.text)
        events.loc[sent.index, "sentence"] = sentence

        # Add Sentence event
        to_add = sent.iloc[0].to_dict()
        to_add["type"] = "Sentence"
        to_add["text"] = " ".join(sent.text)
        to_add["start"] = sent.start.min() - 1e-8
        to_add["duration"] = duration
        to_add["stop"] = sent.stop.max()
        sentences.append(to_add)

    events = pd.concat([events, pd.DataFrame(sentences)], ignore_index=True)
    events = events.sort_values("start")
    events = events.reset_index(drop=True)

    return events


def scan_files(
    path: str | Path,
    stopping_criterion: tp.Callable[[str], bool] | None = None,
) -> tp.Iterator[str]:
    """Recursively yield file paths from given directory.

    Parameters
    ----------
    path :
        Directory path to scan for files recursively.
    stopping_criterion :
        Callable that returns True if the current node/leaf should be yielded instead of scanned
        further. E.g. useful to catch recordings of neuro data format that are saved as folders,
        e.g. the CTF format (MEG) saves recordings as folders with a .ds extension.

    Note
    ----
    About 2x faster than a combination of Path.iterdir and Path.rglob for walking through
    Obeid2016's directory.
    """
    stopping_criterion = stopping_criterion or (lambda x: False)
    for entry in sorted(os.scandir(path), key=lambda e: e.name):
        if stopping_criterion(entry.name) or not entry.is_dir(follow_symlinks=False):
            yield entry.path
        else:
            yield from scan_files(entry.path, stopping_criterion=stopping_criterion)


def ensure_imagenet22k(
    custom_path: Path | str | None = None,
    fail_on_error: bool = False,
) -> Path:
    """Ensure ImageNet-22k dataset exists, providing download instructions if not.

    Parameters
    ----------
    custom_path : Path | str | None, optional
        Custom path where ImageNet-22k is or should be located. If None,
        reads ``NEURALSET_IMAGENET22K`` env var; raises if unset.
    fail_on_error : bool, optional
        If True, raise an exception if ImageNet-22k is not found. If False (default),
        log a warning and continue.

    Returns
    -------
    Path
        Path to the ImageNet-22k directory (may not exist if not yet downloaded).
    """
    if custom_path is None:
        env = os.environ.get("NEURALSET_IMAGENET22K")
        if env is None:
            raise RuntimeError(
                "ImageNet-22k path not configured.\n"
                "Please export NEURALSET_IMAGENET22K=/path/to/imagenet-22k "
                "or pass custom_path= to ensure_imagenet22k()."
            )
        imagenet_path = Path(env)
    else:
        imagenet_path = Path(custom_path).resolve(strict=False)

    if imagenet_path.exists():
        logger.info(f"ImageNet-22k found at {imagenet_path}")
        return imagenet_path

    logger.warning(f"ImageNet-22k not found at expected location: {imagenet_path}")
    logger.info("\n" + "=" * 80)
    logger.info("ImageNet-22k is required for natural image stimuli.")
    logger.info("=" * 80)
    logger.info("\nImageNet-22k (ImageNet-21k) Access Instructions:")
    logger.info("1. Visit the ImageNet website: https://image-net.org/")
    logger.info("2. Create an account or log in")
    logger.info("3. Review and agree to the ImageNet Terms of Access")
    logger.info("4. Request access to ImageNet-22k (Fall 2011 release or later)")
    logger.info(
        "5. Follow their download instructions (typically via direct download or torrent)"
    )
    logger.info("6. Extract the dataset to maintain synset folder structure:")
    logger.info("   imagenet-22k/")
    logger.info("     n01440764/  (synset folders)")
    logger.info("       n01440764_00001.JPEG")
    logger.info("       ...")
    logger.info("     ...")
    logger.info(f"7. Place the dataset at: {imagenet_path}")
    logger.info("\nDataset Details:")
    logger.info("- Size: ~1.3 TB compressed, ~1.5 TB uncompressed")
    logger.info("- Images: ~14 million")
    logger.info("- Classes: ~21,841 WordNet synsets")
    logger.info("- Format: JPEG images organized by synset folders")
    logger.info("\nAlternative:")
    logger.info("- Check if your institution has a local copy")
    logger.info("- Contact your system administrator for access")
    logger.info("=" * 80)

    if fail_on_error:
        raise RuntimeError(
            f"ImageNet-22k required but not found at {imagenet_path}. "
            "Please obtain access from https://image-net.org/"
        )

    logger.info(
        "\nContinuing without ImageNet-22k. Study may fail if natural image "
        "stimuli are required."
    )
    return imagenet_path


THINGS_PASSWORD_ENV = "NEURALFETCH_THINGS_PASSWORD"


def download_things_images(
    study_path: Path,
    fail_on_error: bool = False,
) -> Path:
    """Download THINGS-images dataset if not already present.

    THINGS-images contains the full image database (~1,854 object concepts)
    organized by category folders. The dataset is shared across multiple
    THINGS-related studies (Hebart2023ThingsFmri, Gifford2022ThingsEeg, Grootswagers2022ThingsEeg2, etc.).

    Full license terms: https://osf.io/jum2f/files/52wrx

    Parameters
    ----------
    study_path : Path
        Path to the study directory. THINGS-images should be in the parent
        directory as a sibling folder.
    fail_on_error : bool, optional
        If True, raise an exception if THINGS-images cannot be obtained.
    """
    things_images_path = (study_path / ".." / "THINGS-images").resolve(strict=False)

    if things_images_path.exists():
        logger.info(f"THINGS-images found at {things_images_path}")
        return things_images_path

    logger.warning(f"THINGS-images not found at expected location: {things_images_path}")

    # License gate: only required once we actually need to download (an
    # already-present dataset above short-circuits before this).
    password = os.environ.get(THINGS_PASSWORD_ENV)
    if not password:
        raise RuntimeError(
            "THINGS-images requires accepting a license agreement.\n"
            f"Please export {THINGS_PASSWORD_ENV}=<pwd> where the password can be found "
            "in password_images.txt at https://osf.io/jum2f/files/52wrx"
        )

    zip_url = "https://files.osf.io/v1/resources/jum2f/providers/osfstorage/670d6f7dbce84f4a7bb9371b"
    print("\nDownloading images_THINGS.zip...")
    logger.info(f"Downloading from {zip_url}")

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
        tmp_path = Path(tmp_file.name)
    tmp_path.unlink()

    try:
        download_file(zip_url, tmp_path, show_progress=True)
        print("Download complete!")

        extract_path = things_images_path.parent
        print(f"\nExtracting images_THINGS.zip to {extract_path}...")
        print("This may take ~1 hour...")
        logger.info(f"Extracting THINGS-images to {extract_path}")
        extract_zip(tmp_path, extract_path, password=password, remove_after=True)
        extracted_folder = extract_path / "object_images"
        extracted_folder.rename(things_images_path)

        print(f"\nTHINGS-images successfully installed at {things_images_path}")
        logger.info(f"THINGS-images installed at {things_images_path}")
        return things_images_path

    except Exception as e:
        logger.error(f"Error downloading or extracting THINGS-images: {e}")
        print(f"\nError: {e}")
        if tmp_path.exists():
            tmp_path.unlink()
        if fail_on_error:
            raise RuntimeError(f"Failed to download THINGS-images: {e}") from e
        return things_images_path


def load_brainmarks_split(
    dataset: str,
    subject_col: str = "sub",
) -> dict[str, str]:
    """Return a subject-ID → split mapping from a Brainmarks HuggingFace dataset.

    Reads ``train`` / ``validation`` / ``test`` Arrow shards from::

        $NEURALSET_BRAINMARKS_FOLDER/<dataset>.arrow/

    ``NEURALSET_BRAINMARKS_FOLDER`` is the folder holding the Brainmarks evaluation
    datasets (https://github.com/MedARC-AI/brainmarks).

    Args:
        dataset: Dataset name **without** the ``.arrow`` suffix, e.g.
            ``"abide.flat"``, ``"adhd200.flat"``, ``"adni.schaefer400"``.
        subject_col: Column holding the subject ID (default ``"sub"``).

    Returns:
        ``{subject_id: split_name}`` where *split_name* is one of
        ``"train"``, ``"validation"``, ``"test"``.
        Returns an empty dict (with a warning) if the env var is unset
        or the dataset directory does not exist.
    """
    import pyarrow as pa

    brainmarks_folder = os.environ.get("NEURALSET_BRAINMARKS_FOLDER")
    if not brainmarks_folder:
        logger.warning(
            "NEURALSET_BRAINMARKS_FOLDER is not set; cannot load Brainmarks split for %r",
            dataset,
        )
        return {}

    dataset_dir = Path(brainmarks_folder) / f"{dataset}.arrow"
    if not dataset_dir.exists():
        logger.warning("Brainmarks dataset not found: %s", dataset_dir)
        return {}

    result: dict[str, str] = {}
    for split in ("train", "test", "validation"):
        split_dir = dataset_dir / split
        if not split_dir.exists():
            continue
        for f in sorted(split_dir.glob("data-*.arrow")):
            with pa.memory_map(str(f), "r") as src:
                for batch in pa.ipc.open_stream(src):
                    for sub in batch.column(subject_col).to_pylist():
                        result[str(sub)] = split
    return result


def brainvision_segments(vhdr: Path) -> tuple[np.ndarray, float]:
    """Start times (s) of a BrainVision recording's segments then its end, and its
    sampling rate."""
    raw = mne.io.read_raw_brainvision(vhdr, verbose="ERROR")
    is_new = [d.startswith("New Segment") for d in raw.annotations.description]
    # MNE drops the first segment's marker, at sample 0
    starts = np.union1d([0.0], raw.annotations.onset[is_new])
    sfreq = raw.info["sfreq"]
    return np.append(starts, raw.n_times / sfreq), sfreq
