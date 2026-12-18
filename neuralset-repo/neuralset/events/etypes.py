# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Event handling classes and functions.

The class `Event` and its children (e.g. `Audio`, `Word`, etc.) define the
expected fields for each event type.
"""

import hashlib
import logging
import typing as tp
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic

from neuralset import utils
from neuralset.base import FmriSpec, Frequency, StrCast

from .base import BaseDataEvent as BaseDataEvent
from .base import BaseSplittableEvent as BaseSplittableEvent
from .base import Event as Event
from .base import EventTypesHelper as EventTypesHelper

logger = logging.getLogger(__name__)


class Image(BaseDataEvent):
    """Image event with optional caption.

    Requires :code:`pillow>=9.2.0` to be installed.

    Parameters
    ----------
    caption : str, optional
        Caption or description of the image. Multiple captions should be
        newline-separated. Default: ""

    Returns
    -------
    PIL.Image
        RGB PIL Image object when :code:`read()` is called

    Warnings
    --------
    Image events with duration <= 0 will be logged as ignored

    Examples
    --------
    .. code-block:: python

        img_event = Image(start=1.0, timeline="exp", filepath="img.jpg",
                         duration=2.0, caption="A cat")
        pil_image = img_event.read()
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("pillow>=9.2.0",)
    caption: str = ""

    def _read(self) -> tp.Any:
        # pylint: disable=import-outside-toplevel
        import PIL.Image  # noqa

        return PIL.Image.open(self.filepath).convert("RGB")

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self.duration <= 0:
            logger.info("Image event has null duration and will be ignored.")


class Audio(BaseSplittableEvent):
    """Audio event corresponding to a WAV file.

    Requires :code:`soundfile` to be installed.

    Parameters
    ----------
    modality : Literal["heard", "spoken"], optional
        Whether the participant heard the sound, or produced it (e.g. a
        recording of their own voice). Default: None
    channel : int, optional
        Read only this channel of the file (e.g. a stereo wav whose other channel
        carries triggers); ``None`` reads every channel. Default: None

    Returns
    -------
    torch.Tensor
        Audio tensor of shape (num_samples, num_channels) when :code:`read()` is called

    Notes
    -----
    - Frequency and duration are read from the file metadata if not provided
    - Supports partial loading via offset and duration
    - Mono audio is reshaped to (N, 1)

    Examples
    --------
    .. code-block:: python

        audio = Audio(start=0, timeline="audio_exp", filepath="speech.wav")
        audio_tensor = audio.read()  # Returns torch.Tensor
        print(audio_tensor.shape)  # (num_samples, num_channels)
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("soundfile",)
    modality: tp.Literal["heard", "spoken"] | None = None
    channel: int | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        if self._missing_duration_or_frequency():
            import soundfile

            self._check_filepath(error=True)
            info = soundfile.info(str(self.filepath))
            self._fill_from_file(info.samplerate, info.duration)
        super().model_post_init(log__)

    def to_dict(self) -> dict[str, tp.Any]:
        out = super().to_dict()
        if self.channel is None:  # events without a channel keep their columns
            del out["channel"]
        return out

    def _splittable_event_uid(self) -> str:
        uid = super()._splittable_event_uid()
        # one channel's features apart from the whole file's
        return uid if self.channel is None else f"{uid}_ch{self.channel}"

    def _read(self) -> tp.Any:
        import soundfile
        import torch

        self._check_filepath(error=True)
        sr = Frequency(self.frequency)
        offset = sr.to_ind(self.offset)
        num = sr.to_ind(self.duration)
        fp = str(self.filepath)
        wav = soundfile.read(fp, start=offset, frames=num)[0]
        if self.channel is not None:
            wav = wav.reshape(len(wav), -1)[:, self.channel]
        if len(wav) < num:
            utils.warn_once(
                f"Audio event reads past the end of {fp} (offset={self.offset}s, "
                f"duration={self.duration}s): got {len(wav)} of {num} samples"
            )
        out = torch.Tensor(wav)
        if out.ndim == 1:
            out = out[:, None]
        return out  # (Nsamples, Nchannels), as in scipy.io.wavfile.write


class Video(BaseSplittableEvent):
    """Video event with support for partial loading.

    Requires :code:`moviepy>=2.1.2` to be installed.

    Notes
    -----
    - FPS (as frequency) and duration are read from the file if not provided
    - Supports partial loading via offset and duration
    - :meth:`read` returns a moviepy VideoFileClip

    Examples
    --------
    .. code-block:: python

        video = Video(start=0, timeline="video_exp", filepath="video.mp4",
                     offset=5.0, duration=10.0)
        clip = video.read()  # Returns 10-second clip starting at 5s
    """

    requirements: tp.ClassVar[tuple[str, ...]] = ("moviepy>=2.1.2",)

    def model_post_init(self, log__: tp.Any) -> None:
        if self._missing_duration_or_frequency():
            from moviepy import VideoFileClip  # noqa

            self._check_filepath(error=True)
            video = VideoFileClip(str(self.filepath))
            self._fill_from_file(video.fps, video.duration)
            video.close()
        super().model_post_init(log__)

    def _read(self) -> tp.Any:
        from moviepy import VideoFileClip  # noqa

        self._check_filepath(error=True)
        with utils.ignore_all():
            clip = VideoFileClip(str(self.filepath))
            start, end = self.offset, self.offset + self.duration
            if end > clip.duration + 1e-6:
                raise ValueError(
                    f"Requested end {end} exceeds video duration {clip.duration}"
                )
            # offset + (file duration - offset) can overshoot by one ulp
            clip = clip.subclipped(start, min(end, clip.duration))
        return clip


class Kinematics(BaseSplittableEvent):
    """Kinematics timeseries, generic across datasets.

    ``filepath`` is a :class:`~neuralset.events.study.SpecialLoader` JSON whose
    study method returns a dict mapping measurement names to float arrays of shape
    ``(time, n_features_for_measurement)``, or a ``.npz`` file of such arrays.
    :meth:`read` crops them to ``[offset, offset + duration]`` at ``frequency``
    (Hz), both required.
    """

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        if self._missing_duration_or_frequency():
            raise ValueError(
                "Kinematics requires `frequency` and `duration` to be non-zero (Hz) "
                f"to support time-to-sample cropping. Got {self.frequency} and {self.duration}."
            )

    def _read(self) -> tp.Any:
        filepath = str(self.filepath)
        if filepath.endswith(".npz"):
            return dict(np.load(filepath))
        raise RuntimeError(
            "Kinematics expects `filepath` to be a SpecialLoader JSON created by the study "
            "(so the loader can handle dataset-specific .mat/.h5py parsing) or a .npz file "
            f"containing the data. Got {self.filepath}"
        )

    def read(self) -> dict[str, np.ndarray]:
        data = super().read()
        assert isinstance(data, dict), (
            f"Kinematics expects `filepath` to resolve to a dict of measurement arrays, got {type(data).__name__}."
        )
        out: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float32) for k, v in data.items()
        }
        sr = Frequency(self.frequency)
        start_ind = sr.to_ind(self.offset)
        n_ind = sr.to_ind(self.duration)
        end_ind = start_ind + n_ind
        for k, arr in out.items():
            out[k] = arr[start_ind:end_ind]
        return out


class BaseText(Event):
    """Base class for text-based events.

    Parameters
    ----------
    language : str, optional
        ISO language code (e.g., 'en', 'fr'). Default: ""
    text : str
        The text content (must be non-empty)
    context : str, optional
        Contextual information (e.g., preceding words). Default: ""
    modality : Literal["heard", "read", "spoken", "signed", "imagined", "typed", "written", "caption"], optional
        Modality of the text event, "spoken" and "signed" for the participant's own
        speech and signing.
        Default: None

    Raises
    ------
    ValidationError
        If text is empty (min_length=1)
    """

    text: str = pydantic.Field(..., min_length=1)
    language: str = ""
    context: str = ""
    modality: (
        tp.Literal[
            "heard", "read", "spoken", "signed", "imagined", "typed", "written", "caption"
        ]
        | None
    ) = None


class Text(BaseText):
    """General text event, possibly containing multiple sentences."""


class Sentence(BaseText):
    """Single sentence text event with optional context information."""


class Word(BaseText):
    """Single word event with optional sentence information.

    Parameters
    ----------
    sentence : str, optional
        Full sentence containing this word. Default: ""
    sentence_char : int, optional
        Character position of the word in the sentence. Default: None

    """

    sentence: str = ""
    sentence_char: int | None = None


class Phoneme(BaseText):
    """Single phoneme event."""

    sentence: str = ""


class Syllable(BaseText):
    """Single syllable event."""

    sentence: str = ""


class Keystroke(BaseText):
    """Keystroke event with associated text."""

    sentence: str = ""


def _read_only_array(dtype: type) -> tp.Callable[[tp.Any], np.ndarray]:
    def validate(value: tp.Any) -> np.ndarray:
        out: np.ndarray = np.array(value, dtype=dtype)
        if out.ndim != 1:
            raise ValueError(f"Expected a 1D array, got shape {out.shape}")
        out.flags.writeable = False  # values derived from it are cached
        return out

    return validate


# 1D, so that parquet can store them
_Floats = tp.Annotated[np.ndarray, pydantic.PlainValidator(_read_only_array(np.float64))]
_Ints = tp.Annotated[np.ndarray, pydantic.PlainValidator(_read_only_array(np.int32))]


class AlignedText(BaseText):
    """Text aligned with its words, for word-level features without Word events.

    Word ``i`` spans ``text[word_char_starts[i]:word_char_stops[i]]`` and times
    ``[start + word_starts[i], start + word_starts[i] + word_durations[i])``.
    A sibling of ``Text``, so that ``"Text"`` transforms and extractors ignore it.
    Build these events with
    :class:`~neuralset.events.transforms.text.AddAlignedTexts`.
    """

    word_starts: _Floats  # seconds, relative to start
    word_durations: _Floats
    word_char_starts: _Ints  # offsets in text
    word_char_stops: _Ints
    #: time step (s) of the word onsets setting windows of a duration (see
    #: :meth:`onset_ticks`), so that windows and cache uids are robust to float noise
    ONSET_TICK: tp.ClassVar[float] = 1e-3
    _max_word_duration: float = 0.0
    _time_sorted: bool = True
    _content_uid: str = ""
    _onsets_uid: str = ""

    def model_post_init(self, log__: tp.Any) -> None:
        super().model_post_init(log__)
        arrays = [
            self.word_starts,
            self.word_durations,
            self.word_char_starts,
            self.word_char_stops,
        ]
        lengths = {len(a) for a in arrays}
        if len(lengths) != 1 or not len(self.word_starts):
            msg = "AlignedText word arrays must have the same non-zero length, "
            msg += f"got lengths {[len(a) for a in arrays]}"
            raise ValueError(msg)
        if np.any(self.word_durations < 0):
            raise ValueError("AlignedText word_durations must be >= 0")
        char_starts, char_stops = self.word_char_starts, self.word_char_stops
        if char_starts.min() < 0 or char_stops.max() > len(self.text):
            raise ValueError("AlignedText word characters must fall within text")
        if np.any(char_stops <= char_starts):
            raise ValueError("AlignedText words must span at least one character")
        if np.any(np.diff(char_starts) < 0):
            raise ValueError("AlignedText word_char_starts must be non-decreasing")
        self._max_word_duration = float(self.word_durations.max())
        self._time_sorted = not np.any(np.diff(self.word_starts) < 0)

    def __eq__(self, other: object) -> bool:
        # the default comparison is ambiguous for array fields
        if not isinstance(other, AlignedText):
            return NotImplemented
        return all(
            np.array_equal(value, other_value)
            if isinstance(value, np.ndarray)
            else value == other_value
            for (_, value), (_, other_value) in zip(self, other)
        )

    def overlapping_words(self, start: float, stop: float) -> np.ndarray:
        """Indices of the words overlapping [start, stop)."""
        first, last = 0, len(self.word_starts)
        if self._time_sorted:  # binary search, as in the segments' event store
            # slightly widened, the exact test below being in absolute time
            bounds = [start - self._max_word_duration - 1e-6, stop + 1e-6]
            first, last = np.searchsorted(self.word_starts, np.array(bounds) - self.start)
        starts = self.start + self.word_starts[first:last]
        overlapping = starts < stop
        overlapping &= starts + self.word_durations[first:last] > start
        return first + np.flatnonzero(overlapping)

    def onset_ticks(self) -> np.ndarray:
        """Word onsets in ticks of ``ONSET_TICK`` after the first one, made
        non-decreasing (alignments may slightly overlap words) so that windows
        of a duration are ranges of words."""
        onsets = np.maximum.accumulate(self.word_starts)
        return np.round((onsets - onsets[0]) / self.ONSET_TICK).astype(np.int64)

    def content_uid(self) -> str:
        """Identifier of the text and its word spans, so not of word timings:
        identical stimuli share it."""
        if not self._content_uid:  # needed at each extraction, but O(n_words)
            spans = np.stack([self.word_char_starts, self.word_char_stops])
            digest = hashlib.md5(self.text.encode() + spans.tobytes()).hexdigest()
            self._content_uid = f"{self.text[:40]}_{digest[:16]}"
        return self._content_uid

    def onsets_uid(self) -> str:
        """Identifier of the word onsets relative to the first one (at the
        ``ONSET_TICK`` resolution), which set the windows of a duration."""
        if not self._onsets_uid:  # as content_uid
            self._onsets_uid = hashlib.md5(self.onset_ticks().tobytes()).hexdigest()[:16]
        return self._onsets_uid


class CategoricalEvent(Event):
    """Base class for categorical events.

    Categorical events represent discrete labels or categories (e.g., stimulus
    codes, sleep stages, artifact types) rather than pointing to data files.
    """


class Action(CategoricalEvent):
    """Event indicating the participant performed (or imagined) an action.

    This includes motor executions (e.g., finger tapping, arm movement) and imaginations. Unlike
    stimulus events which are presented to the participant, actions are performed by the
    participant.

    Parameters
    ----------
    code : int, optional
        Action code or trigger value. Default: -100 (ignored by CrossEntropyLoss)
    description : str, optional
        Human-readable description of the action. Default: ""
    """

    code: int = -100
    description: str = ""


class Stimulus(CategoricalEvent):
    """General stimulus presentation event identified by a code.

    Unlike specific stimulus events (:code:`Image`, :code:`Audio`) which point to actual
    stimulus files, this event only registers a code/trigger value mapped to an event.

    Parameters
    ----------
    code : int, optional
        Stimulus code or trigger value. Default: -100 (ignored by CrossEntropyLoss)
    description : str, optional
        Human-readable description of the stimulus. Default: ""

    See Also
    --------
    neuralset.events.testing.mne2013sample : Example usage

    Examples
    --------
    .. code-block:: python

        stim = Stimulus(start=1.0, timeline="exp", code=1,
                       description="Visual checkerboard")
    """

    code: int = -100
    modality: tp.Literal["audio", "visual", "tactile"] | None = None
    description: str = ""


class EyeState(CategoricalEvent):
    """Eye state event indicating whether eyes are open or closed.

    Parameters
    ----------
    state : {'closed', 'open'}
        Current eye state

    See Also
    --------
    Babayan2019 : Example usage
    """

    state: tp.Literal["closed", "open"]


class Artifact(CategoricalEvent):
    """Artifact or noise event in neural recordings.

    Parameters
    ----------
    state : {'eyem', 'musc', 'chew', 'shiv', 'elpp', 'artf'}
        Type of artifact:

        - 'eyem': Eye movement
        - 'musc': Muscle artifact
        - 'chew': Chewing
        - 'shiv': Shivering
        - 'elpp': Electrode artifact (pop, static, lead artifacts)
        - 'artf': Catch-all for other artifacts

    See Also
    --------
    Hamid2020Tuar : Example usage
    """

    state: tp.Literal["eyem", "musc", "chew", "shiv", "elpp", "artf"]


class ChannelAnnotation(CategoricalEvent):
    """Clinical annotations of one ``Ieeg`` channel, spanning its recording.

    Parameters
    ----------
    channel : str
        Name of the ``Ieeg`` channel.
    region : str or None
        The study's anatomical label of the channel, ``None`` where unlabelled.
    lobe : {'frontal', 'temporal', 'parietal', 'occipital', 'limbic'} or None
        Lobe of ``region``, ``None`` outside the five (white matter, ventricles,
        subcortical nuclei, ...).
    in_soz, in_resection : bool or None
        Whether the channel is in the seizure onset zone / the resected tissue,
        ``None`` where the study does not say.
    epileptogenic : bool or None
        Omni-iEEG's SOZ-identification label: ``False`` where the resection of
        a seizure-free (Engel I) patient spared the channel, else ``True`` in
        the seizure onset zone, else ``None``.
    """

    channel: str = ""
    region: str | None = None
    lobe: tp.Literal["frontal", "temporal", "parietal", "occipital", "limbic"] | None = (
        None
    )
    in_soz: bool | None = None
    in_resection: bool | None = None
    epileptogenic: bool | None = None


class Hfo(CategoricalEvent):
    """Algorithmically detected 80-500 Hz burst used as an epileptogenicity biomarker.

    Parameters
    ----------
    channel : str
        Name of the ``Ieeg`` channel the HFO was detected on (a contact, or a
        bipolar ``A-B`` pair in re-referenced recordings).
    detector : str
        ``"ste"`` (short-time energy), ``"mni"``, or ``"hil"`` (Hilbert).
    state : {'spkHFO', 'nonSpkHFO', 'artifact'} or None
        Expert label from four board-certified epileptologists (Fleiss' κ = 0.93),
        ``None`` when unreviewed.
    """

    channel: str = ""
    detector: str = ""
    state: tp.Literal["spkHFO", "nonSpkHFO", "artifact"] | None = None


class Seizure(CategoricalEvent):
    """Seizure event with specific seizure type classification.

    Parameters
    ----------
    state : str
        Seizure type:

        - 'bckg': Background (no seizure)
        - 'seiz': Seizure (type unspecified)
        - 'gnsz': Generalized non-specific seizure
        - 'fnsz': Focal non-specific seizure
        - 'spsz': Simple partial seizure
        - 'cpsz': Complex partial seizure
        - 'absz': Absence seizure
        - 'tnsz': Tonic seizure
        - 'cnsz': Clonic seizure
        - 'tcsz': Tonic-clonic seizure
        - 'atsz': Atonic seizure
        - 'mysz': Myoclonic seizure
        - 'nesz': Non-epileptic seizure

    See Also
    --------
    Harati2015Tuev : Example usage
    """

    state: tp.Literal[
        "bckg",
        "seiz",
        "gnsz",
        "fnsz",
        "spsz",
        "cpsz",
        "absz",
        "tnsz",
        "cnsz",
        "tcsz",
        "atsz",
        "mysz",
        "nesz",
    ]


class Background(CategoricalEvent):
    """Background activity: no epileptic or arousal event during this time."""


class SleepStage(CategoricalEvent):
    """Sleep stage event following AASM manual classification [sleep1]_.

    Parameters
    ----------
    stage : {'W', 'N1', 'N2', 'N3', 'R'}
        Sleep stage:

        - 'W': Waking state
        - 'N1': Stage 1 of Non-Rapid Eye Movement (N-REM)
        - 'N2': Stage 2 of Non-Rapid Eye Movement (N-REM)
        - 'N3': Stage 3/4 of Non-Rapid Eye Movement (N-REM)
        - 'R': Rapid Eye Movement (REM)

    References
    ----------
    .. [sleep1] Berry, R., Quan, S. and Abreu, A. (2020) The AASM Manual for the
                Scoring of Sleep and Associated Events: Rules, Terminology and
                Technical Specifications, Version 2.6. American Academy of Sleep
                Medicine, Darien.
    """

    stage: tp.Literal["W", "N1", "N2", "N3", "R"]


class MneRaw(BaseSplittableEvent):
    """Brain recording saved as MNE Raw object.

    Base class for neurophysiological recordings (MEG, EEG, etc.) that can be
    loaded using MNE-Python. Supports chunking via :meth:`_split` inherited
    from :class:`BaseSplittableEvent`.

    Parameters
    ----------
    subject : str
        Subject identifier (required, cannot be empty)

    Notes
    -----
    - Frequency and duration are read from the file metadata if not provided
    - If ``start`` is ``"auto"``, auto-resolves from ``raw.first_samp / sfreq``
      (use for FIF files with nonzero first_samp)
    - Guards against ``start=0`` when ``raw.first_samp > 0``
    - Subject ID is cast to string to handle numeric IDs from dataframes
    - Like Audio/Video, :meth:`read` crops the raw to ``[offset, offset+duration]``
      so that only the chunk's data is loaded into memory.

    Examples
    --------
    .. code-block:: python

        meg = Meg(start="auto", timeline="scan1",
                 filepath="data_raw.fif", subject="sub-01")
        raw = meg.read()  # Returns mne.io.Raw object
    """

    subject: StrCast = ""

    @pydantic.field_validator("start", mode="before")
    @classmethod
    def _auto_start(cls, v: tp.Any) -> float:
        # "auto" -> nan, resolved from first_samp in model_post_init
        return float("nan") if v == "auto" else v

    def model_post_init(self, log__: tp.Any) -> None:
        self.subject = self.subject
        if self._missing_duration_or_frequency() or pd.isna(self.start):
            raw = self.read()
            self.frequency = Frequency(raw.info["sfreq"])

            if hasattr(raw, "duration"):
                self.duration = raw.duration
            else:
                msg = "Raw has no duration, using raw.times to compute duration."
                logger.warning(msg)
                self.duration = raw.times[-1] - raw.times[0] + (1.0 / self.frequency)
            if pd.isna(self.start):
                self.start = raw.first_samp / raw.info["sfreq"]
            elif raw.first_samp > 0 and not self.start:
                raise ValueError(
                    f"start=0 but raw.first_samp={raw.first_samp} > 0 "
                    f"for timeline {self.timeline}. Use start='auto' to auto-resolve."
                )

        if not self.subject:
            raise ValueError("Missing 'subject' field")
        super().model_post_init(log__)

    def _read(self) -> tp.Any:
        import mne

        kwargs: dict[str, tp.Any] = {}
        suffixes = Path(self.filepath).suffixes
        if ".fif" in suffixes:
            # sets raw.info["maxshield"]; checked by extractors.MneRaw._preprocess_raw
            kwargs["allow_maxshield"] = True
        if ".ds" in suffixes:
            # strip CTF system-specific serial-number suffixes (e.g. MLT31-4408 → MLT31)
            kwargs["clean_names"] = True
        with utils.ignore_all():
            return mne.io.read_raw(self.filepath, **kwargs)

    def read(self) -> tp.Any:
        # Crop here, not in ``_read`` — ``_read`` is bypassed under ``_special_loader``.
        raw = super().read()
        if self.duration:
            sr = Frequency(raw.info["sfreq"])
            start_samp = sr.to_ind(self.offset)
            end_samp = min(start_samp + sr.to_ind(self.duration), raw.n_times)
            if start_samp > 0 or end_samp < raw.n_times:  # chunked
                # crop mutates; super().read() may return a shared Raw (_special_loader)
                raw = raw.copy()
                raw.crop(tmin=sr.to_sec(start_samp), tmax=sr.to_sec(end_samp - 1))
        return raw


class Meg(MneRaw):
    """Magnetoencephalography (MEG) recording event."""


class Eeg(MneRaw):
    """Electroencephalography (EEG) recording event."""


class Emg(MneRaw):
    """Electromyography (EMG) recording event."""


class Ecg(MneRaw):
    """Electrocardiography (ECG) recording event.

    For a dedicated cardiac recording. When the lead is an auxiliary channel of
    an EEG/PSG or iEEG recording, the study emits its usual event instead, and
    :class:`~neuralset.extractors.EcgExtractor` reads the lead out of that.
    """


class Ieeg(MneRaw):
    """Intracranial EEG (iEEG) event.

    Encompasses stereoelectroencephalography (sEEG) and electrocorticography (ECoG).
    """


class Spikes(BaseDataEvent):
    """Spikes recording event (NWB/HDF5 or pre-binned MNE data).

    By default, :meth:`read` opens an NWB-style HDF5 file (``h5py.File``).
    With a :class:`~neuralset.events.study.SpecialLoader`, it may return an
    ``mne.io.RawArray`` of pre-binned spike counts for use with
    :class:`~neuralset.extractors.SpikesExtractor`.

    Parameters
    ----------
    subject : str
        Subject identifier (required, cannot be empty)
    filepath : str
        Path to the HDF5 file, or a SpecialLoader JSON (required)

    Notes
    -----
    - Subject ID is cast to string to handle numeric IDs from dataframes

    Examples
    --------
    .. code-block:: python

        spikes = Spikes(start=0, timeline="scan1", filepath="data_raw.nwb",
                 subject="sub-01", frequency=1000.0, duration=10.0)
        h5py_file = spikes.read()  # NWB/HDF5: returns h5py.File
    """

    subject: StrCast = ""

    def model_post_init(self, log__: tp.Any) -> None:
        self.subject = self.subject
        if self._missing_duration_or_frequency():
            msg = "Spikes requires `frequency` and `duration` to be non-zero (Hz) "
            msg += f"to support time-to-sample cropping. Got {self.frequency} and {self.duration}."
            raise ValueError(msg)

        if not self.subject:
            raise ValueError("Missing 'subject' field")
        super().model_post_init(log__)

    def _read(self) -> tp.Any:
        import h5py  # type: ignore[import-untyped]

        with utils.ignore_all():
            return h5py.File(self.filepath, "r")


class Fnirs(MneRaw):
    """Functional Near-Infrared Spectroscopy (fNIRS) recording event.

    Supports multiple file formats through MNE-Python:

    - .snirf: Shared Near-Infrared Format
    - .hdr: NIRX format
    - .csv: Hitachi format
    - .txt: Boxy format

    """

    def _read(self) -> tp.Any:
        import mne

        ext = Path(self.filepath).suffix
        with utils.ignore_all():
            return {
                ".snirf": mne.io.read_raw_snirf,
                ".hdr": mne.io.read_raw_nirx,
                ".csv": mne.io.read_raw_hitachi,
                ".txt": mne.io.read_raw_boxy,
            }[ext](self.filepath)


class Fmri(BaseSplittableEvent):
    """Functional MRI (fMRI) recording event.

    Handles volumetric NIfTI files, CIFTI ``.dtseries.nii`` files and surface
    data (left + right hemisphere). For surface data, ``filepath`` must be
    the **left hemisphere** (containing ``hemi-L``); the right hemisphere
    is derived by replacing ``hemi-L`` with ``hemi-R``.

    Supports chunking via :meth:`_split` inherited from
    :class:`BaseSplittableEvent`; :meth:`read` crops to
    ``[offset, offset+duration]`` so chunks load only their own slice.

    Parameters
    ----------
    subject : str
        Subject identifier (required).
    space : str
        Coordinate space, e.g. ``"MNI152NLin2009cAsym"``, ``"T1w"``,
        ``"fsaverage"``, ``"custom"``.
    preproc : str
        Preprocessing pipeline: ``"fmriprep"``, ``"deepprep"``, ``"custom"``.
    mask_filepath : str or None
        Path to a brain mask NIfTI file (volumetric only).
    spec : dict[str, str] or None
        Variant parameters for DataFrame filtering (e.g.
        ``{"registration": "msmall", "resolution": "1.6mm"}``).
        Auto-encoded to sorted ``"key=value&..."`` strings.
    frequency : float
        Sampling frequency in Hz (required).
    """

    subject: StrCast
    space: str = "custom"
    preproc: str = "custom"
    mask_filepath: str | None = None
    spec: FmriSpec | None = None

    def model_post_init(self, log__: tp.Any) -> None:
        if not self.frequency or pd.isna(self.frequency):
            raise ValueError(
                "Frequency must be provided for Fmri event: "
                "Don't rely on get_zooms as the header is sometimes unreliable.\n"
                f"Got: {self}"
            )
        if not self.duration or pd.isna(self.duration):
            self.duration = self.read().shape[-1] / self.frequency
        super().model_post_init(log__)

    def read(self) -> tp.Any:
        # Crop here, not in ``_read`` — ``_read`` is bypassed under ``_special_loader``.
        img = super().read()
        if not self.duration:  # autofill
            return img
        sr = Frequency(self.frequency)
        start_vol = sr.to_ind(self.offset)
        end_vol = start_vol + sr.to_ind(self.duration)
        if start_vol == 0 and end_vol >= img.shape[-1]:
            return img
        return img.slicer[..., start_vol:end_vol]  # chunked

    def _read(self) -> tp.Any:
        import nibabel

        fp = str(self.filepath)
        if "hemi-L" in fp:
            right_fp = fp.replace("hemi-L", "hemi-R")
            if not Path(right_fp).exists():
                raise FileNotFoundError(
                    f"Right-hemisphere file derived from filepath not found: {right_fp}"
                )
            hemi_nps = []
            for p in (fp, right_fp):
                nii = nibabel.load(p, mmap=True)
                if hasattr(nii, "darrays"):
                    hemi_nps.append(np.stack([da.data for da in nii.darrays], axis=-1))
                else:
                    hemi_nps.append(nii.get_fdata().squeeze())  # type: ignore[attr-defined]
            return nibabel.Nifti2Image(np.concatenate(hemi_nps, axis=0), affine=np.eye(4))
        nii_img = nibabel.load(fp, mmap=True)
        if fp.endswith(".dtseries.nii"):
            # CIFTI: native shape is (time, nodes) -> transpose to (nodes, time)
            data = nii_img.get_fdata().transpose((1, 0))  # type: ignore[attr-defined]
            return nibabel.Nifti2Image(data, np.eye(4))
        if nii_img.ndim not in (4, 2):  # type: ignore
            raise ValueError(f"{fp} should be 2D or 4D with time the last dim.")
        return nii_img

    def read_mask(self) -> tp.Any:
        """Read brain mask. Returns None if no mask is available."""
        import nibabel

        if self.mask_filepath is None:
            return None
        return nibabel.load(self.mask_filepath, mmap=True)
