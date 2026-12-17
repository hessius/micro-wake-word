# coding=utf-8
# Copyright 2024 Kevin Ahrendt.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import random
import wave

import numpy as np
import soundfile as sf
from pathlib import Path
from scipy.signal import resample_poly

from microwakeword.audio.audio_utils import remove_silence_webrtc


def _load_audio_16k_mono(file_path: str) -> np.ndarray:
    """Load an audio file as a 16 kHz mono float32 numpy array via soundfile."""
    data, sr = sf.read(file_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1, dtype=np.float32)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


class Clips:
    """Class for loading audio clips from the specified directory. The clips can first be filtered by their duration using the `min_clip_duration_s` and `max_clip_duration_s` parameters. Clips are retrieved as numpy float arrays via the `get_random_clip` method or via the `audio_generator` or `random_audio_generator` generators. Before retrieval, the audio clip can trim non-voice activiity. Before retrieval, the audio clip can be repeated until it is longer than a specified minimum duration.

    Args:
        input_directory (str): Path to audio clip files.
        file_pattern (str): File glob pattern for selecting audio clip files.
        min_clip_duration_s (float | None, optional): The minimum clip duration (in seconds). Set to None to disable filtering by minimum clip duration. Defaults to None.
        max_clip_duration_s (float | None, optional): The maximum clip duration (in seconds). Set to None to disable filtering by maximum clip duration. Defaults to None.
        repeat_clip_min_duration_s (float | None, optional): If a clip is shorter than this duration, then it is repeated until it is longer than this duration. Set to None to disable repeating the clip. Defaults to None.
        remove_silence (bool, optional): Use webrtcvad to trim non-voice activity in the clip. Defaults to False.
        random_split_seed (int | None, optional): The random seed used to split the clips into different sets. Set to None to disable splitting the clips. Defaults to None.
        split_count (int | float, optional): The percentage/count of clips to be included in the testing and validation sets. Defaults to 0.1.
        trimmed_clip_duration_s: (float | None, optional): The duration of the clips to trim the end of long clips. Set to None to disable trimming. Defaults to None.
        trim_zeros: (bool, optional): If true, any leading and trailing zeros are removed. Defaults to False.
    """

    def __init__(
        self,
        input_directory: str,
        file_pattern: str,
        min_clip_duration_s: float | None = None,
        max_clip_duration_s: float | None = None,
        repeat_clip_min_duration_s: float | None = None,
        remove_silence: bool = False,
        random_split_seed: int | None = None,
        split_count: int | float = 0.1,
        trimmed_clip_duration_s: float | None = None,
        trim_zeros: bool = False,
    ):
        self.trim_zeros = trim_zeros
        self.trimmed_clip_duration_s = trimmed_clip_duration_s

        if min_clip_duration_s is not None:
            self.min_clip_duration_s = min_clip_duration_s
        else:
            self.min_clip_duration_s = 0.0

        if max_clip_duration_s is not None:
            self.max_clip_duration_s = max_clip_duration_s
        else:
            self.max_clip_duration_s = math.inf

        if repeat_clip_min_duration_s is not None:
            self.repeat_clip_min_duration_s = repeat_clip_min_duration_s
        else:
            self.repeat_clip_min_duration_s = 0.0

        self.remove_silence = remove_silence
        self.remove_silence_function = remove_silence_webrtc

        paths_to_clips = sorted(
            str(i) for i in Path(input_directory).glob(file_pattern)
        )

        if (self.min_clip_duration_s == 0) and (math.isinf(self.max_clip_duration_s)):
            filtered_paths = paths_to_clips
        else:
            if file_pattern.endswith("wav") and paths_to_clips:
                with wave.open(paths_to_clips[0], "rb") as input_wav:
                    channels = input_wav.getnchannels()
                    sample_width = input_wav.getsampwidth()
                    sample_rate = input_wav.getframerate()
                    frames = input_wav.getnframes()

                sizes = [os.path.getsize(i) for i in paths_to_clips]
                header_correction = (
                    os.path.getsize(paths_to_clips[0])
                    - frames * sample_width * channels
                )
                durations = [
                    (size - header_correction) / (sample_rate * sample_width * channels)
                    for size in sizes
                ]
                filtered_paths = [
                    path_to_clip
                    for path_to_clip, duration in zip(paths_to_clips, durations)
                    if (self.min_clip_duration_s < duration)
                    and (duration < self.max_clip_duration_s)
                ]
            else:
                filtered_paths = []
                for audio_file in paths_to_clips:
                    try:
                        info = sf.info(audio_file)
                        duration = info.frames / float(info.samplerate)
                    except Exception:
                        continue
                    if (self.min_clip_duration_s < duration) and (
                        duration < self.max_clip_duration_s
                    ):
                        filtered_paths.append(audio_file)

        self.clips = list(filtered_paths)

        if random_split_seed is not None:
            shuffled = list(filtered_paths)
            rng = random.Random(random_split_seed)
            rng.shuffle(shuffled)
            n_total = len(shuffled)
            if isinstance(split_count, float):
                n_holdout = int(round(n_total * 2 * split_count))
            else:
                n_holdout = min(n_total, int(2 * split_count))
            n_val = n_holdout // 2
            n_test = n_holdout - n_val
            self.split_clips = {
                "train": shuffled[n_holdout:],
                "validation": shuffled[:n_val],
                "test": shuffled[n_val : n_val + n_test],
            }

    def _process_clip(self, file_path: str) -> np.ndarray:
        clip_audio = _load_audio_16k_mono(file_path)

        if self.remove_silence:
            clip_audio = self.remove_silence_function(clip_audio)

        if self.trim_zeros:
            clip_audio = np.trim_zeros(clip_audio)

        if self.trimmed_clip_duration_s:
            total_samples = int(self.trimmed_clip_duration_s * 16000)
            clip_audio = clip_audio[:total_samples]

        clip_audio = self.repeat_clip(clip_audio)
        return np.asarray(clip_audio, dtype=np.float32)

    def audio_generator(self, split: str | None = None, repeat: int = 1):
        """A Python generator that retrieves all loaded audio clips.

        Args:
            split (str | None, optional): Specifies which set the clips are retrieved from. If None, all clips are retrieved. Otherwise, it can be set to `train`, `test`, or `validation`. Defaults to None.
            repeat (int, optional): The number of times each audio clip will be yielded. Defaults to 1.

        Yields:
            numpy.ndarray: Array with the audio clip's samples.
        """
        if split is None:
            clip_list = self.clips
        else:
            clip_list = self.split_clips[split]
        for _ in range(repeat):
            for file_path in clip_list:
                yield self._process_clip(file_path)

    def get_random_clip(self):
        """Retrieves a random audio clip.

        Returns:
            numpy.ndarray: Array with the audio clip's samples.
        """
        return self._process_clip(random.choice(self.clips))

    def random_audio_generator(self, max_clips: int = math.inf):
        """A Python generator that retrieves random audio clips.

        Args:
            max_clips (int, optional): The total number of clips the generator will yield before the StopIteration. Defaults to math.inf.

        Yields:
            numpy.ndarray: Array with the random audio clip's samples.
        """
        while max_clips > 0:
            max_clips -= 1
            yield self.get_random_clip()

    def repeat_clip(self, audio_samples: np.ndarray):
        """Repeats the audio clip until its duration exceeds the minimum specified in the class.

        Args:
            audio_samples (numpy.ndarray): Original audio clip's samples.

        Returns:
            numpy.ndarray: Array with duration exceeding self.repeat_clip_min_duration_s.
        """
        original_clip = audio_samples
        desired_samples = int(self.repeat_clip_min_duration_s * 16000)
        while audio_samples.shape[0] < desired_samples:
            audio_samples = np.append(audio_samples, original_clip)
        return audio_samples
