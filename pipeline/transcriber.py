from dataclasses import dataclass
from pathlib import Path
from typing import List

from faster_whisper import WhisperModel


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


def transcribe_video(video_path: Path, model_size: str = "base") -> List[TranscriptSegment]:
    """
    Transcribe video audio into timestamped text segments using faster-whisper.
    """
    model = WhisperModel(model_size)
    segments, _info = model.transcribe(str(video_path))

    results: List[TranscriptSegment] = []
    for seg in segments:
        results.append(TranscriptSegment(start=seg.start, end=seg.end, text=seg.text.strip()))
    return results

