from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, List, Sequence

from .transcriber import TranscriptSegment


@dataclass(frozen=True)
class MicroMoment:
    id: str
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


_FILLER_RE = re.compile(
    r"\b(um+|uh+|er+|ah+|like|you know|i mean|sort of|kind of|basically|literally)\b",
    re.IGNORECASE,
)


def _normalize_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _is_filler_heavy(text: str) -> bool:
    if not text:
        return True
    words = re.findall(r"[A-Za-z0-9']+", text)
    if len(words) < 5:
        return True
    filler = _FILLER_RE.findall(text)
    return (len(filler) / max(1, len(words))) > 0.25


def build_micro_moments(
    transcript: Sequence[TranscriptSegment],
    min_s: float = 6.0,
    max_s: float = 18.0,
) -> List[MicroMoment]:
    """
    Convert whisper segments into short "micro-moments" that can later be assembled
    into a 30–60s short. This reduces filler because we can skip gaps between moments.
    """
    if not transcript:
        return []

    moments: List[MicroMoment] = []
    moment_i = 1

    cur_start = transcript[0].start
    cur_end = transcript[0].end
    cur_texts: List[str] = [transcript[0].text]

    def flush(start: float, end: float, texts: List[str]) -> None:
        nonlocal moment_i
        PADDING = 0.6  # smooth cut buffer
        text = _normalize_text(" ".join(texts))
        if text and not _is_filler_heavy(text) and (end - start) >= min_s:
            s = max(0.0, start - PADDING)
            e = end + PADDING
            moments.append(MicroMoment(id=f"m{moment_i:04d}", start=s, end=e, text=text))
            moment_i += 1

    for i in range(1, len(transcript)):
        seg = transcript[i]
        gap = max(0.0, seg.start - cur_end)

        # Flush if there's a significant gap or the moment is getting too long.
        if gap >= 2.5 or (seg.end - cur_start) > max_s:
            flush(cur_start, cur_end, cur_texts)
            cur_start = seg.start
            cur_end = seg.end
            cur_texts = [seg.text]
        else:
            cur_end = seg.end
            cur_texts.append(seg.text)

    # Final flush
    flush(cur_start, cur_end, cur_texts)
    return moments

def merge_adjacent_moments(
    moments: List[MicroMoment],
    max_gap: float = 1.0,   # merge if gap ≤ 1s
    max_duration: float = 25.0,
) -> List[MicroMoment]:
    if not moments:
        return []

    moments = sorted(moments, key=lambda m: m.start)
    merged = []
    cur = moments[0]

    for nxt in moments[1:]:
        gap = nxt.start - cur.end

        # merge if close OR overlapping
        if gap <= max_gap and (nxt.end - cur.start) <= max_duration:
            cur = MicroMoment(
                id=cur.id,
                start=cur.start,
                end=max(cur.end, nxt.end),
                text=cur.text + " " + nxt.text,
            )
        else:
            merged.append(cur)
            cur = nxt

    merged.append(cur)
    return merged