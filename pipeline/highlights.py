import os
import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Optional, Dict

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .transcriber import TranscriptSegment
from .constants import _KEYWORDS


_cached_energy: Dict[str, np.ndarray] = {}

def _get_audio_energy_sequence(audio_path: str) -> np.ndarray:
    """Load and pre-calculate RMS energy for the whole file."""
    if audio_path in _cached_energy:
        return _cached_energy[audio_path]
    
    try:
        # Load audio at a lower sample rate for faster processing
        y, sr = librosa.load(audio_path, sr=16000)
        # Calculate RMS with a large hop_length for efficiency
        # hop_length=512 at 16k is approx 32ms per point
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        # Store (energy_array, sample_rate, hop_length)
        _cached_energy[audio_path] = (rms, sr, 512)
        return _cached_energy[audio_path]
    except Exception:
        return None

def _calculate_audio_energy(audio_path: str, start: float, end: float) -> float:
    """Calculate the average RMS energy for a specific segment using cached sequence."""
    cache = _get_audio_energy_sequence(audio_path)
    if cache is None:
        return 0.0
    
    rms, sr, hop = cache
    # Convert time to frame indices
    # index = time * sr / hop
    start_idx = int(start * sr / hop)
    end_idx = int(end * sr / hop)
    
    segment = rms[max(0, start_idx):min(len(rms), end_idx)]
    if len(segment) == 0:
        return 0.0
    return float(np.mean(segment))


def _is_hook(text: str) -> bool:
    """Check if the text starts with a hook (question or strong statement)."""
    text = text.lower().strip()
    question_words = ["who", "what", "where", "when", "why", "how", "do", "is", "are", "can"]
    
    words = text.split()
    if not words:
        return False

    # Check for questions
    if words[0] in question_words and text.endswith("?"):
        return True
    
    # Check for "this is why" or "here's how" patterns
    if text.startswith("this is why") or text.startswith("here's how") or text.startswith("this is what"):
        return True

    return False


def _heuristic_score(text: str, analyzer: SentimentIntensityAnalyzer, energy: float = 0.0) -> float:
    vs = analyzer.polarity_scores(text)
    sentiment = abs(vs["compound"])  # strong positive or negative is interesting

    text_lower = text.lower()
    keyword_hits = sum(1 for k in _KEYWORDS if f" {k} " in f" {text_lower} ")

    length_bonus = min(len(text) / 200.0, 1.0)
    
    # Energy normalized roughly (heuristic)
    energy_bonus = min(energy * 10.0, 1.0)
    
    # Hook bonus - check the first sentence for a hook
    first_sentence = text.split(".")[0]
    hook_bonus = 1.5 if _is_hook(first_sentence) else 0

    # Blend: Keywords, hook and energy are strong indicators for Shorts
    # Increased weight for keywords and energy, and added hook bonus
    score = (sentiment * 0.2) + (keyword_hits * 0.4) + (energy_bonus * 0.3) + (length_bonus * 0.1) + hook_bonus
    return score


def _llm_score(text: str, model: str) -> Optional[float]:
    """
    Optional: use an LLM to score virality. Requires OPENAI_API_KEY.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        prompt = (
            "You are ranking short-form video moments for viral potential. Pick a topic Having a hook, related action and related payoff\n"
            "Criteria: humor, emotional spike, strong statement, surprise, or clear takeaway/explanation.\n"
            "Return ONLY a JSON object with fields 'score' (1-10 float) and 'reason' (short string). Also identify if the spikes is coming from previous couple seconds if yes then add that too. And choose a smooth ending\n\n"
            f"Segment:\n{text}\n"
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"} if "gpt-4" in model or "gpt-3.5-turbo-0125" in model else None
        )
        content = resp.choices[0].message.content
        import json
        data = json.loads(content)
        return float(data.get("score", 0.0))
    except Exception:
        return None



@dataclass
class HighlightSegment:
    start: float
    end: float
    text: str
    score: float


def select_highlights(
    transcript: List[TranscriptSegment],
    top_k: int,
    min_duration: float,
    max_duration: float,
    video_path: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> List[HighlightSegment]:
    """
    Merge transcript into windowed segments and score them, returning top-k highlights.
    """
    if not transcript:
        return []

    analyzer = SentimentIntensityAnalyzer()

    # Pre-extract audio if we want to use energy (optional but recommended)
    # For now, we'll calculate it per segment if video_path is provided.

    windows: List[HighlightSegment] = []
    n = len(transcript)
    i = 0
    while i < n:
        start_time = transcript[i].start
        end_time = transcript[i].end
        texts = [transcript[i].text]
        j = i + 1
        while j < n and end_time - start_time < max_duration:
            end_time = transcript[j].end
            texts.append(transcript[j].text)
            if end_time - start_time >= min_duration:
                break
            j += 1

        if end_time - start_time >= min_duration:
            text = " ".join(texts)
            
            energy = 0.0
            if video_path:
                energy = _calculate_audio_energy(video_path, start_time, end_time)
            
            score = _heuristic_score(text, analyzer, energy)
            
            if llm_model:
                llm_s = _llm_score(text, llm_model)
                if llm_s is not None:
                    score = 0.7 * llm_s / 10.0 + 0.3 * score

            windows.append(
                HighlightSegment(
                    start=start_time,
                    end=min(end_time, start_time + max_duration),
                    text=text,
                    score=score,
                )
            )

        i = max(i + 1, j)

    windows.sort(key=lambda w: w.score, reverse=True)
    return windows[:top_k]

