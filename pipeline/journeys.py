from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .moments import MicroMoment
from .highlights import _heuristic_score, _calculate_audio_energy  # reuse text heuristic


@dataclass(frozen=True)
class JourneyShort:
    moments: Tuple[MicroMoment, ...]
    title: str
    score: float
    description: Optional[str] = None
    hashtags: Optional[List[str]] = None

    @property
    def duration(self) -> float:
        return sum(m.duration for m in self.moments)


class _LLMJourney(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    description: Optional[str] = Field(None, max_length=4000)
    hashtags: Optional[List[str]] = Field(None, max_length=20)
    payoff_moment_id: str
    hook_duration: float = Field(description="Duration of the hook in seconds from the start of the payoff moment")
    context_moment_ids: List[str] = Field(description="IDs of moments providing context, chronologically before the payoff")

class _LLMResponse(BaseModel):
    shorts: List[_LLMJourney] = Field(min_length=1)


def _score_moments(moments: Sequence[MicroMoment], video_path: Optional[str] = None) -> Dict[str, float]:
    analyzer = SentimentIntensityAnalyzer()
    scores = {}
    for m in moments:
        energy = 0.0
        if video_path:
            energy = _calculate_audio_energy(video_path, m.start, m.end)
        scores[m.id] = _heuristic_score(m.text, analyzer, energy)
    return scores


def _assemble_heuristic(
    moments: Sequence[MicroMoment],
    k: int,
    min_total_s: float,
    max_total_s: float,
    video_path: Optional[Path] = None,
) -> List[JourneyShort]:
    """
    Assemble moments into journeys by grouping adjacent moments.
    """
    if not moments:
        return []

    scores = _score_moments(moments, str(video_path) if video_path else None)
    
    groups: List[List[MicroMoment]] = []
    if not moments:
        return []

    current_group = [moments[0]]
    for i in range(1, len(moments)):
        prev_moment = moments[i-1]
        current_moment = moments[i]
        
        gap = current_moment.start - prev_moment.end
        
        # If the gap is small, add to the current group
        if gap < 2.5: # seconds
            current_group.append(current_moment)
        else:
            # Otherwise, start a new group
            groups.append(current_group)
            current_group = [current_moment]
    
    groups.append(current_group)

    journeys: List[JourneyShort] = []
    for group in groups:
        duration = sum(m.duration for m in group)
        if min_total_s <= duration <= max_total_s:
            
            # Score is the average of the moments' scores
            score = sum(scores.get(m.id, 0.0) for m in group) / len(group)
            
            # Title from the first moment
            title = group[0].text[:80].strip()
            description = " ".join(m.text for m in group)

            journeys.append(JourneyShort(
                moments=tuple(group),
                title=title,
                score=score,
                description=description,
                hashtags=["#shorts", "#highlight"]
            ))

    journeys.sort(key=lambda j: j.score, reverse=True)
    return journeys[:k]


@retry(wait=wait_exponential_jitter(initial=1, max=8), stop=stop_after_attempt(2))
def _call_openai_json(prompt: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"} if "gpt-4o" in model or "gpt-3.5-turbo-0125" in model else None
    )
    return resp.choices[0].message.content


def _assemble_with_llm(
    moments: Sequence[MicroMoment],
    k: int,
    min_total_s: float,
    max_total_s: float,
    model: str,
) -> List[JourneyShort]:
    """
    Paid/optional: ask an LLM to assemble shorts with a hook-context-payoff structure.
    """
    if not moments:
        return []

    scores = _score_moments(moments)
    ranked = sorted(moments, key=lambda m: scores.get(m.id, 0.0), reverse=True)[:80]
    payload = [
        {"id": m.id, "start": round(m.start, 2), "end": round(m.end, 2), "dur": round(m.duration, 2), "text": m.text}
        for m in ranked
    ]

    prompt = (
        "You are an expert YouTube Shorts producer. Your task is to create compelling, viral shorts from a series of transcribed video moments.\n"
        f"You need to create {k} shorts. Each short must follow a specific narrative structure: Hook -> Context -> Payoff.\n\n"
        "Here's the structure explained:\n"
        "1. **Payoff Moment**: First, identify a moment that has a strong climax, a surprising reveal, or a satisfying conclusion. This is the 'payoff'.\n"
        "2. **Hook**: The short video MUST start with a 'hook'. The hook is a short (2-4 second) glimpse from the BEGINNING of the payoff moment. It should cut at a critical point to make the viewer curious.\n"
        "3. **Context**: After the hook, you must provide context. The context should be the 10-20 seconds of dialogue that happened *right before* the payoff moment. Select one or more preceding moments that build up the story.\n"
        "4. **Full Payoff**: After the context, show the *entire* payoff moment, including the part used for the hook.\n\n"
        f"Your task is to select the `moment_ids` to construct this narrative for {k} shorts.\n"
        f"The total duration of each short (hook + context + payoff) should be between {min_total_s:.0f} and {max_total_s:.0f} seconds.\n\n"
        "For each short, you must provide a 'title', 'description', and 'hashtags'.\n"
        "Output ONLY a valid JSON object with the following schema:\n"
        '''
        {
          "shorts": [
            {
              "title": "A compelling, short, viral title for the short.",
              "description": "A slightly longer description for YouTube.",
              "hashtags": ["#shorts", "#viral", "#funny"],
              "payoff_moment_id": "mXXXX",
              "hook_duration": 3.5,
              "context_moment_ids": ["mYYYY", "mZZZZ"]
            }
          ]
        }
        '''
        "\n\nCandidates moments (choose from these):\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )

    raw = _call_openai_json(prompt=prompt, model=model)
    data = json.loads(raw)
    parsed = _LLMResponse.model_validate(data)

    id_to_moment = {m.id: m for m in moments}
    journeys: List[JourneyShort] = []

    for s in parsed.shorts[:k]:
        payoff_moment = id_to_moment.get(s.payoff_moment_id)
        if not payoff_moment:
            continue

        hook_moment = MicroMoment(
            id=f"{payoff_moment.id}_hook",
            start=payoff_moment.start,
            end=payoff_moment.start + s.hook_duration,
            text=payoff_moment.text, # Text will be sliced by captioning
        )
        
        context_moments = sorted(
            [id_to_moment[mid] for mid in s.context_moment_ids if mid in id_to_moment],
            key=lambda m: m.start
        )

        final_moments = [hook_moment] + context_moments + [payoff_moment]
        
        total_duration = sum(m.duration for m in final_moments)
        if not (min_total_s <= total_duration <= max_total_s):
            continue

        journey_score = scores.get(payoff_moment.id, 0.0)
        journeys.append(JourneyShort(
            moments=tuple(final_moments), 
            title=s.title, 
            score=journey_score,
            description=s.description,
            hashtags=s.hashtags
        ))

    return journeys


def assemble_journeys(
    moments: Sequence[MicroMoment],
    k: int,
    min_total_s: float = 30.0,
    max_total_s: float = 60.0,
    video_path: Optional[Path] = None,
    llm_model: Optional[str] = None,
    allow_paid_llm: bool = False,
) -> List[JourneyShort]:
    """
    Return up to k JourneyShorts assembled from micro-moments.

    Safety: allow_paid_llm is required to be True before any OpenAI API calls are made.
    """
    if allow_paid_llm and llm_model and os.getenv("OPENAI_API_KEY"):
        try:
            return _assemble_with_llm(
                moments=moments, k=k, min_total_s=min_total_s, max_total_s=max_total_s, model=llm_model
            )
        except (ValidationError, json.JSONDecodeError, Exception):
            # Fall back to free heuristic assembly.
            pass

    return _assemble_heuristic(
        moments=moments, 
        k=k, 
        min_total_s=min_total_s, 
        max_total_s=max_total_s, 
        video_path=str(video_path) if video_path else None
    )

