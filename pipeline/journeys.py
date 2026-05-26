from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from .moments import MicroMoment
from .highlights import _heuristic_score, _calculate_audio_energy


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
    video_path: Optional[str] = None,
) -> List[JourneyShort]:
    """
    Assemble moments into journeys using a narrative-centric approach (hook-context-payoff).
    """
    if not moments:
        return []

    scores = _score_moments(moments, video_path)
    
    # Identify potential "payoff" moments (top 40% highest scores)
    ranked_moments = sorted(moments, key=lambda m: scores.get(m.id, 0.0), reverse=True)
    num_payoffs = min(len(ranked_moments), max(5, int(len(ranked_moments) * 0.4)))
    potential_payoffs = ranked_moments[:num_payoffs]

    journeys: List[JourneyShort] = []
    moment_indices = {m.id: i for i, m in enumerate(moments)}

    for payoff in potential_payoffs:
        payoff_idx = moment_indices.get(payoff.id)
        if payoff_idx is None:
            continue

        # --- Build Context (optional) ---
        context_moments: List[MicroMoment] = []
        current_duration = payoff.duration
        
        # Look backwards from the payoff moment to find context
        for i in range(payoff_idx - 1, -1, -1):
            context_moment = moments[i]
            
            if (payoff.start - context_moment.end) > 15.0:
                break
            
            if (current_duration + context_moment.duration) > max_total_s:
                break

            context_moments.insert(0, context_moment)
            current_duration += context_moment.duration

        # --- Create a simple Hook ---
        hook_duration = min(payoff.duration, 3.0)
        hook_moment = MicroMoment(
            id=f"{payoff.id}_hook",
            start=payoff.start,
            end=payoff.start + hook_duration,
            text=payoff.text,
        )

        # --- Create the rest of the payoff moment ---
        rest_of_payoff_start = payoff.start + hook_duration
        if rest_of_payoff_start < payoff.end:
            rest_of_payoff = MicroMoment(
                id=f"{payoff.id}_rest",
                start=rest_of_payoff_start,
                end=payoff.end,
                text=payoff.text,
            )
            final_moments = [hook_moment] + context_moments + [rest_of_payoff]
        else:
            final_moments = [hook_moment] + context_moments

        total_duration = sum(m.duration for m in final_moments)

        if min_total_s <= total_duration <= max_total_s:
            title = payoff.text[:80].strip()
            description = " ".join(m.text for m in context_moments) + " " + payoff.text
            
            journeys.append(JourneyShort(
                moments=tuple(final_moments),
                title=title,
                score=scores.get(payoff.id, 0.0),
                description=description,
                hashtags=["#shorts", "#highlight", "#story"]
            ))

    # Fallback: if not enough journeys, create simple ones from high-scoring moments
    if len(journeys) < k:
        for m in potential_payoffs:
            if min_total_s <= m.duration <= max_total_s:
                journeys.append(JourneyShort(
                    moments=(m,),
                    title=m.text[:80].strip(),
                    score=scores.get(m.id, 0.0),
                    description=m.text,
                    hashtags=["#shorts", "#highlight"]
                ))

    # Remove duplicate journeys
    unique_journeys = []
    seen_titles = set()
    for j in sorted(journeys, key=lambda x: x.score, reverse=True):
        if j.title not in seen_titles:
            unique_journeys.append(j)
            seen_titles.add(j.title)

    return unique_journeys[:k]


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

