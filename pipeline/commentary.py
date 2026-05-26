from typing import List
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential
import json
from .transcriber import TranscriptSegment

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def generate_commentary(transcript_text: str, model: str = "gpt-3.5-turbo", max_chars: int = 500) -> str:
    """
    Generates commentary from a transcript using an OpenAI model.
    """
    client = OpenAI()

    system_prompt = f"""
    You are a scriptwriter for short, viral videos. Your task is to take a transcript of a video and write a new, engaging commentary.
    The commentary should be crisp, interesting, and tell a story. It should have a hook, a main body, and a conclusion.
    The tone should be exciting and fast-paced.
    IMPORTANT: The total length of the commentary must not exceed {max_chars} characters.
    The output should be only the commentary text, without any extra formatting or labels.
    """

    # Estimate max_tokens from max_chars. Average token length is ~4 chars.
    max_tokens = int(max_chars / 3.5)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": transcript_text},
        ],
        temperature=0.7,
        max_tokens=max_tokens,
    )

    commentary = response.choices[0].message.content.strip()
    return commentary[:max_chars]

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def identify_hook(segments: List[TranscriptSegment], model: str = "gpt-3.5-turbo") -> dict:
    """
    Identifies the most hook-worthy part of a transcript and returns its start and end times.
    """
    client = OpenAI()
    
    system_prompt = """
    You are a video editor trying to find the most engaging "hook" in a video transcript.
    The hook should be a short, attention-grabbing moment.
    Analyze the provided transcript segments and identify the start and end time of the best hook.
    The output should be a JSON object with "start" and "end" keys, representing the timestamps in seconds.
    Example: {"start": 15.3, "end": 20.1}
    """
    
    transcript_text = "\n".join([f"[{s.start:.2f}-{s.end:.2f}] {s.text}" for s in segments])
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": transcript_text},
        ],
        temperature=0.5,
        max_tokens=50,
        response_format={"type": "json_object"},
    )
    
    try:
        hook = json.loads(response.choices[0].message.content)
        return {"start": float(hook["start"]), "end": float(hook["end"])}
    except (json.JSONDecodeError, KeyError, TypeError):
        # Fallback to the first segment if the LLM fails
        return {"start": segments[0].start, "end": segments[0].end}
