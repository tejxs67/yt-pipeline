# This file will contain functions for interacting with the Eleven Labs API.
import os
from elevenlabs import Voice, VoiceSettings
from elevenlabs.client import ElevenLabs
from dotenv import load_dotenv

load_dotenv()

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

def get_elevenlabs_client():
    return ElevenLabs(api_key=ELEVENLABS_API_KEY)

def generate_and_save_audio(client: ElevenLabs, text: str, voice: str, output_path: str):
    """
    Generates audio from text using a specified voice and saves it to a file.
    """
    audio = client.generate(
        text=text,
        voice=Voice(
            voice_id=voice,
            settings=VoiceSettings(stability=0.71, similarity_boost=0.5, style=0.0, use_speaker_boost=True)
        )
    )
    with open(output_path, "wb") as f:
        f.write(audio)
