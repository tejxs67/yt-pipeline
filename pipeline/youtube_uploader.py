from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import google.auth.exceptions
import os
import pickle

from .video import ExportedClip


SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
TOKEN_PATH = "token.pickle"
CLIENT_SECRETS_FILE = "client_secret.json"


def _get_youtube_client():
    creds = None
    if os.path.exists(TOKEN_PATH):
        with open(TOKEN_PATH, "rb") as token:
            creds = pickle.load(token)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except google.auth.exceptions.RefreshError:
                creds = None
        if not creds:
            if not os.path.exists(CLIENT_SECRETS_FILE):
                raise FileNotFoundError(
                    f"Missing {CLIENT_SECRETS_FILE}. Download OAuth client secrets from Google Cloud Console "
                    f"and place the JSON file next to this script."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRETS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_PATH, "wb") as token:
            pickle.dump(creds, token)

    return build("youtube", "v3", credentials=creds)


def upload_clips_to_youtube(
    clips: Iterable[ExportedClip],
    title_prefix: str = "",
    privacy_status: str = "unlisted",
    tags: Optional[List[str]] = None,
) -> None:
    """
    Upload each clip as a separate YouTube video.
    """
    youtube = _get_youtube_client()
    tags = tags or ["shorts", "clip", "highlights"]

    for idx, clip in enumerate(clips, start=1):
        title = f"{title_prefix}{clip.title}".strip() if clip.title else f"{title_prefix}Clip #{idx}".strip()
        description = clip.description or clip.text[:4000]
        tags = clip.hashtags or tags

        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": tags,
                "categoryId": "22",  # People & Blogs by default
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

        media = MediaFileUpload(str(clip.path), chunksize=-1, resumable=True)
        request = youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )

        response = None
        while response is None:
            status, response = request.next_chunk()
            if status and status.progress():
                print(f"Uploading {clip.path.name}: {int(status.progress() * 100)}%")

        print(f"Uploaded {clip.path.name} as video ID: {response.get('id')}")

