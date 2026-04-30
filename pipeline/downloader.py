from pathlib import Path

import yt_dlp


def download_video(url: str, output_dir: Path) -> Path:
    """
    Download high-quality video+audio from YouTube using yt-dlp.
    Returns the path to the downloaded file.
    """
    output_template = str(output_dir / "%(id)s.%(ext)s")

    ydl_opts = {
        # Prefer high quality but cap at 1080p to keep downloads reasonable.
        "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "continuedl": True,
        "overwrites": False,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)

    return Path(filename)

