import argparse
import cv2
import sys
import os
from pathlib import Path
import json
from typing import List, Optional

# Suppress duplicate class warnings on macOS
os.environ["PYTHON_AV_NO_LIBAVDEVICE"] = "1"

from dotenv import load_dotenv

from pipeline.downloader import download_video
from pipeline.journeys import assemble_journeys
from pipeline.moments import build_micro_moments
from pipeline.moments import merge_adjacent_moments
from pipeline.transcriber import transcribe_video
from pipeline.video import export_journey_shorts, ExportedClip, export_commentary_clips
from pipeline.youtube_uploader import upload_clips_to_youtube
from pipeline.commentary import generate_commentary
from pipeline.eleven_labs import get_elevenlabs_client, generate_and_save_audio






def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto-generate YouTube Shorts-style clips from a long-form YouTube video."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to store intermediate and final outputs.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of best highlight clips to produce.",
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=30.0,
        help="Minimum clip duration in seconds.",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=60.0,
        help="Maximum clip duration in seconds.",
    )
    parser.add_argument(
        "--micro-min",
        type=float,
        default=6.0,
        help="Minimum micro-moment duration in seconds (used for journey assembly).",
    )
    parser.add_argument(
        "--micro-max",
        type=float,
        default=18.0,
        help="Maximum micro-moment duration in seconds (used for journey assembly).",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=None,
        help="Optional LLM model name for journey assembly (requires OPENAI_API_KEY + --allow-paid-llm).",
    )
    parser.add_argument(
        "--allow-paid-llm",
        action="store_true",
        help="Explicitly allow paid LLM API calls for assembly. OFF by default to avoid accidental billing.",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="If set, upload generated clips to YouTube (requires OAuth credentials).",
    )
    parser.add_argument(
        "--title-prefix",
        type=str,
        default="",
        help="Optional prefix for generated clip titles when uploading.",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="If set, keep the downloaded source video after clips are generated.",
    )
    parser.add_argument(
        "--keep-transcript",
        action="store_true",
        help="If set, keep the transcript JSON file after clips are generated.",
    )
    # Face tracking and captioning arguments
    parser.add_argument("--kalman-process-variance", type=float, default=1e-4, help="Kalman filter process variance.")
    parser.add_argument("--kalman-measurement-variance", type=float, default=0.1, help="Kalman filter measurement variance.")
    parser.add_argument("--caption-position", type=int, default=150, help="Vertical position of captions from the bottom.")
    parser.add_argument("--face-detection-scale-factor", type=float, default=2.0, help="Face detection scale factor.")
    parser.add_argument("--face-detection-min-neighbors", type=int, default=5, help="Face detection min neighbors.")
    parser.add_argument("--face-detection-min-size", type=int, default=50, help="Face detection min size.")
    parser.add_argument(
        "--commentary-model",
        type=str,
        default="gpt-3.5-turbo",
        help="LLM model for generating commentary.",
    )
    parser.add_argument(
        "--generate-commentary",
        action="store_true",
        help="If set, generate commentary for the video.",
    )
    parser.add_argument(
        "--elevenlabs-voice-id",
        type=str,
        default="21m00Tcm4TlvDq8ikWAM",  # A default voice ID
        help="Eleven Labs voice ID to use for the commentary.",
    )
    parser.add_argument(
        "--no-captions",
        action="store_true",
        help="If set, do not burn captions into the video.",
    )
    parser.add_argument(
        "--max-commentary-chars",
        type=int,
        default=300,
        help="Base character limit for generated commentary.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.allow_paid_llm and not args.llm_model:
        args.llm_model = "gpt-4o"
        print(f"Using default LLM model: {args.llm_model}")

    print("Downloading source video...")
    video_path = download_video(args.url, args.output_dir)

    transcript_path = args.output_dir / "transcript.json"
    if transcript_path.exists():
        print(f"Loading cached transcript: {transcript_path}")
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        from pipeline.transcriber import TranscriptSegment

        transcript = [TranscriptSegment(**d) for d in data]
    else:
        print("Transcribing video with Whisper...")
        transcript = transcribe_video(video_path)
        transcript_path.write_text(
            json.dumps([{"start": s.start, "end": s.end, "text": s.text} for s in transcript], ensure_ascii=False),
            encoding="utf-8",
        )

    print("Finding highlight moments...")
    moments = build_micro_moments(
        transcript,
        min_s=args.micro_min,
        max_s=args.micro_max,
    )
    moments = merge_adjacent_moments(moments)

    if args.llm_model and args.allow_paid_llm:
        print(f"Assembling journeys with LLM: {args.llm_model}...")
    else:
        print("Assembling journeys locally...")

    journeys = assemble_journeys(
        moments,
        k=args.top_k,
        min_total_s=args.min_duration,
        max_total_s=args.max_duration,
        llm_model=args.llm_model,
        allow_paid_llm=args.allow_paid_llm,
    )

    # Sort journeys by score and take the top-k
    journeys.sort(key=lambda j: j.score, reverse=True)
    top_journeys = journeys[:args.top_k]

    if args.generate_commentary:
        print("Exporting clips with commentary...")
        clips = export_commentary_clips(
            video_path=video_path,
            transcript=transcript,
            journeys=top_journeys,
            output_dir=args.output_dir,
            kalman_process_variance=args.kalman_process_variance,
            kalman_measurement_variance=args.kalman_measurement_variance,
            caption_position=args.caption_position,
            face_detection_scale_factor=args.face_detection_scale_factor,
            face_detection_min_neighbors=args.face_detection_min_neighbors,
            face_detection_min_size=args.face_detection_min_size,
            no_captions=args.no_captions,
            commentary_model=args.commentary_model,
            elevenlabs_voice_id=args.elevenlabs_voice_id,
            max_commentary_chars=args.max_commentary_chars,
        )
    else:
        print("Exporting clips (9:16 with burned-in captions)...")
        clips = export_journey_shorts(
            video_path=video_path,
            transcript=transcript,
            journeys=top_journeys,
            output_dir=args.output_dir,
            kalman_process_variance=args.kalman_process_variance,
            kalman_measurement_variance=args.kalman_measurement_variance,
            caption_position=args.caption_position,
            face_detection_scale_factor=args.face_detection_scale_factor,
            face_detection_min_neighbors=args.face_detection_min_neighbors,
            face_detection_min_size=args.face_detection_min_size,
            no_captions=args.no_captions,
        )

    print(f"Generated {len(clips)} clips.")

    if clips:
        metadata_path = args.output_dir / "metadata.txt"
        with open(metadata_path, "w", encoding="utf-8") as f:
            for i, clip in enumerate(clips, 1):
                f.write(f"--- Clip {i} ---\n")
                f.write(f"Title: {clip.title}\n")
                f.write(f"Description: {clip.description}\n")
                f.write(f"Hashtags: {' '.join(clip.hashtags or [])}\n\n")
        print(f"Metadata saved to {metadata_path}")

    # Delete the large source file if the pipeline ran successfully and the user
    # did not request to keep it.
    if clips and not args.keep_source:
        try:
            print(f"Deleting source video: {video_path}")
            video_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"Warning: failed to delete source video ({e}).")

    if clips and not args.keep_transcript:
        try:
            print(f"Deleting transcript file: {transcript_path}")
            transcript_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"Warning: failed to delete transcript file ({e}).")

    if args.upload:
        print("Uploading clips to YouTube...")
        upload_clips_to_youtube(
            clips=clips,
            title_prefix=args.title_prefix,
        )

    print("Done.")


if __name__ == "__main__":
    main()
