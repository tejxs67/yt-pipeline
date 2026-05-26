from dataclasses import dataclass
import os
from pathlib import Path
from typing import Iterable, List, Sequence, Dict

import ffmpeg
import cv2
import numpy as np
import librosa
from moviepy.editor import VideoFileClip, concatenate_videoclips, AudioFileClip

from .journeys import JourneyShort
from .transcriber import TranscriptSegment
from .constants import _KEYWORDS, EMOJI_MAP
from .commentary import identify_hook, generate_commentary
from .eleven_labs import get_elevenlabs_client, generate_and_save_audio

# --- Kalman Filter for Face Tracking ---

class KalmanFilter:
    """A simple Kalman filter for 2D point tracking."""
    def __init__(self, process_variance, measurement_variance, initial_value):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.state = np.array([initial_value, 0])  # [position, velocity]
        self.covariance = np.eye(2) * 1000  # Initial uncertainty

    def update(self, measurement):
        # Prediction
        F = np.array([[1, 1], [0, 1]])  # State transition matrix
        Q = np.array([[1, 0], [0, 1]]) * self.process_variance  # Process noise
        
        predicted_state = F @ self.state
        predicted_covariance = F @ self.covariance @ F.T + Q

        # Update
        H = np.array([[1, 0]])  # Measurement matrix
        R = self.measurement_variance  # Measurement noise
        
        innovation = measurement - H @ predicted_state
        innovation_covariance = H @ predicted_covariance @ H.T + R
        
        kalman_gain = predicted_covariance @ H.T @ np.linalg.inv(innovation_covariance)
        
        self.state = predicted_state + kalman_gain @ innovation
        self.covariance = predicted_covariance - kalman_gain @ H @ predicted_covariance
        
        return self.state[0]
    
    def predict(self):
        # Prediction only
        F = np.array([[1, 1], [0, 1]])
        self.state = F @ self.state
        return self.state[0]

# --- Face Tracker ---

class FaceTracker:
    """Tracks a single face with a Kalman filter."""
    def __init__(self, process_variance, measurement_variance, initial_center, initial_size, frame_timestamp):
        self.kalman_x = KalmanFilter(process_variance, measurement_variance, initial_center[0])
        self.kalman_y = KalmanFilter(process_variance, measurement_variance, initial_center[1])
        self.last_known_center = initial_center
        self.last_known_size = initial_size
        self.last_seen = frame_timestamp
        self.misses = 0

    def update(self, center, size, frame_timestamp):
        self.last_known_center = (
            self.kalman_x.update(center[0]),
            self.kalman_y.update(center[1])
        )
        self.last_known_size = size
        self.last_seen = frame_timestamp
        self.misses = 0

    def predict(self, frame_timestamp):
        # If the face is lost, predict its next position
        self.last_known_center = (self.kalman_x.predict(), self.kalman_y.predict())
        self.misses += 1
        return self.last_known_center

    @property
    def center(self):
        return (int(self.last_known_center[0]), int(self.last_known_center[1]))

    @property
    def size(self):
        return self.last_known_size

class MultiFaceTracker:
    """Detects and tracks multiple faces in a video frame."""
    def __init__(self, process_variance, measurement_variance, scale_factor, min_neighbors, min_size, max_faces=2):
        self.face_cascade = cv2.CascadeClassifier("models/haarcascade_frontalface_default.xml")
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.max_faces = max_faces
        self.trackers: List[FaceTracker] = []
        self.max_distance_threshold = 150  # Max pixel distance to associate a detection with a tracker
        self.max_misses = 10  # Max frames to keep a tracker without a detection

    def _distance(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def track_faces(self, frame, frame_timestamp):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, self.scale_factor, self.min_neighbors, minSize=(self.min_size, self.min_size))

        detected_centers = [(x + w / 2, y + h / 2) for x, y, w, h in faces]
        detected_sizes = [(w, h) for x, y, w, h in faces]

        # --- Match detections to existing trackers ---
        unmatched_detections = list(range(len(faces)))
        tracker_matches = [-1] * len(self.trackers)  # Index of detection for each tracker

        for i, tracker in enumerate(self.trackers):
            # Find the closest detection to this tracker
            min_dist = self.max_distance_threshold
            best_match = -1
            for j in unmatched_detections:
                dist = self._distance(tracker.last_known_center, detected_centers[j])
                if dist < min_dist:
                    min_dist = dist
                    best_match = j
            
            if best_match != -1:
                tracker_matches[i] = best_match
                unmatched_detections.remove(best_match)
        
        # --- Update trackers ---
        for i, tracker in enumerate(self.trackers):
            detection_idx = tracker_matches[i]
            if detection_idx != -1:
                # Matched: update the tracker
                center = detected_centers[detection_idx]
                size = detected_sizes[detection_idx]
                tracker.update(center, size, frame_timestamp)
            else:
                # Not matched: predict the next position
                tracker.predict(frame_timestamp)

        # --- Remove lost trackers ---
        self.trackers = [t for t in self.trackers if t.misses <= self.max_misses]
        
        # --- Add new trackers for unmatched detections ---
        # Prioritize larger faces when adding new trackers
        unmatched_detections.sort(key=lambda i: detected_sizes[i][0] * detected_sizes[i][1], reverse=True)

        for detection_idx in unmatched_detections:
            if len(self.trackers) < self.max_faces:
                center = detected_centers[detection_idx]
                size = detected_sizes[detection_idx]
                self.trackers.append(FaceTracker(
                    self.process_variance, 
                    self.measurement_variance, 
                    center, 
                    size,
                    frame_timestamp
                ))

        # --- Sort trackers by face size (area) for consistent ordering ---
        self.trackers.sort(key=lambda t: t.size[0] * t.size[1], reverse=True)
        
        return self.trackers

# --- Audio Energy ---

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

# --- Video Processing ---

@dataclass
class ExportedClip:
    path: Path
    start: float
    end: float
    text: str
    title: str | None = None
    description: str | None = None
    hashtags: list[str] | None = None


def _format_time(t: float) -> str:
    """Convert seconds to ffmpeg-friendly time format."""
    hrs = int(t // 3600)
    mins = int((t % 3600) // 60)
    secs = t % 60
    return f"{hrs:02d}:{mins:02d}:{secs:06.3f}"


def _draw_trending_caption(frame, text, caption_position):
    """
    Draw a 'trending' style caption: bold, white/yellow, black border, centered, with emojis.
    """
    if text.strip() == "?????":
        return
        
    h, w, _ = frame.shape
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 2.0
    thickness = 6
    color = (255, 255, 255)  # White
    highlight_color = (0, 255, 255) # Yellow
    border_color = (0, 0, 0)
    border_thickness = 12

    text = text.upper()
    
    words = text.split()
    
    # Create lines of words
    lines = []
    max_line_width = w * 0.8 # 80% of frame width
    
    current_line_words = []
    current_line_width = 0

    # Get space width once
    (space_w, _), _ = cv2.getTextSize(" ", font, font_scale, thickness)

    for word in words:
        # Replace with emoji if found
        emoji_key = word.lower().strip(".,!?")
        word_to_draw = EMOJI_MAP.get(emoji_key, word)
        
        (word_w, word_h), _ = cv2.getTextSize(word_to_draw, font, font_scale, thickness)
        
        if current_line_width + word_w > max_line_width and current_line_words:
            lines.append(current_line_words)
            current_line_words = [word_to_draw]
            current_line_width = word_w
        else:
            current_line_words.append(word_to_draw)
            current_line_width += word_w + space_w
    
    if current_line_words:
        lines.append(current_line_words)

    # Calculate total height for centering
    (_, line_h), _ = cv2.getTextSize("X", font, font_scale, thickness)
    total_h = len(lines) * (line_h + 20) # 20px padding
    start_y = h - total_h - caption_position

    # Draw lines
    for i, line_words in enumerate(lines):
        # Calculate line width
        line_width = sum(cv2.getTextSize(word, font, font_scale, thickness)[0][0] for word in line_words)
        line_width += (len(line_words) - 1) * space_w

        lx = (w - line_width) // 2
        ly = start_y + i * (line_h + 20) + line_h

        # Draw each word in the line
        for word in line_words:
            word_for_keyword_check = word.lower().strip(".,!?")
            word_color = highlight_color if word_for_keyword_check in _KEYWORDS else color

            # Draw border
            cv2.putText(frame, word, (lx, ly), font, font_scale, border_color, border_thickness, cv2.LINE_AA)
            # Draw text
            cv2.putText(frame, word, (lx, ly), font, font_scale, word_color, thickness, cv2.LINE_AA)
            
            (word_w, _), _ = cv2.getTextSize(word, font, font_scale, thickness)
            lx += word_w + space_w

def _render_segment(
    *,
    video_path: Path,
    transcript: List[TranscriptSegment],
    start: float,
    end: float,
    out_path: Path,
    kalman_process_variance: float,
    kalman_measurement_variance: float,
    caption_position: int,
    face_detection_scale_factor: float,
    face_detection_min_neighbors: int,
    face_detection_min_size: int,
    no_captions: bool = False,
) -> None:
    duration = end - start
    if duration < 0.3:
        return

    # 1. Extract audio using ffmpeg
    audio_tmp = out_path.with_suffix(".audio.m4a")
    (
        ffmpeg.input(str(video_path), ss=start, t=duration)
        .output(str(audio_tmp), acodec="aac", vn=None)
        .run(overwrite_output=True, quiet=True)
    )

    # 2. Process video using OpenCV
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30.0
    
    # Target size: 4:3 (e.g., 1440x1080) inside a 9:16 frame (1080x1920)
    target_w, target_h = 1080, 1920
    
    video_tmp = out_path.with_suffix(".video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_tmp), fourcc, fps, (target_w, target_h))

    segs = [s for s in transcript if s.end > start and s.start < end]

    # --- Dynamic Zoom based on Audio Energy ---
    avg_energy = _calculate_audio_energy(str(video_path), start, end)
    # Map energy to a zoom range (e.g., 1.0 to 1.15)
    zoom_factor = 1.0 + min(avg_energy * 3.0, 0.15)
    
    tracker = MultiFaceTracker(
        process_variance=kalman_process_variance,
        measurement_variance=kalman_measurement_variance,
        scale_factor=face_detection_scale_factor,
        min_neighbors=face_detection_min_neighbors,
        min_size=face_detection_min_size,
    )
    frame_count = 0
    total_frames = int(duration * fps)

    smoothing_factor = 0.1  # Smaller value = smoother camera
    smooth_x, smooth_y = -1, -1

    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break
        
        h, w, _ = frame.shape
        current_time = start + (frame_count / fps)
        final_frame = np.zeros((target_h, target_w, 3), dtype=np.uint8)

        trackers = tracker.track_faces(frame, current_time)

        target_x_offset, target_y_offset = -1, -1
        crop_w, crop_h = -1, -1

        # Always use the single-face logic, which will follow the largest face
        # if available, or center crop otherwise.
        aspect = 4 / 5  # 4:5 aspect ratio for the main content
        crop_h = int(h / zoom_factor)
        crop_w = int(crop_h * aspect)

        if crop_w > w:
            crop_w = w
            crop_h = int(w / aspect)

        if trackers:
            # --- Follow the most prominent (largest) face ---
            face_center = trackers[0].center
            target_x_offset = face_center[0] - crop_w // 2
            target_y_offset = face_center[1] - crop_h // 2
        else:
            # --- Zero faces, center crop ---
            target_x_offset = (w - crop_w) // 2
            target_y_offset = (h - crop_h) // 2

        # Apply smoothing
        if smooth_x == -1: # First frame
            smooth_x, smooth_y = target_x_offset, target_y_offset
        else:
            smooth_x = int(smooth_x * (1 - smoothing_factor) + target_x_offset * smoothing_factor)
            smooth_y = int(smooth_y * (1 - smoothing_factor) + target_y_offset * smoothing_factor)

        x_offset = max(0, min(smooth_x, w - crop_w))
        y_offset = max(0, min(smooth_y, h - crop_h))
        
        cropped_frame = frame[y_offset:y_offset+crop_h, x_offset:x_offset+crop_w]

        # Fit the 4:3 crop into the 1080x1920 frame
        fit_h = target_w * (1 / aspect)
        fit_h = int(fit_h)
        
        resized_crop = cv2.resize(cropped_frame, (target_w, fit_h), interpolation=cv2.INTER_LANCZOS4)

        # Place the resized crop in the center of the 9:16 frame
        y_pos = (target_h - fit_h) // 2
        final_frame[y_pos:y_pos+fit_h, 0:target_w] = resized_crop


        current_time_for_caption = start + (frame_count / fps)
        if not no_captions:
            for seg in segs:
                if seg.start <= current_time_for_caption <= seg.end:
                    # Adjust caption position to be within the 9:16 frame
                    _draw_trending_caption(final_frame, seg.text, caption_position)
                    break
        
        writer.write(final_frame)
        frame_count += 1

    cap.release()
    writer.release()

    (
        ffmpeg.input(str(video_tmp))
        .output(
            ffmpeg.input(str(audio_tmp)).audio,
            str(out_path),
            vcodec="libx264",
            acodec="aac",
            pix_fmt="yuv420p",
            preset="fast",
            movflags="+faststart"
        )
        .run(overwrite_output=True, quiet=True)
    )

    audio_tmp.unlink(missing_ok=True)
    video_tmp.unlink(missing_ok=True)

def _concat_mp4s(inputs: Sequence[Path], output: Path) -> None:
    concat_list = output.with_suffix(".concat.txt")
    lines = [f"file '{p.resolve().as_posix()}'" for p in inputs]
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = ffmpeg.output(
        ffmpeg.input(str(concat_list), format="concat", safe=0),
        str(output),
        movflags="+faststart",
    )
    ffmpeg.run(out, overwrite_output=True, quiet=False)
    try:
        concat_list.unlink(missing_ok=True)
    except Exception:
        pass


def export_journey_shorts(
    *,
    video_path: Path,
    transcript: List[TranscriptSegment],
    journeys: Iterable[JourneyShort],
    output_dir: Path,
    kalman_process_variance: float,
    kalman_measurement_variance: float,
    caption_position: int,
    face_detection_scale_factor: float,
    face_detection_min_neighbors: int,
    face_detection_min_size: int,
    no_captions: bool = False,
) -> List[ExportedClip]:
    clips: List[ExportedClip] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for idx, journey in enumerate(journeys, start=1):
        subclips: List[Path] = []
        for j, m in enumerate(journey.moments, start=1):
            sub = tmp_dir / f"clip_{idx:02d}_part_{j:02d}.mp4"
            _render_segment(
                video_path=video_path,
                transcript=transcript,
                start=m.start,
                end=m.end,
                out_path=sub,
                kalman_process_variance=kalman_process_variance,
                kalman_measurement_variance=kalman_measurement_variance,
                caption_position=caption_position,
                face_detection_scale_factor=face_detection_scale_factor,
                face_detection_min_neighbors=face_detection_min_neighbors,
                face_detection_min_size=face_detection_min_size,
                no_captions=no_captions,
            )
            subclips.append(sub)

        out_path = output_dir / f"clip_{idx:02d}.mp4"
        _concat_mp4s(subclips, out_path)

        clips.append(
            ExportedClip(
                path=out_path,
                start=min(m.start for m in journey.moments),
                end=max(m.end for m in journey.moments),
                text=" ".join(m.text for m in journey.moments),
                title=journey.title,
                description=journey.description,
                hashtags=journey.hashtags,
            )
        )

    return clips



def export_commentary_clips(
    *,
    video_path: Path,
    transcript: List[TranscriptSegment],
    journeys: Iterable[JourneyShort],
    output_dir: Path,
    kalman_process_variance: float,
    kalman_measurement_variance: float,
    caption_position: int,
    face_detection_scale_factor: float,
    face_detection_min_neighbors: int,
    face_detection_min_size: int,
    no_captions: bool = False,
    commentary_model: str,
    elevenlabs_voice_id: str,
    max_commentary_chars: int,
) -> List[ExportedClip]:
    clips: List[ExportedClip] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "_tmp_commentary"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    
    elevenlabs_client = get_elevenlabs_client()

    for idx, journey in enumerate(journeys, start=1):
        # 1. Get the full clip for the journey
        start_time = min(m.start for m in journey.moments)
        end_time = max(m.end for m in journey.moments)
        journey_segments = [s for s in transcript if s.start >= start_time and s.end <= end_time]
        
        # 2. Generate commentary for this journey
        print(f"Generating commentary for clip {idx} (score: {journey.score:.2f})...")
        journey_transcript = " ".join([s.text for s in journey_segments])
        # Dynamic char limit based on score
        char_limit = max_commentary_chars + int(journey.score * 150)
        commentary_text = generate_commentary(journey_transcript, model=commentary_model, max_chars=char_limit)
        
        # 3. Generate audio for the commentary
        audio_path = tmp_dir / f"commentary_{idx}.mp3"
        generate_and_save_audio(
            client=elevenlabs_client,
            text=commentary_text,
            voice=elevenlabs_voice_id,
            output_path=str(audio_path),
        )
        print(f"Audio for clip {idx} saved to {audio_path}")

        with VideoFileClip(str(video_path)).subclip(start_time, end_time) as video:
            # 4. Identify the hook
            hook = identify_hook(journey_segments, model=commentary_model)
            hook_start = hook["start"] - start_time
            hook_end = hook["end"] - start_time

            # 5. Reorder the video
            hook_clip = video.subclip(hook_start, hook_end)
            main_clip_part1 = video.subclip(0, hook_start)
            main_clip_part2 = video.subclip(hook_end, video.duration)
            
            reordered_video = concatenate_videoclips([hook_clip, main_clip_part1, main_clip_part2])

            # 6. Add commentary audio
            with AudioFileClip(str(audio_path)) as commentary_audio:
                if commentary_audio.duration > reordered_video.duration:
                    final_audio = commentary_audio.subclip(0, reordered_video.duration)
                else:
                    final_audio = commentary_audio
                
                final_video = reordered_video.set_audio(final_audio)

                # 7. Save and render
                temp_video_path = tmp_dir / f"temp_reordered_{idx}.mp4"
                final_video.write_videofile(str(temp_video_path), codec="libx264", audio_codec="aac", temp_audiofile=tmp_dir / 'temp-audio.m4a', remove_temp=True)

                out_path = output_dir / f"clip_{idx:02d}.mp4"
                _render_segment(
                    video_path=temp_video_path,
                    transcript=journey_segments,
                    start=0,
                    end=final_video.duration,
                    out_path=out_path,
                    kalman_process_variance=kalman_process_variance,
                    kalman_measurement_variance=kalman_measurement_variance,
                    caption_position=caption_position,
                    face_detection_scale_factor=face_detection_scale_factor,
                    face_detection_min_neighbors=face_detection_min_neighbors,
                    face_detection_min_size=face_detection_min_size,
                    no_captions=no_captions,
                )

                clips.append(
                    ExportedClip(
                        path=out_path,
                        start=start_time,
                        end=end_time,
                        text=" ".join(m.text for m in journey.moments),
                        title=journey.title,
                        description=journey.description,
                        hashtags=journey.hashtags,
                    )
                )

    return clips

