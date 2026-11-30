import os

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
SAMPLE_RATE = 16000  # Whisper and Sarvam both work at 16 kHz mono
AUDIO_EXTENSIONS = ["mp3", "wav", "m4a", "aac", "ogg", "flac", "webm", "mp4", "mkv", "mov", "avi"]


def _ensure_download_dir() -> None:
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def download_youtube_audio(url: str) -> str:
    """Download audio (YouTube or any yt-dlp supported site) as a 16 kHz mono WAV."""
    _ensure_download_dir()
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s"),
        "noplaylist": True,  # a URL with &list=... must not download the whole playlist
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "postprocessor_args": {"extractaudio": ["-ac", "1", "-ar", str(SAMPLE_RATE)]},
        "quiet": True,
        "noprogress": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        expected = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
        if os.path.exists(expected):
            print(f"Using cached audio: {expected}")
            return expected

        info = ydl.extract_info(url, download=True)

    # yt-dlp records the final (post-processed) path here.
    downloads = info.get("requested_downloads") or []
    if downloads and downloads[0].get("filepath") and os.path.exists(downloads[0]["filepath"]):
        return downloads[0]["filepath"]
    if os.path.exists(expected):
        return expected
    raise FileNotFoundError(f"Downloaded audio not found for {url}")


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to a 16 kHz mono WAV using pydub/ffmpeg."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"File not found: {input_path}")
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(SAMPLE_RATE)
    audio.export(output_path, format="wav")
    return output_path


def prepare_audio(source: str) -> str:
    """Turn a URL or local file path into a WAV file path."""
    source = source.strip().strip('"')
    if is_url(source):
        print("Detected URL. Downloading audio...")
        return download_youtube_audio(source)
    print("Detected local file. Converting to WAV...")
    return convert_to_wav(source)


def chunk_audio(wav_path: str, out_dir: str | None = None, chunk_minutes: int = 10) -> list[str]:
    """Split a WAV into chunk files. Writes into out_dir (defaults to next to the WAV)."""
    audio = AudioSegment.from_wav(wav_path)
    if len(audio) == 0:
        raise ValueError("The audio file is empty.")

    chunk_ms = chunk_minutes * 60 * 1000
    base = os.path.basename(wav_path)
    out_dir = out_dir or os.path.dirname(wav_path)

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk_path = os.path.join(out_dir, f"{base}_chunk_{i}.wav")
        audio[start: start + chunk_ms].export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks


def save_uploaded_file(name: str, data: bytes) -> str:
    """Save an uploaded file into the downloads folder and return its path."""
    upload_dir = os.path.join(DOWNLOAD_DIR, "uploads")
    os.makedirs(upload_dir, exist_ok=True)
    path = os.path.join(upload_dir, os.path.basename(name))  # basename: no path traversal
    with open(path, "wb") as f:
        f.write(data)
    return path


def process_input(source: str) -> list[str]:
    """Download/convert and chunk in one step (chunks are left next to the audio)."""
    wav_path = prepare_audio(source)
    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
