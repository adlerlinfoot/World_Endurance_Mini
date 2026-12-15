"""Extract the timestamped Le Mans team-radio clips into the local audio library."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


AUDIO_DIR = Path(__file__).resolve().parent / "static" / "audio"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--source", action="append", default=[], metavar="VIDEO_ID=PATH",
                        help="reuse a full-length local copy of the source recording")
    parser.add_argument("--missing-only", action="store_true", help="skip clips already installed")
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Install FFmpeg or supply its executable with --ffmpeg.")
    sources = {}
    for source in args.source:
        video, sep, path = source.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"Expected VIDEO_ID=PATH to an existing file, got {source!r}.")
        sources[video] = Path(path).resolve()

    clips = json.loads((AUDIO_DIR / "radio_manifest.json").read_text(encoding="utf-8"))["clips"]
    with tempfile.TemporaryDirectory(prefix="wec-radio-") as directory:
        temp = Path(directory)
        for clip in clips:
            output = AUDIO_DIR / clip["file"]
            if args.missing_only and output.is_file():
                continue
            video = clip["video"]
            if video not in sources:
                runtime = ["--js-runtimes", "node"] if shutil.which("node") else []
                subprocess.run([
                    sys.executable, "-m", "yt_dlp", *runtime, "--no-playlist", "--sleep-interval", "2",
                    "--ffmpeg-location", args.ffmpeg,
                    "-f", "140/bestaudio", "-o", str(temp / (video + ".%(ext)s")),
                    f"https://www.youtube.com/watch?v={video}",
                ], check=True)
                sources[video] = next(temp.glob(video + ".*"))

            duration = clip["end"] - clip["start"]
            filters = (
                "highpass=f=230,lowpass=f=3700,"
                "loudnorm=I=-19:TP=-2:LRA=7,"
                f"afade=t=in:d=0.025,afade=t=out:st={duration - 0.04:.3f}:d=0.04"
            )
            pending = output.with_suffix(".tmp")
            try:
                subprocess.run([
                    args.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-ss", str(clip["start"]), "-i", str(sources[video]),
                    "-vn", "-ac", "1", "-af", f"atrim=duration={duration:.3f},{filters}",
                    "-ar", "24000", "-c:a", "pcm_s16le", "-f", "wav", str(pending),
                ], check=True)
                pending.replace(output)
            finally:
                pending.unlink(missing_ok=True)
            print(output.name)


if __name__ == "__main__":
    main()
