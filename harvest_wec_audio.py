"""Harvest local WEC sound samples and write the Web Audio manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal


SEARCHES = {
    "porsche_v8": "Porsche 963 cockpit pure sound WEC onboard lap Le Mans",
    "toyota_v6": "Toyota GR010 Hybrid pure sound testing onboard",
    "bmw_v8": "BMW M Hybrid V8 pure sound testing onboard",
    "ferrari_v6": "Ferrari 499P pure sound testing onboard",
    "cadillac_v8": "Cadillac V-Series.R cockpit pure sound WEC onboard lap Le Mans",
    "alpine_v6": "Alpine A424 pure sound testing onboard",
    "peugeot_v6": "Peugeot 9X8 pure sound testing onboard",
    "aston_v12": "Aston Martin Valkyrie LMH pure sound testing onboard",
    "genesis_v8": "Genesis GMR-001 pure sound WEC onboard lap",
    "gt3_mix": "LMGT3 Porsche 911 GT3 R Ferrari 296 GT3 pure sound onboard",
    "porsche_gt3": "Porsche 911 GT3 R LMGT3 FIA WEC onboard cockpit Le Mans",
    "ferrari_gt3": "Ferrari 296 GT3 LMGT3 pure sound onboard cockpit lap",
    "ford_gt3": "Ford Mustang GT3 pure sound onboard cockpit lap",
    "corvette_gt3": "Corvette Z06 GT3.R pure sound onboard cockpit lap",
    "lexus_gt3": "Lexus RC F GT3 pure sound onboard cockpit lap",
    "aston_gt3": "Aston Martin Vantage GT3 pure sound onboard cockpit lap",
    "mclaren_gt3": "McLaren 720S GT3 pure sound onboard cockpit lap",
    "bmw_gt3": "BMW M4 GT3 pure sound onboard cockpit lap",
    "mercedes_gt3": "Mercedes-AMG GT3 pure sound onboard cockpit lap",
    "lamborghini_gt3": "Lamborghini Huracan GT3 EVO2 pure sound onboard cockpit lap",
    "pit_and_ev": "LMDh pit stop electric mode bump start pure sound",
}
MODEL_TITLES = {
    key: re.compile(pattern, re.I) for key, pattern in {
        "porsche_v8": r"Porsche.*963|Porsche Penske Motorsport|Porsche\s*#6\s+Kevin Estre",
        "toyota_v6": r"GR[ -]?010|Toyota.{0,35}Hypercar",
        "bmw_v8": r"BMW.{0,35}(?:Hybrid V8|V8 Hypercar)",
        "ferrari_v6": r"499P",
        "cadillac_v8": r"V[ -]?Series\.?R|Cadillac.{0,35}(?:GTP|Hypercar|LMDh)",
        "alpine_v6": r"A424|Alpine.{0,35}Hypercar",
        "peugeot_v6": r"9X8|Peugeot.{0,35}Hypercar",
        "aston_v12": r"Valkyrie|Aston Martin.{0,35}Hypercar",
        "genesis_v8": r"GMR[ -]?001",
        "gt3_mix": r"GT[ -]?3|296|911|Corvette.{0,20}Z06",
        "porsche_gt3": r"(?:Porsche|911).*GT3\s*R\b",
        "ferrari_gt3": r"296\s*(?:LM)?GT3",
        "ford_gt3": r"Mustang\s*(?:LM)?GT3",
        "corvette_gt3": r"Z06\s*(?:LM)?GT3[ .]*R\b",
        "lexus_gt3": r"RC\s*F\s*(?:LM)?GT3",
        "aston_gt3": r"Vantage\s*(?:AMR\s*)?(?:LM)?GT3",
        "mclaren_gt3": r"720S\s*(?:LM)?GT3",
        "bmw_gt3": r"M4\s*(?:LM)?GT3",
        "mercedes_gt3": r"Mercedes[ -]AMG\s*(?:LM)?GT3",
        "lamborghini_gt3": r"Hurac[aá]n\s*(?:LM)?GT3",
        "pit_and_ev": r"pit|electric|hybrid|start",
    }.items()
}
ONBOARD_REFERENCES = {
    "porsche_v8": ("https://www.youtube.com/watch?v=CJikKb2x7jQ", "https://www.youtube.com/watch?v=mFCIXcsflAg"),
    "toyota_v6": ("https://www.youtube.com/watch?v=N2yoZjeZ3Xo",),
    "cadillac_v8": ("https://www.youtube.com/watch?v=rTKgR0OhGA0",),
    "alpine_v6": ("https://www.youtube.com/watch?v=cGHjUYQk1y8",),
    "peugeot_v6": ("https://www.youtube.com/watch?v=ZhFM_yxZhmA",),
    "aston_v12": ("https://www.youtube.com/watch?v=-gmn3towcUo",),
    "corvette_gt3": ("https://www.youtube.com/watch?v=Deo6S5ucjOk",),
}
PREFERRED_ONBOARD = {
    "bmw_v8": (("hYHp_kr8Nyc", "24 Heures du Mans 2026 - BMW M HYBRID V8 HYPERPOLE ONBOARD", None),),
    "porsche_gt3": (
        ("srwKGyUCWQs", "Macau Guia Circuit onboard - Porsche 911 GT3 R (992)", None),
        ("LtHaV-F-ElE", "PURE SOUND: Jason Hart Attacks Spa in the Porsche 911 GT3 R | 3 Laps Cinematic Onboard", None),
    ),
    "ferrari_gt3": (("9GaMD3FhTIQ", "Ferrari 296 GT3 | Max Verstappen onboard fastest lap at Nurburgring", None),),
    "ford_gt3": (
        ("UCMySKEoK4Y", "Ford Mustang GT3 Onboard Cam | IMSA Road America | Ford Racing", (2200, 2520)),
    ),
}
REPLACED_ONBOARD = {"porsche_gt3": "4RIcTgp2LL4", "ferrari_gt3": "NjZZfmR5WeQ"}
STATES = ("int_ambient", "int_on_throttle", "int_off_throttle", "ext_chase", "ext_flyby")
EVENTS = ("ev_whine", "ice_bump_start", "pit_limiter", "gear_grind_fault")
REJECTED = re.compile(
    r"highlights|review|interview|commentary|podcast|gameplay|sim.?racing|gran turismo|"
    r"assetto corsa|iracing|forza motorsport|le mans ultimate", re.I
)
ONBOARD = re.compile(r"on.?board|in.?car|cockpit|driver.?view|\bpov\b", re.I)
TRACKSIDE = re.compile(r"track.?side|fly.?by|pass.?by|exterior|external|off.?board", re.I)
AUTH_REQUIRED = re.compile(r"sign.?in|log.?in|authentication|confirm you.re not a bot|cookies.from.browser", re.I)
SAMPLE_RATE = 22_050
FRAME = 1024
HOP = 256
WINDOWS = (1.8, 2.3, 2.8)
PEAK_TARGET = 10 ** (-1.5 / 20)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "static" / "audio"
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    path: Path
    title: str
    reference: str
    offset_seconds: float = 0.0


@dataclass(frozen=True)
class Slice:
    source: Source
    start: int
    end: int
    score: float


def source_perspective(title):
    if TRACKSIDE.search(title):
        return "trackside"
    if ONBOARD.search(title) and not REJECTED.search(title):
        return "onboard"
    return "unknown"


def yt_dlp(arguments, *, browser_cookies, timeout):
    command = [sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
               "--sleep-interval", "2", "--socket-timeout", "12", "--retries", "1"]
    if shutil.which("node"):
        command += ["--js-runtimes", "node"]
    result = subprocess.run(command + arguments, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.returncode and browser_cookies and AUTH_REQUIRED.search(result.stderr):
        LOGGER.info("YouTube requested authentication. Retrying with the local Chrome profile.")
        result = subprocess.run(command + ["--cookies-from-browser", "chrome"] + arguments,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=timeout)
    if result.returncode:
        LOGGER.warning("yt-dlp reported: %s", result.stderr.strip()[-700:] or result.returncode)
    return result


def search(key, browser_cookies):
    result = yt_dlp(["--skip-download", "--dump-json", f"ytsearch3:{SEARCHES[key]}"],
                    browser_cookies=browser_cookies, timeout=85)
    yield from matching_sources(key, result.stdout)


def matching_sources(key, metadata):
    seen = set()
    for line in metadata.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        duration, title, video_id = entry.get("duration"), entry.get("title") or "", entry.get("id") or ""
        if (not isinstance(duration, (int, float)) or not 60 < duration < 900 or REJECTED.search(title)
                or "Gaming" in (entry.get("categories") or []) or not MODEL_TITLES[key].search(title)
                or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) or video_id in seen
                or video_id == REPLACED_ONBOARD.get(key)):
            continue
        seen.add(video_id)
        yield f"https://www.youtube.com/watch?v={video_id}", title, video_id


def download_source(root, url, title, video_id, browser_cookies, ffmpeg, section=None):
    output = root / f"{video_id}.wav"
    if not output.is_file():
        audio_format = "234/140/bestaudio" if section else "bestaudio/best"
        options = ["--format", audio_format, "--extract-audio", "--audio-format", "wav",
                   "--ffmpeg-location", str(ffmpeg), "--output", str(output.with_suffix(".%(ext)s"))]
        if section:
            options += ["--download-sections", f"*{section[0]}-{section[1]}"]
        try:
            yt_dlp(options + [url], browser_cookies=browser_cookies, timeout=160)
        except subprocess.TimeoutExpired:
            LOGGER.warning("Download timed out for %s", url)
    if output.is_file():
        return Source(output, title, url, section[0] if section else 0.0)
    return None


def download_sources(key, root, browser_cookies, ffmpeg):
    preferred = []
    for video_id, title, section in PREFERRED_ONBOARD.get(key, ()):
        url = f"https://www.youtube.com/watch?v={video_id}"
        source = download_source(root, url, title, video_id, browser_cookies, ffmpeg, section)
        if source is not None:
            preferred.append(source)
    if preferred:
        yield from preferred
        return
    try:
        candidates = list(search(key, browser_cookies))
    except subprocess.TimeoutExpired:
        LOGGER.warning("Search timed out for %s.", key)
        candidates = []
    for reference in ONBOARD_REFERENCES.get(key, ()):
        if any(url == reference for url, _, _ in candidates):
            continue
        try:
            result = yt_dlp(["--skip-download", "--dump-json", reference],
                            browser_cookies=browser_cookies, timeout=45)
            candidates.extend(matching_sources(key, result.stdout))
        except subprocess.TimeoutExpired:
            LOGGER.warning("Onboard reference timed out: %s", reference)
    for url, title, video_id in candidates:
        source = download_source(root, url, title, video_id, browser_cookies, ffmpeg)
        if source is not None:
            yield source


def load_audio(source):
    y, rate = sf.read(source.path, dtype="float32", always_2d=True)
    if not len(y):
        return np.empty(0), np.empty(0)
    # Retain peaks from both channels for clipping detection before the downmix.
    peaks = np.max(np.abs(y), axis=1)
    mono = np.mean(y, axis=1)
    mono -= np.mean(mono)
    if rate != SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=SAMPLE_RATE)
        indices = np.minimum((np.arange(mono.size) * (rate / SAMPLE_RATE)).astype(int), len(peaks) - 1)
        # Each destination sample represents a span of the original recording.
        peaks = np.maximum.reduceat(peaks, np.unique(indices)) if rate > SAMPLE_RATE else peaks[indices]
        if peaks.size < mono.size:
            peaks = np.pad(peaks, (0, mono.size - peaks.size), mode="edge")
    return mono, peaks


def classify(center, envelope, *, perspective, shared, title):
    rms = float(np.sqrt(np.mean(envelope**2)))
    if rms < 0.02:
        return {}
    edge_count = max(2, len(envelope) // 8)
    edge = float(np.mean(np.r_[envelope[:edge_count], envelope[-edge_count:]]))
    peak = float(np.max(envelope))
    crest = peak / max(edge, 1e-6)
    spread = float(np.std(envelope) / (rms + 1e-6))
    t = np.arange(center.size) * HOP / SAMPLE_RATE
    t -= t.mean()
    slope = float(np.dot(t, center - np.mean(center)) / np.dot(t, t))
    brightness = float(np.median(center))
    middle_peak = edge_count <= np.argmax(envelope) < envelope.size - edge_count
    if shared:
        # These are acoustic candidates. Search titles can improve the ranking,
        # but waveform shape alone cannot confirm a particular pit procedure.
        return {
            "ev_whine": brightness / 2500 + ("electric" in title) - spread - abs(slope) / 2200,
            "ice_bump_start": crest / 4 + max(slope, 0) / 1900 + ("start" in title),
            "pit_limiter": rms * 2 - spread - abs(slope) / 1300 + ("limiter" in title),
            "gear_grind_fault": spread + crest / 10 + max(0, -slope) / 1100 + ("shift" in title),
        }

    scores = {}
    if perspective != "onboard":
        bonus = 0.7 if perspective == "trackside" else 0
        if crest > 4.2 and middle_peak:
            scores["ext_flyby"] = crest + bonus
        if abs(slope) < 400 and rms >= 0.045 and crest < 2.5:
            scores["ext_chase"] = min(1, rms * 4) - spread - abs(slope) / 900 + bonus
    if perspective == "onboard":
        bonus = 0.7
        if slope < -180 and (spread > 0.10 or crest > 1.3):
            scores["int_off_throttle"] = min(3, -slope / 420) + spread + bonus
        if -160 <= slope <= 1700 and crest < 2.7:
            scores["int_on_throttle"] = min(1, rms * 4) - spread + slope / 2500 + bonus
    return scores


def analyze(source, *, shared=False):
    audio, peaks = load_audio(source)
    if audio.size < int(min(WINDOWS) * SAMPLE_RATE):
        return audio, {}
    magnitude = np.abs(librosa.stft(audio, n_fft=FRAME, hop_length=HOP, center=False))
    energy = librosa.feature.rms(y=audio, frame_length=FRAME, hop_length=HOP, center=False)[0]
    centroids = librosa.feature.spectral_centroid(S=magnitude, sr=SAMPLE_RATE, n_fft=FRAME)[0]
    title = source.title.lower()
    perspective = source_perspective(title)
    if shared and perspective != "onboard":
        return audio, {}
    engine_share = None
    if perspective == "onboard" and not shared:
        frequencies = librosa.fft_frequencies(sr=SAMPLE_RATE, n_fft=FRAME)
        power = magnitude**2
        engine = power[(frequencies >= 85) & (frequencies <= 850)].sum(axis=0)
        engine_share = engine / np.maximum(power.sum(axis=0), 1e-12)
    buckets = defaultdict(list)
    for seconds in WINDOWS:
        samples = round(SAMPLE_RATE * seconds)
        frames = (samples - FRAME) // HOP + 1
        for first in range(0, (audio.size - samples) // HOP + 1, 60):
            begin, end = first * HOP, first * HOP + samples
            if np.max(peaks[begin:end]) > 0.99:
                continue
            section = slice(first, first + frames)
            for state, score in classify(centroids[section], energy[section], perspective=perspective,
                                         shared=shared, title=title).items():
                buckets[state].append(Slice(source, begin, end, score))
            if (engine_share is not None and seconds == max(WINDOWS)
                    and begin >= 3 * SAMPLE_RATE and end <= audio.size - 2 * SAMPLE_RATE):
                levels, bass, tone = energy[section], engine_share[section], centroids[section]
                low, mid, high = np.quantile(levels, [0.10, 0.50, 0.90])
                if low >= 0.025 and low >= 0.58 * high:
                    drift = np.std(tone) / max(np.mean(tone), 1)
                    score = 2 * np.quantile(bass, 0.20) + low / high - drift + 0.15 * min(mid / 0.12, 1)
                    buckets["int_ambient"].append(Slice(source, begin, end, float(score)))
    return audio, buckets


def condition_clip(samples, *, loop):
    data = signal.detrend(samples, type="constant")
    fade = round(0.025 * SAMPLE_RATE)
    weight = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
    if loop:
        # Blend the tail into the head and wrap into the next head sample.
        data = np.concatenate((data[fade:-fade], data[-fade:] * (1 - weight) + data[:fade] * weight))
    else:
        data[:fade] *= weight
        data[-fade:] *= weight[::-1]
    peak = np.max(np.abs(data))
    return data * (PEAK_TARGET / peak) if peak else data


def variations(candidates, count):
    selected = []
    for candidate in sorted(candidates, key=lambda clip: -clip.score):
        if any(other.source == candidate.source and candidate.start < other.end and
               candidate.end > other.start for other in selected):
            continue
        selected.append(candidate)
        if len(selected) == count:
            break
    return selected


def save_clip(output, filename, candidate, audio, *, loop):
    samples = condition_clip(audio[candidate.start:candidate.end], loop=loop)
    filepath = output / filename
    temporary = filepath.with_suffix(".tmp")
    sf.write(temporary, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    temporary.replace(filepath)
    return {
        "file": filename, "source": candidate.source.reference, "title": candidate.source.title,
        "perspective": source_perspective(candidate.source.title),
        "start_seconds": round(candidate.source.offset_seconds + candidate.start / SAMPLE_RATE, 3),
        "duration_seconds": round(len(samples) / SAMPLE_RATE, 3),
    }


def local_sources(specs):
    sources = defaultdict(list)
    for spec in specs:
        key, _, filename = spec.partition("=")
        path = Path(filename)
        if key not in SEARCHES or not filename or not path.is_file():
            raise ValueError(f"Expected a known KEY=FILE pointing to a local recording: {spec}")
        sources[key].append(Source(path.resolve(), path.stem, path.name))
    return sources


def build_manifest(keys, output, local, *, ffmpeg=None, browser_cookies=True):
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        previous = {}
    previous = previous if isinstance(previous, dict) else {}
    profiles = previous.get("profiles", {})
    events = previous.get("events", {})

    def available(entry):
        filename = entry.get("file") if isinstance(entry, dict) else None
        return isinstance(filename, str) and Path(filename).name == filename and (output / filename).is_file()

    def valid_profile_clip(key, state, clip):
        if not available(clip):
            return False
        title = clip.get("title") or ""
        replaced = REPLACED_ONBOARD.get(key)
        if replaced and str(clip.get("source", "")).endswith("v=" + replaced):
            return False
        return bool(MODEL_TITLES[key].search(title)
                    and (not state.startswith("int_") or source_perspective(title) == "onboard"))

    profiles = {
        key: {state: [clip for clip in states.get(state, []) if valid_profile_clip(key, state, clip)]
              for state in STATES}
        for key, states in profiles.items() if key in SEARCHES and isinstance(states, dict)
    }
    events = {state: clip for state, clip in events.items() if state in EVENTS and available(clip)}
    with tempfile.TemporaryDirectory(prefix="wec-audio-") as directory:
        for key in keys:
            clips = defaultdict(list)
            audio_by_source = {}
            try:
                for source in local.get(key) or download_sources(key, Path(directory), browser_cookies, ffmpeg):
                    if not MODEL_TITLES[key].search(source.title):
                        continue
                    try:
                        samples, candidates = analyze(source, shared=key == "pit_and_ev")
                    except (ValueError, RuntimeError, OSError) as error:
                        LOGGER.warning("Could not analyze %s: %s", source.title, error)
                        continue
                    audio_by_source[source] = samples
                    for state, items in candidates.items():
                        clips[state].extend(items)
            except subprocess.TimeoutExpired:
                LOGGER.warning("Search timed out for %s. Continuing.", key)

            if key == "pit_and_ev":
                used = []
                for state in EVENTS:
                    candidates = [clip for clip in clips[state] if not any(
                        old.source == clip.source and clip.start < old.end and clip.end > old.start for old in used)]
                    for clip in variations(candidates, 1):
                        events[state] = save_clip(output, f"{state}.wav", clip, audio_by_source[clip.source],
                                                  loop=state in {"ev_whine", "pit_limiter"})
                        used.append(clip)
                continue

            profile = profiles.setdefault(key, {state: [] for state in STATES})
            for state in STATES:
                selected = variations(clips[state], 4)
                if not selected:
                    continue
                entries = []
                for clip in selected:
                    offset = round(clip.source.offset_seconds * SAMPLE_RATE)
                    token = hashlib.sha256(
                        f"{clip.source.reference}:{offset + clip.start}:{offset + clip.end}".encode()
                    ).hexdigest()[:12]
                    filename = f"{key}_{state}_{token}.wav"
                    entries.append(save_clip(output, filename, clip, audio_by_source[clip.source],
                                             loop=state not in {"int_ambient", "ext_flyby"}))
                profile[state] = entries
            LOGGER.info("%s: %s", key, ", ".join(f"{state}={len(profile[state])}" for state in STATES))
    manifest = {"version": 1, "sample_rate": SAMPLE_RATE, "profiles": profiles, "events": events}
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SEARCHES, action="append", help="Limit the run to these profiles")
    parser.add_argument("--source", action="append", default=[], metavar="KEY=FILE", help="Analyze a local recording")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ffmpeg", help="FFmpeg binary or directory containing it")
    parser.add_argument("--no-browser-cookies", action="store_true", help="Disable the Chrome authentication retry")
    parser.add_argument("--search-only", action="store_true", help="Print matching metadata without downloading audio")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        sources = local_sources(args.source)
    except ValueError as error:
        parser.error(str(error))
    keys = args.profile or list(sources or SEARCHES)
    cookies = not args.no_browser_cookies
    if args.search_only:
        for key in keys:
            try:
                print(json.dumps({"profile": key, "matches": list(search(key, cookies))}))
            except subprocess.TimeoutExpired:
                LOGGER.warning("Search timed out for %s", key)
        return
    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if any(key not in sources for key in keys) and not ffmpeg:
        parser.error("YouTube extraction requires FFmpeg on PATH or --ffmpeg. For local recordings use --source.")
    manifest = build_manifest(keys, args.output, sources, ffmpeg=ffmpeg, browser_cookies=cookies)
    count = sum(len(clips) for states in manifest["profiles"].values() for clips in states.values())
    LOGGER.info("Saved %d manufacturer variations and %d shared clips to %s",
                count, len(manifest["events"]), args.output / "manifest.json")


if __name__ == "__main__":
    main()
