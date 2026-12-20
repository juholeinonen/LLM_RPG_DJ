"""LLM RPG DJ, v0: hold SPACE while you narrate, and the music follows the scene.

listen (microphone) -> interpret (Whisper) -> decide (deciders.py) -> play -> log

The reasons behind the choices in here are in DECISIONS.md.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame

from deciders import MOODS, make_decider

SAMPLE_RATE = 16_000  # what Whisper expects
MIN_CLIP_S = 0.4  # anything shorter is an accidental tap
FADE_MS = 2500
DUCKED = 0.25  # music level while the microphone is open
VOLUME = {1: 0.4, 2: 0.7, 3: 1.0}  # by intensity
AUDIO_FILES = {".mp3", ".ogg", ".flac", ".wav"}


# --- interpret ---------------------------------------------------------------


class Transcriber:
    def __init__(self, model: str | None = None, language: str | None = None):
        import ctranslate2

        self.language = language
        if ctranslate2.get_cuda_device_count() > 0:
            try:
                self._load(model or "large-v3-turbo", "cuda", "float16")
                return
            except (RuntimeError, ValueError) as error:  # e.g. CUDA libraries missing
                print(f"GPU speech recognition failed, using the CPU: {error}", file=sys.stderr)
        self._load(model or "small", "cpu", "int8")

    def _load(self, model: str, device: str, compute_type: str) -> None:
        from faster_whisper import WhisperModel

        self.name = f"{model} on {device}"
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        # Missing CUDA libraries only show up on first use, so use it now.
        segments, _ = self.model.transcribe(np.zeros(SAMPLE_RATE, np.float32), language="en")
        list(segments)

    def __call__(self, audio: np.ndarray) -> str:
        # The voice filter stops Whisper inventing words for silence and noise.
        segments, _ = self.model.transcribe(audio, language=self.language, vad_filter=True)
        return " ".join(segment.text.strip() for segment in segments).strip()


# --- listen ------------------------------------------------------------------


class Recorder:
    """Keeps the microphone open but stores sound only while recording.

    Opening it on each key press would cut off the first word.
    """

    def __init__(self):
        import sounddevice

        self.recording = False
        self.blocks: list[np.ndarray] = []
        self.stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=self._on_audio
        )
        self.stream.start()

    def _on_audio(self, block, frames, time_info, status):
        if self.recording:
            self.blocks.append(block[:, 0].copy())

    def start(self) -> None:
        self.blocks = []
        self.recording = True

    def stop(self) -> np.ndarray:
        self.recording = False
        return np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)


# --- play --------------------------------------------------------------------


def find_tracks(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_FILES)


def pick_track(tracks: list[Path], last: Path | None) -> Path | None:
    """A random track, but not the same one twice in a row if there is a choice."""
    return random.choice([t for t in tracks if t != last] or tracks) if tracks else None


class Player:
    """Crossfades music on two channels and loops ambience on a third."""

    def __init__(self, library: Path):
        pygame.mixer.set_reserved(3)
        self.library = library
        self.channels = [pygame.mixer.Channel(0), pygame.mixer.Channel(1)]
        self.ambience_channel = pygame.mixer.Channel(2)
        self.active = 0
        self.mood: str | None = None
        self.intensity = 2
        self.track: Path | None = None
        self.ambience: Path | None = None
        self.muted = False
        self.ducked = False
        # Decoding a whole track takes a moment, so it must not block the window.
        self.loader = ThreadPoolExecutor(max_workers=1)
        self.loading = None
        self.problem = ""

    def play(self, mood: str, intensity: int) -> None:
        self.mood, self.intensity, self.problem = mood, intensity, ""
        track = pick_track(find_tracks(self.library / mood), self.track)
        if track is None:
            self.problem = f"no music files in {self.library / mood}"
            self.track = self.loading = None
            for channel in self.channels:
                channel.fadeout(FADE_MS)
            return
        self.track = track
        self.loading = self.loader.submit(pygame.mixer.Sound, str(track))

    def set_intensity(self, intensity: int) -> None:
        self.intensity = intensity

    def next_ambience(self) -> None:
        """Step through the ambience files, then off."""
        options = [*find_tracks(self.library / "ambience"), None]
        here = options.index(self.ambience) if self.ambience in options else -1
        self.ambience = options[(here + 1) % len(options)]
        if self.ambience is None:
            self.ambience_channel.fadeout(FADE_MS)
        else:
            sound = pygame.mixer.Sound(str(self.ambience))
            self.ambience_channel.play(sound, loops=-1, fade_ms=FADE_MS)

    def tick(self) -> None:
        if self.loading and self.loading.done():
            finished, self.loading = self.loading, None
            try:
                sound = finished.result()
            except pygame.error as error:
                self.problem, self.track, self.mood = f"cannot play file: {error}", None, None
            else:
                self.channels[self.active].fadeout(FADE_MS)
                self.active = 1 - self.active
                self.channels[self.active].play(sound, fade_ms=FADE_MS)
        elif self.track and not self.loading and not self.channels[self.active].get_busy():
            self.play(self.mood, self.intensity)  # the track ended: next one, same mood

        level = 0.0 if self.muted else VOLUME[self.intensity] * (DUCKED if self.ducked else 1)
        for channel in self.channels:
            self._set_level(channel, level)
        self._set_level(self.ambience_channel, 0.5 * (DUCKED if self.ducked else 1))

    @staticmethod
    def _set_level(channel: pygame.mixer.Channel, level: float) -> None:
        # On the sound, not the channel: fades own the channel volume.
        if sound := channel.get_sound():
            sound.set_volume(level)


# --- log ---------------------------------------------------------------------


class Log:
    """One JSON object per line. This is the evaluation data, not debug output."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"

    def write(self, event: str, **fields) -> None:
        entry = {"time": datetime.now().isoformat(timespec="milliseconds"), "event": event}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry | fields, ensure_ascii=False) + "\n")


# --- the app -----------------------------------------------------------------


class App:
    def __init__(self, recorder, transcribe, decide, player: Player, log: Log):
        self.recorder = recorder
        self.transcribe = transcribe
        self.decide = decide
        self.player = player
        self.log = log
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.jobs: list = []
        self.overrides = 0  # how many so far; tells us if one happened mid-decision
        self.cue_id = 0
        self.last_cue: dict | None = None
        self.held = False
        self.transcript = ""
        self.message = ""

    def press_talk(self) -> None:
        self.held = self.player.ducked = True
        self.overrides_at_start = self.overrides
        self.recorder.start()

    def release_talk(self) -> None:
        if not self.held:
            return
        self.held = self.player.ducked = False
        audio = self.recorder.stop()
        if len(audio) < MIN_CLIP_S * SAMPLE_RATE:
            self.message = "Too short: hold SPACE while you talk"
            return
        self.cue_id += 1
        released = time.perf_counter()
        job = self.worker.submit(self._interpret, audio)
        self.jobs.append((job, self.cue_id, self.overrides_at_start, released))

    def _interpret(self, audio: np.ndarray) -> dict:
        """Runs in the worker thread. Never raises: a failure keeps the music."""
        result = {"audio_s": round(len(audio) / SAMPLE_RATE, 2), "transcript": ""}
        before = {"mood": self.player.mood, "intensity": self.player.intensity}
        result["before"] = before
        try:
            start = time.perf_counter()
            result["transcript"] = self.transcribe(audio)
            result["transcribe_s"] = round(time.perf_counter() - start, 3)
            if result["transcript"]:
                start = time.perf_counter()
                cue = self.decide(result["transcript"], before["mood"], before["intensity"])
                result["decide_s"] = round(time.perf_counter() - start, 3)
                result["cue"] = cue.model_dump()
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
        return result

    def override(self, mood: str) -> None:
        self.overrides += 1
        self.log.write(
            "override", mood=mood, before=self.player.mood, last_cue=self.last_cue
        )
        self.message = f"You chose {mood}"
        self.player.play(mood, self.player.intensity)

    def toggle_mute(self) -> None:
        self.player.muted = not self.player.muted
        self.log.write("mute", muted=self.player.muted)

    def next_ambience(self) -> None:
        self.player.next_ambience()
        name = self.player.ambience.name if self.player.ambience else None
        self.log.write("ambience", track=name)

    def tick(self) -> None:
        while self.jobs and self.jobs[0][0].done():
            job, cue_id, overrides_at_start, released = self.jobs.pop(0)
            self._apply(job.result(), cue_id, overrides_at_start, released)
        self.player.tick()

    def _apply(self, result: dict, cue_id: int, overrides_at_start: int, released: float) -> None:
        self.transcript = result["transcript"]
        cue = result.get("cue")
        if "error" in result:
            outcome, self.message = "error", f"Kept the music. {result['error']}"
        elif cue is None:
            outcome, self.message = "no speech", "Heard no speech"
        elif self.overrides != overrides_at_start:
            # The GM pressed a mood key while we were thinking: the GM wins.
            outcome, self.message = "superseded", f"Your choice stands over {cue['mood']}"
        elif cue["action"] == "keep":
            outcome, self.message = "kept", f"Keep: {cue['reason']}"
        else:
            outcome, self.message = "changed", f"{cue['mood']} {cue['intensity']}: {cue['reason']}"
            if cue["mood"] == self.player.mood:
                self.player.set_intensity(cue["intensity"])  # same mood: only the level
            else:
                self.player.play(cue["mood"], cue["intensity"])
        total = round(time.perf_counter() - released, 3)
        self.log.write("cue", id=cue_id, outcome=outcome, total_s=total, **result)
        if outcome in ("kept", "changed"):
            self.last_cue = {"id": cue_id, **cue}
        if "decide_s" in result:
            self.message += f"  ({total:.1f} s)"

    @property
    def status(self) -> str:
        if self.held:
            return "LISTENING"
        return "THINKING" if self.jobs else "READY"


# --- the window --------------------------------------------------------------


def wrap(text: str, font, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if font.size(longer)[0] <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def draw(screen, fonts, app: App, footer: str) -> None:
    big, normal = fonts
    white, grey, amber = (235, 235, 235), (150, 150, 160), (255, 190, 90)
    screen.fill((24, 24, 30))
    player, width = app.player, screen.get_width() - 48
    y = 24

    def line(text: str, font=normal, colour=white, gap: int = 6) -> None:
        nonlocal y
        for part in wrap(text, font, width):
            screen.blit(font.render(part, True, colour), (24, y))
            y += font.get_linesize()
        y += gap

    line(app.status, big, amber if app.status != "READY" else white)
    mood = f"{player.mood}, intensity {player.intensity}" if player.mood else "no music yet"
    line(f"Music: {mood}{' (muted)' if player.muted else ''}")
    line(f"Track: {player.track.name if player.track else '-'}", colour=grey)
    line(f"Ambience: {player.ambience.name if player.ambience else 'off'}", colour=grey, gap=18)
    line(f"Heard: {app.transcript or '-'}")
    line(player.problem or app.message or "-", colour=amber, gap=18)
    line("SPACE hold to talk  |  M mute music  |  A ambience  |  ESC quit", colour=grey)
    line("  |  ".join(f"{i} {mood}" for i, mood in enumerate(MOODS, 1)), colour=grey)
    line(footer, colour=grey)
    pygame.display.flip()


def handle(event, app: App) -> bool:
    """Returns False when it is time to quit."""
    if event.type == pygame.QUIT:
        return False
    if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_ESCAPE:
            return False
        if event.key == pygame.K_SPACE:
            app.press_talk()
        elif event.key == pygame.K_m:
            app.toggle_mute()
        elif event.key == pygame.K_a:
            app.next_ambience()
        elif pygame.K_1 <= event.key <= pygame.K_8:
            app.override(list(MOODS)[event.key - pygame.K_1])
    elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
        app.release_talk()
    elif event.type == pygame.WINDOWFOCUSLOST:
        app.release_talk()  # we would never see the key come up
    return True


def make_demo_library(folder: Path) -> None:
    """Plain synthetic chords, so the whole loop can be heard without any music."""
    chords = {
        "calm": (220, 277, 330), "wonder": (262, 330, 494), "mystery": (220, 262, 311),
        "tension": (147, 156, 220), "dread": (55, 58, 82), "combat": (110, 165, 220),
        "sorrow": (175, 208, 262), "triumph": (262, 330, 392), "ambience": (),
    }  # fmt: skip
    import wave

    rate, seconds = 22_050, 20
    t = np.arange(rate * seconds) / rate
    for name, notes in chords.items():
        sound = sum((np.sin(2 * np.pi * note * t) for note in notes), np.zeros_like(t))
        if name == "ambience":
            sound = np.convolve(np.random.default_rng(0).normal(size=t.size), np.ones(40), "same")
        if name in ("combat", "tension"):
            sound = sound * (0.55 + 0.45 * np.sign(np.sin(2 * np.pi * (4 if name == "combat" else 1) * t)))
        samples = (sound / np.abs(sound).max() * 0.3 * 32767).astype("<i2")
        (folder / name).mkdir(parents=True, exist_ok=True)
        with wave.open(str(folder / name / f"demo_{name}.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(samples.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Music that follows your RPG session.")
    parser.add_argument("--library", type=Path, default=Path("music"), help="folder with one subfolder per mood")
    parser.add_argument("--demo", action="store_true", help="use generated test sounds instead of a library")
    parser.add_argument("--whisper", help="speech model (default: large-v3-turbo on a GPU, small on a CPU)")
    parser.add_argument("--language", help="spoken language, such as en or fi (default: detect it)")
    parser.add_argument(
        "--decider",
        default="keywords",
        help="keywords (default, no model), claude, claude:MODEL or ollama:MODEL",
    )
    parser.add_argument("--text", help="print the decision for this narration and exit (no audio)")
    args = parser.parse_args()

    try:
        decide = make_decider(args.decider)
    except (ValueError, OSError) as error:
        parser.error(f"--decider {args.decider}: {error}")
    if args.text:
        print(decide(args.text, None, 2).model_dump_json(indent=2))
        return
    if args.demo:
        args.library = Path("demo_music")
        make_demo_library(args.library)

    print("Loading the speech model (the first run downloads it)...")
    transcribe = Transcriber(args.whisper, args.language)
    pygame.mixer.init()
    pygame.init()
    pygame.display.set_caption("LLM RPG DJ")
    screen = pygame.display.set_mode((860, 460))
    fonts = pygame.font.Font(None, 56), pygame.font.Font(None, 27)
    app = App(Recorder(), transcribe, decide, Player(args.library), Log(Path("logs")))
    app.log.write("start", speech=transcribe.name, decider=decide.name, library=str(args.library))
    print(f"Logging to {app.log.path}")

    clock = pygame.time.Clock()
    while all([handle(event, app) for event in pygame.event.get()]):
        app.tick()
        draw(screen, fonts, app, f"Speech: {transcribe.name}  |  Decider: {decide.name}")
        clock.tick(30)
    app.log.write("stop")
    pygame.quit()


if __name__ == "__main__":
    main()
