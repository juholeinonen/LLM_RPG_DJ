"""The rules that matter at the table, tested without a microphone, GPU or API."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame
import pytest

import deciders
import dj


class FakeRecorder:
    seconds = 2.0

    def start(self):
        pass

    def stop(self):
        return np.zeros(int(self.seconds * dj.SAMPLE_RATE), np.float32)


def cue(mood, action="change", intensity=2):
    return deciders.Cue(reason="test", action=action, mood=mood, intensity=intensity)


@pytest.fixture(scope="session")
def library(tmp_path_factory):
    folder = tmp_path_factory.mktemp("music")
    dj.make_demo_library(folder)
    return folder


@pytest.fixture
def make_app(library, tmp_path):
    pygame.mixer.init()

    def make(decide, transcribe=lambda audio: "some narration"):
        return dj.App(FakeRecorder(), transcribe, decide, dj.Player(library), dj.Log(tmp_path))

    yield make
    pygame.mixer.quit()


def key(app, kind, code):
    assert dj.handle(pygame.event.Event(kind, key=code), app)


def talk(app):
    key(app, pygame.KEYDOWN, pygame.K_SPACE)
    key(app, pygame.KEYUP, pygame.K_SPACE)


def settle(app):
    deadline = time.monotonic() + 5
    while (app.jobs or app.player.loading) and time.monotonic() < deadline:
        app.tick()
        time.sleep(0.01)
    assert not app.jobs and not app.player.loading


def events(app, kind):
    entries = [json.loads(line) for line in app.log.path.read_text("utf-8").splitlines()]
    return [entry for entry in entries if entry["event"] == kind]


def test_narration_changes_the_music(make_app):
    app = make_app(lambda *_: cue("combat", intensity=3))
    talk(app)
    settle(app)
    assert (app.player.mood, app.player.intensity) == ("combat", 3)
    assert app.player.channels[app.player.active].get_busy()
    assert events(app, "cue")[0]["outcome"] == "changed"


def test_keep_leaves_the_track_alone(make_app):
    app = make_app(lambda *_: cue("dread", action="keep"))
    app.override("calm")
    settle(app)
    channel = app.player.active
    talk(app)
    settle(app)
    assert app.player.mood == "calm" and app.player.active == channel


def test_same_mood_changes_level_without_restarting(make_app):
    app = make_app(lambda *_: cue("calm", intensity=1))
    app.override("calm")
    settle(app)
    channel = app.player.active
    talk(app)
    settle(app)
    assert app.player.intensity == 1 and app.player.active == channel


def test_override_beats_a_decision_still_in_progress(make_app):
    gate = threading.Event()
    app = make_app(lambda *_: gate.wait(5) and cue("combat"))
    talk(app)
    key(app, pygame.KEYDOWN, pygame.K_7)
    gate.set()
    settle(app)
    assert app.player.mood == "sorrow"
    assert events(app, "cue")[0]["outcome"] == "superseded"


def test_override_logs_the_cue_it_corrects(make_app):
    app = make_app(lambda *_: cue("combat"))
    talk(app)
    settle(app)
    key(app, pygame.KEYDOWN, pygame.K_4)
    logged = events(app, "override")[0]
    assert logged["mood"] == "tension" and logged["last_cue"]["mood"] == "combat"


def test_failed_decision_keeps_the_music(make_app):
    def fail(*_):
        raise TimeoutError("no network")

    app = make_app(fail)
    app.override("calm")
    talk(app)
    settle(app)
    assert app.player.mood == "calm"
    assert "no network" in events(app, "cue")[0]["error"]


def test_silence_never_reaches_the_llm(make_app):
    app = make_app(lambda *_: pytest.fail("called the LLM"), transcribe=lambda audio: "")
    talk(app)
    settle(app)
    assert events(app, "cue")[0]["outcome"] == "no speech"


def test_muting_music_leaves_ambience_audible(make_app):
    app = make_app(None)
    app.override("calm")
    app.next_ambience()
    app.toggle_mute()
    settle(app)
    assert app.player.channels[app.player.active].get_sound().get_volume() == 0
    assert app.player.ambience_channel.get_sound().get_volume() > 0


def test_empty_mood_folder_is_reported(make_app, tmp_path):
    app = make_app(None)
    app.player.library = tmp_path / "missing"
    app.override("calm")
    app.tick()
    assert "no music files" in app.player.problem


def test_tracks_do_not_repeat_back_to_back(tmp_path):
    tracks = [tmp_path / "a.ogg", tmp_path / "b.ogg"]
    assert all(dj.pick_track(tracks, tracks[0]) == tracks[1] for _ in range(20))
    assert dj.pick_track(tracks[:1], tracks[0]) == tracks[0]


def test_mood_names_agree_everywhere():
    moods = tuple(deciders.MOODS)
    assert deciders.Mood.__args__ == moods == tuple(deciders.KeywordDecider.WORDS)


def test_keyword_baseline():
    decide = deciders.make_decider("keywords")
    assert decide("Roll initiative, the goblins attack!", "calm", 2).mood == "combat"
    assert decide("You keep fighting in battle", "combat", 3).action == "keep"
    unrelated = decide("What is your armour class?", "dread", 1)
    assert (unrelated.action, unrelated.mood, unrelated.intensity) == ("keep", "dread", 1)


@pytest.mark.parametrize(
    "narration, mood",
    [
        ("Örkit hyökkäävät pusikosta, heittäkää aloitetta!", "combat"),
        ("Miekkasi osuu ja taistelu jatkuu", "combat"),
        ("Hiivitte varovasti käytävää pitkin", "tension"),
        ("Istutte nuotiolla ja lepäätte", "calm"),
        ("Löydätte oudon johtolangan", "mystery"),
        ("Kryptasta kuuluu kammottava ääni", "dread"),
        ("Hän itkee hautajaisissa", "sorrow"),
        ("Te voititte, kylä juhlii sankareitaan", "triumph"),
    ],
)
def test_keyword_baseline_in_finnish(narration, mood):
    cue = deciders.make_decider("keywords")(narration, None, 2)
    assert (cue.action, cue.mood) == ("change", mood)


def test_finnish_you_can_is_not_a_victory():
    decide = deciders.make_decider("keywords")
    assert decide("Voit heittää noppaa, tai voitte odottaa", "calm", 2).action == "keep"


@pytest.fixture
def model_server():
    """Stands in for both model APIs and records what it was sent."""
    answer = cue("dread", intensity=3).model_dump_json()
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body))
            reply = {
                "message": {"content": answer},  # Ollama
                "id": "msg_test", "type": "message", "role": "assistant",  # Claude
                "model": body["model"], "stop_reason": "end_turn", "stop_sequence": None,
                "content": [{"type": "text", "text": answer}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }  # fmt: skip
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()


def test_ollama_decider(model_server):
    url, received = model_server
    decide = deciders.OllamaDecider("some-model", url)
    assert decide("The crypt door opens", "calm", 1).mood == "dread"
    path, body = received[-1]
    assert path == "/api/chat" and "The crypt door opens" in body["messages"][1]["content"]
    assert body["format"]["properties"]["intensity"]["enum"] == [1, 2, 3]


def test_claude_decider(model_server, monkeypatch):
    url, received = model_server
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    assert deciders.make_decider("claude")("The crypt door opens", "calm", 1).intensity == 3
    path, body = received[-1]
    assert path.startswith("/v1/messages") and body["output_config"]["format"]["type"] == "json_schema"
