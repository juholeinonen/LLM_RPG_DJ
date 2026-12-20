# Decisions

Why the project is the way it is. Git shows what changed; this file records the
reasons and the options turned down. Newest last. When a decision is reversed,
add a new entry and mark the old one "Replaced by N".

## 1. Start with a tracer bullet (2026-12-20)

Build one thin path through every stage first: listen, interpret, decide, play,
log. It is code to keep and grow, not a throwaway prototype. Queues, services and
containers wait until a specific problem calls for them.

## 2. Local music files, not Spotify (2026-12-20)

The original idea was to pick songs on Spotify. Its
[Developer Terms](https://developer.spotify.com/terms) (IV.2.1a) forbid ingesting
Spotify content, which includes metadata and playlists, into an AI model. The
[Developer Policy](https://developer.spotify.com/policy) effective 7 January 2027
also forbids controlling Spotify by voice or through an AI agent.

Local files also allow crossfades and separate ambience. The cost is that the
game master has to collect and sort the music.

## 3. The folder is the tag (2026-12-20)

A track's mood is the folder it is in: `music/combat/`, `music/calm/` and so on,
with eight moods. No database or metadata format yet. Replace this when a track
needs more than one tag.

## 4. Hold a key to talk (2026-12-20)

Always-on listening means noisy audio, constant cost and deciding when to
re-read the scene. Holding a key while narrating avoids all three. The first
setting is a two-player game where the game master runs the program.

The microphone stream stays open, because opening it on each press would cut off
the first word. Sound is discarded unless the key is held.

## 5. Number keys override, and overrides are data (2026-12-20)

Eight mood keys are faster and more reliable than *saying* a mood, so speech has
to earn its place by using narration that happens anyway. The keys stay as the
fallback, always win over a decision in progress, and are logged with the cue
they correct. That gives expert labels from ordinary play.

Known gap: no override does not prove that the cue was right.

## 6. The decider is replaceable (2026-12-20)

API or local model is still open, so a decider is just a function from
(transcript, current mood, intensity) to a `Cue`. There are three: Claude, Ollama
for local models, and keyword matching. Keywords are the default because they need
no setup, and they are the baseline that a model has to beat.

## 7. When in doubt, keep the music (2026-12-20)

Errors, timeouts (6 s) and silence leave the current track playing. There is no
retry: a late cue is worse than no change.

## 8. Whisper runs locally (2026-12-20)

Table talk stays on the machine, and speech recognition costs nothing per hour.
`faster-whisper` uses the GPU on the NVIDIA laptop and the CPU on the development
PC, whose AMD card it does not support. With the Claude decider, the transcript
text does leave the machine.

## 9. A small pygame window (2026-12-20)

Holding a key needs key-release events, which terminals generally do not give.
Global hotkeys depend on the Linux desktop (X11 or Wayland). pygame provides keys,
playback and crossfades on both systems.

Known limit: the window must have focus to receive keys.

## 10. Logs hold transcripts but not audio (2026-12-20)

`logs/*.jsonl` records every transcript, decision, delay and override. It is
excluded from git because it contains private conversation. Without audio, speech
recognition errors cannot be measured later; revisit if that matters.

## 11. Finnish first (2026-12-20)

About 90% of the games are in Finnish, some around an open table with several
people. The English ones are remote, with a headset. So Finnish at a table is the
case to judge the program by, and the easy English case must not hide its problems.

The keyword baseline now knows Finnish word stems. The speech model is still open:
[whisper-large-finnish-v3-ct2](https://huggingface.co/Finnish-NLP/whisper-large-finnish-v3-ct2)
is built for faster-whisper, so `--whisper` should load it (not tried yet). Its authors
report about 8% word error rate on read
speech. Table talk will be harder, so compare on our own sessions before choosing.

## 12. Later: a lens per game (idea, 2026-12-20)

The same scene calls for different music in different games: an empty house is calm
in one and mystery in Call of Cthulhu. A lens would not block any mood, only tilt
unclear cases. The simplest form is a sentence or two per game added to the model's
prompt.

Not built yet. It needs a real model to act on it, and the override log should show
first whether the choices really lean the wrong way per game. To make that visible,
the log will need to record which game was played.

## 13. A local model is good enough to start with (2026-12-20)

`eval/scenes.jsonl` has 30 written scenes, 26 of them in Finnish, with the cue a
game master would accept. Results on the development PC (RX 6800 XT, Vulkan):

| Decider | Right | Median delay |
| --- | --- | --- |
| keywords | 9/30 | 0 s |
| gemma4:e4b | 25/30 | 0.6 s |
| qwen3.5:9b | 27/30 | 1.0 s |
| gemma4:12b | 27/30 | 1.2 s |

Start with `gemma4:12b`, or `gemma4:e4b` where graphics memory is short, since
Whisper shares it on the laptop. The set is too small to rank the three models, but
the gap to keywords is clear. This also keeps the table talk on the machine.

Limits: the scenes and the accepted answers were written by an AI, not yet checked by
a game master, and they are clean text rather than real transcripts. All three models
missed a quiet death scene and an old man remembering a battle. Replace these scenes
with real ones from the logs as they come in.
