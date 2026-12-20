# LLM RPG DJ

Music that follows a tabletop RPG session. Hold a key while you narrate, and the
program transcribes what you said, decides what mood the scene calls for, and
crossfades to a matching track.

```
listen (microphone) -> interpret (Whisper) -> decide (LLM or keywords) -> play -> log
```

This is v0: one thin path through every stage, meant to be played with and grown.
[DECISIONS.md](DECISIONS.md) explains the choices so far.

## Set up

Needs Python 3.10 or newer.

Windows:

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Linux (Debian or Ubuntu package name; not tested yet):

```bash
sudo apt install libportaudio2
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

An NVIDIA card is used if it is there. `faster-whisper` also needs the cuBLAS and
cuDNN libraries, see
[its instructions](https://github.com/SYSTRAN/faster-whisper#gpu). Without them the
program falls back to the CPU and says so.

## Try it

Use `.venv/bin/python` on Linux. `--demo` plays generated test sounds, so you need no
music yet:

```powershell
.venv\Scripts\python dj.py --demo --language en
```

Hold SPACE, say "the goblins attack", and let go.

| Key | Does |
| --- | --- |
| SPACE (hold) | listen while you narrate |
| 1 to 8 | choose the mood yourself; this always wins |
| M | mute the music but not the ambience |
| A | step through the ambience sounds |
| ESC | quit |

Naming the language (`en`, `fi`) is optional but makes transcription faster.

## Your own music

Put MP3, OGG, FLAC or WAV files in one folder per mood, then run without `--demo`:

```
music/
  calm/  wonder/  mystery/  tension/  dread/  combat/  sorrow/  triumph/
  ambience/
```

## Who decides

| Option | What it uses |
| --- | --- |
| `--decider keywords` | mood words in Finnish and English; the default and the baseline |
| `--decider ollama:MODEL` | a local model served by [Ollama](https://ollama.com) |
| `--decider claude` | the Claude API, with `ANTHROPIC_API_KEY` set |

For a local model, install Ollama, then:

```powershell
ollama pull gemma4:12b
.venv\Scripts\python dj.py --demo --language fi --decider ollama:gemma4:12b
```

`gemma4:e4b` is faster and needs less graphics memory. Compare deciders on the written
test scenes with:

```powershell
.venv\Scripts\python eval\run.py keywords ollama:gemma4:12b
```

To add another, write one function in [deciders.py](deciders.py). To try a decider
without audio:

```powershell
.venv\Scripts\python dj.py --decider keywords --text "The crypt door creaks open"
```

## Logs

Each session writes `logs/<time>.jsonl` with every transcript, decision, delay and
manual override. The overrides show where the decider got it wrong. Logs stay out of
git because they hold what was said at the table.

## Tests

```powershell
.venv\Scripts\python -m pytest
```
