"""Decide what music fits a piece of narration.

A decider is any callable (transcript, current mood, intensity) -> Cue. To add
one, write it here and list it in DECIDERS; the rest of the program only sees
the Cue.
"""

import json
import re
import urllib.request
from typing import Callable, Literal

from pydantic import BaseModel

# Also the folder names in the music library and the number keys 1-8.
MOODS = {
    "calm": "safe, restful or everyday: camp, tavern, travel",
    "wonder": "awe and beauty: a vista, benign magic, a discovery",
    "mystery": "curiosity and investigation, something unexplained",
    "tension": "danger is near but has not struck: sneaking, a standoff",
    "dread": "horror, the uncanny, hopeless odds",
    "combat": "open violence or a chase",
    "sorrow": "grief, loss, regret, a tender farewell",
    "triumph": "victory, relief, a heroic moment",
}
Mood = Literal["calm", "wonder", "mystery", "tension", "dread", "combat", "sorrow", "triumph"]

TIMEOUT_S = 6.0  # a late cue is worse than keeping the current track


class Cue(BaseModel):
    reason: str
    action: Literal["keep", "change"]
    mood: Mood
    intensity: Literal[1, 2, 3]


Decider = Callable[[str, str | None, int], Cue]

SYSTEM_PROMPT = f"""You choose background music for a tabletop RPG session.

You get the current music and a transcript of what the game master just said. \
The transcript comes from speech recognition and may contain mistakes.

Moods:
{chr(10).join(f"- {mood}: {meaning}" for mood, meaning in MOODS.items())}

Intensity: 1 is subdued, 2 is moderate, 3 is full force.

Use "change" when the scene now calls for different music, or when the game \
master asks for music directly. Use "keep" when the current music still fits, \
or when the words say nothing about the scene (rules talk, table chatter); \
then repeat the current mood and intensity. Music that changes too often is \
distracting. Judge the scene as it is now, not what might happen later.

Give the reason in at most 12 words."""


def user_prompt(transcript: str, mood: str | None, intensity: int) -> str:
    now = f"{mood}, intensity {intensity}" if mood else "nothing is playing"
    return f"Current music: {now}\n\n<transcript>\n{transcript}\n</transcript>"


class KeywordDecider:
    """No model at all: the baseline that any LLM has to beat.

    English words match exactly. Finnish ones are stems ending in *, because
    the endings vary. Beware of short stems: "voit*" (win) is also "you can".
    """

    WORDS = {
        "calm": "calm rest camp campfire tavern inn peaceful quiet safe sleep "
        "rauhalli* lepo* lepä* levä* leiri* nuotio* taverna* majatalo* turvalli*",
        "wonder": "wonder wondrous beautiful magnificent awe shimmering vista "
        "ihmeelli* kauni* upea* hohta* lumoav* henkeäsalpaav*",
        "mystery": "mystery mysterious strange clue investigate riddle puzzle secret "
        "salaperäi* mysteeri* outo* oudo* johtolan* tutki* arvoitu* salaisuu*",
        "tension": "tension tense sneak sneaking careful footsteps ambush watching trap "
        "hiipi* hiivi* varovas* varovai* askel* väijy* jännit*",
        "dread": "dread horror terror undead crypt blood corpse scream nightmare "
        "kauhu* kammo* epäkuol* krypta* kirku* veri verta veren ruumi* painajai*",
        "combat": "combat fight battle attack attacks initiative charge chase sword "
        "taistel* hyökk* hyökä* aloite* miekka* miekan* ampu* ammu*",
        "sorrow": "sorrow sad grief mourn funeral tears farewell dying "
        "suru* suree* surev* itke* hautajai* hyväst* kyynel* menety*",
        "triumph": "triumph victory victorious win cheer hero heroes celebrate "
        "voitto* voiton* voitta* voitti* voitimme sankar* juhli* riemu*",
    }

    def __init__(self, model: str = ""):
        self.name = "keywords"
        self.patterns = {
            mood: re.compile("|".join(w.replace("*", r"\w*") for w in words.split()))
            for mood, words in self.WORDS.items()
        }

    def __call__(self, transcript: str, mood: str | None, intensity: int) -> Cue:
        spoken = re.findall(r"\w+", transcript.lower())
        hits = {m: [w for w in spoken if p.fullmatch(w)] for m, p in self.patterns.items()}
        best = max(hits, key=lambda m: len(hits[m]))
        if not hits[best]:
            reason = "no mood words heard"
            return Cue(reason=reason, action="keep", mood=mood or "calm", intensity=intensity)
        action = "keep" if best == mood else "change"
        reason = f"heard {', '.join(dict.fromkeys(hits[best]))}"
        return Cue(reason=reason, action=action, mood=best, intensity=intensity)


class ClaudeDecider:
    """Claude API. Needs ANTHROPIC_API_KEY or an `ant auth login` sign-in."""

    def __init__(self, model: str = ""):
        import anthropic

        self.model = model or "claude-haiku-5-5"
        self.name = f"claude:{self.model}"
        self.client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)

    def __call__(self, transcript: str, mood: str | None, intensity: int) -> Cue:
        response = self.client.messages.parse(
            model=self.model,
            max_tokens=300,
            thinking={"type": "disabled"},  # speed; some larger models reject this
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt(transcript, mood, intensity)}],
            output_format=Cue,
        )
        if response.parsed_output is None:
            raise RuntimeError(f"no usable answer (stop reason: {response.stop_reason})")
        return response.parsed_output


class OllamaDecider:
    """A local model served by Ollama, held to the Cue schema."""

    def __init__(self, model: str = "", url: str = "http://127.0.0.1:11434"):
        if not model:
            raise ValueError("name a model you have pulled, such as ollama:MODEL")
        self.model, self.url = model, url
        self.name = f"ollama:{model}"
        # One practice cue loads the model and lets Ollama cache the instructions.
        # Without it, the first real cue can be slow enough to time out.
        self._ask("Hello.", None, 2, timeout=120)

    def _post(self, path: str, body: dict, timeout: float) -> dict:
        body = {"model": self.model, "stream": False, "keep_alive": "1h"} | body
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def __call__(self, transcript: str, mood: str | None, intensity: int) -> Cue:
        return self._ask(transcript, mood, intensity, TIMEOUT_S)

    def _ask(self, transcript: str, mood: str | None, intensity: int, timeout: float) -> Cue:
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(transcript, mood, intensity)},
            ],
            "think": False,  # reasoning models would take too long
            "format": Cue.model_json_schema(),
            "options": {"temperature": 0},
        }
        answer = self._post("/api/chat", body, timeout)
        return Cue.model_validate_json(answer["message"]["content"])


DECIDERS = {"keywords": KeywordDecider, "claude": ClaudeDecider, "ollama": OllamaDecider}


def make_decider(spec: str) -> Decider:
    """'keywords', 'claude', 'claude:MODEL' or 'ollama:MODEL'."""
    kind, _, model = spec.partition(":")
    if kind not in DECIDERS:
        raise ValueError(f"unknown decider {kind!r}, choose from: {', '.join(DECIDERS)}")
    return DECIDERS[kind](model)
