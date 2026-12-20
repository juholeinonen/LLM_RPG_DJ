"""Compare deciders on written scenes: python eval/run.py keywords ollama:MODEL

Each scene lists the cues a game master would accept. "keep" also covers a
decider that asks for the mood already playing, because the listener hears no
difference.
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deciders import make_decider


def outcome(cue, before: str) -> str:
    return "keep" if cue.action == "keep" or cue.mood == before else cue.mood


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(__file__).with_name("scenes.jsonl")
    scenes = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    for spec in sys.argv[1:] or ["keywords"]:
        decide = make_decider(spec)
        misses, delays = [], []
        groups = {"change": [0, 0], "keep": [0, 0]}
        for scene in scenes:
            start = time.perf_counter()
            try:
                cue = decide(scene["text"], scene["before"], 2)
                got, reason = outcome(cue, scene["before"]), cue.reason
            except Exception as error:
                got, reason = "error", f"{type(error).__name__}: {error}"
            delays.append(time.perf_counter() - start)
            group = groups["keep" if scene["accept"] == ["keep"] else "change"]
            group[1] += 1
            if got in scene["accept"]:
                group[0] += 1
            else:
                misses.append(f"  {scene['id']}: wanted {'/'.join(scene['accept'])}, got {got} ({reason})")
        right = groups["change"][0] + groups["keep"][0]
        print(
            f"{decide.name}: {right}/{len(scenes)} right"
            f" (change {groups['change'][0]}/{groups['change'][1]},"
            f" keep {groups['keep'][0]}/{groups['keep'][1]}),"
            f" median {statistics.median(delays):.2f} s, slowest {max(delays):.2f} s"
        )
        print("\n".join(misses))


if __name__ == "__main__":
    main()
