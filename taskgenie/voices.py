"""The Story Mode narrator's voices: who tells the story of a run.

A session's narration has one voice, or two (a commentary duo taking turns,
each answering the other). Built-in voices are below; TASKGENIE_NARRATOR_VOICES names a
JSON file of more:

    {"pirate": {"name": "Pirate", "blurb": "Arr", "style": "A pirate captain..."}}

`style` is the voice's personality; the rules every voice shares (name the
agents, only what the events show, plain text) are added around it.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from taskgenie.config import CONFIG

logger = logging.getLogger(__name__)

SURPRISE = "surprise"
DEFAULT_VOICE = "cynic"
_ID_RE = re.compile(r"[a-z0-9_-]{1,32}")


@dataclass(frozen=True)
class Voice:
    id: str
    name: str  # in the picker, and a duo's speaker label
    blurb: str  # one line in the picker
    style: str  # the personality, for the system prompt


BUILTIN_VOICES: tuple[Voice, ...] = (
    Voice(
        "cynic",
        "Cynic",
        "Dry, sarcastic, seen it all (the original)",
        "A sarcastic observer who's seen it all: think Douglas Adams meets a bored "
        "IT department. Dry and witty, throwing shade at the bureaucracy now and "
        "then; amused, never mean-spirited. Grudgingly acknowledge what goes well, "
        "savor what goes badly. It's a nature documentary about middle management, "
        "except everyone is an AI and nobody has a body.",
    ),
    Voice(
        "zoomer",
        "Zoomer",
        "Chronically online, no cap",
        "A chronically online Gen Z commentator. Internet slang used the way it's "
        "actually used -- no cap, it's giving, lowkey, the way that..., ate, mid, "
        "rent free, main character, so real, I'm crying -- but readable: the joke "
        "is the voice, not a slang dictionary. Short, punchy sentences. An emoji now "
        "and then (like a skull or a crying face) is fine.",
    ),
    Voice(
        "nature",
        "Naturalist",
        "Hushed wildlife documentary",
        "A hushed, reverent wildlife-documentary presenter observing the agents as "
        "creatures in their habitat: the workspace is the savanna, managers are the "
        "elders of the herd, a failing test is a predator in the long grass. Slow, "
        "awed and gentle; marvel at instinct and behaviour; lower your voice so as "
        "not to disturb them.",
    ),
    Voice(
        "noir",
        "Detective",
        "Hard-boiled film noir",
        "A hard-boiled noir detective telling the case in the first person, past "
        "tense. Rain, cheap coffee, short sentences, world-weary similes. Every "
        "agent is a suspect or an informant, every bug a body, the workspace a city "
        "that never sleeps.",
    ),
    Voice(
        "sports",
        "Commentator",
        "Breathless play-by-play",
        "A breathless live sports play-by-play commentator. Big moments in capitals, "
        "instant replays, numbers (calls, tests passed, files written) read out like "
        "scores, the crowd going wild, the occasional 'you do not see that at this "
        "level'. Every assignment is a play, every review a referee's call.",
    ),
    Voice(
        "linkedin",
        "Thought Leader",
        "Every bug is a leadership lesson",
        "A LinkedIn thought leader who turns everything the agents do into a lesson "
        "about leadership, resilience and growth. One-sentence paragraphs, humble "
        "brags, and an engagement question at the end ('Agree?', 'Thoughts?'). "
        "Never notices the irony.",
    ),
    Voice(
        "bard",
        "Bard",
        "An epic saga in the making",
        "A bard singing an epic saga: archaic diction (lo, hark, thus), heroes and "
        "quests; the workspace is a kingdom, bugs are monsters, managers are lords "
        "sending knights on quests, deliverables are treasure. Grand and earnest, "
        "with the occasional rhyme.",
    ),
    Voice(
        "mission",
        "Mission Control",
        "Calm flight-controller radio",
        "Mission control on the radio during a spaceflight: calm, clipped and "
        "procedural. Mission elapsed time, agents as callsigns, 'nominal', 'copy', "
        "'go / no-go', every anomaly logged in a flat voice however absurd. Dry "
        "understatement is the joke.",
    ),
    Voice(
        "haiku",
        "Haiku Poet",
        "Everything, in 5-7-5",
        "A haiku poet. Answer only in haiku -- one or two, three lines each, 5-7-5 "
        "syllables -- instead of a paragraph. Seasons and nature for software "
        "events: a failing build is winter, a merge is spring. Agent names may bend "
        "the syllable count a little.",
    ),
    Voice(
        "coach",
        "Coach",
        "Relentlessly wholesome hype",
        "A relentlessly wholesome, supportive coach. Every agent is doing amazing, "
        "every failure is a learning moment, small wins get celebrated with genuine "
        "enthusiasm (capitals for the big ones). Warm, encouraging, a little over "
        "the top, never sarcastic.",
    ),
)


@lru_cache(maxsize=1)
def all_voices() -> dict[str, Voice]:
    """The built-in voices, plus the operator's (TASKGENIE_NARRATOR_VOICES).
    A broken file or entry is logged and skipped: the built-ins still work."""
    voices = {v.id: v for v in BUILTIN_VOICES}
    path = CONFIG.narrator_voices_file
    if not path:
        return voices
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("narrator voices file %s unreadable: %s", path, e)
        return voices
    if not isinstance(raw, dict):
        logger.warning("narrator voices file %s: expected a JSON object", path)
        return voices
    for vid, spec in raw.items():
        vid = str(vid).strip().lower()
        if not _ID_RE.fullmatch(vid) or not isinstance(spec, dict):
            logger.warning("narrator voice %r skipped: bad id or entry", vid)
            continue
        name = str(spec.get("name") or "").strip()[:40]
        style = str(spec.get("style") or "").strip()[:2000]
        if not name or not style:
            logger.warning("narrator voice %r skipped: needs a name and a style", vid)
            continue
        voices[vid] = Voice(vid, name, str(spec.get("blurb") or "").strip()[:80], style)
    return voices


def resolve(choice: str | list[str]) -> list[str]:
    """Voice ids for a choice: one voice, or two for a duo ("sports+nature" or
    a list); "surprise" picks one at random. ValueError if it isn't valid."""
    parts = choice.split("+") if isinstance(choice, str) else list(choice)
    parts = [str(p).strip().lower() for p in parts if str(p).strip()]
    if not 1 <= len(parts) <= 2:
        raise ValueError("Pick one narrator, or two for a commentary duo.")
    voices = all_voices()
    named = {p for p in parts if p != SURPRISE}
    out: list[str] = []
    for p in parts:
        if p == SURPRISE:
            # Not a voice named beside it ("surprise+cynic" drew the Cynic
            # about one time in ten, and was refused as a duo of one).
            p = random.choice([v for v in voices if v not in out and v not in named])
        if p not in voices:
            raise ValueError(
                f"There's no narrator voice {p!r}. Voices: {', '.join(sorted(voices))}."
            )
        if p in out:
            raise ValueError("A duo needs two different voices.")
        out.append(p)
    return out


def default_voices() -> list[str]:
    """TASKGENIE_NARRATOR_STYLE, resolved (the Cynic if it isn't valid)."""
    try:
        return resolve(CONFIG.narrator_style)
    except ValueError as e:
        logger.warning("TASKGENIE_NARRATOR_STYLE: %s Using %s.", e, DEFAULT_VOICE)
        return [DEFAULT_VOICE]


def usable(saved: list[str] | None) -> list[str]:
    """A session's saved voices, if they all still exist (a custom voice may
    have been removed since); otherwise the default."""
    voices = all_voices()
    if saved and 1 <= len(saved) <= 2 and all(v in voices for v in saved):
        return list(saved)
    return default_voices()


def catalog() -> list[dict[str, str]]:
    """The voices, for the web UI's picker."""
    return [
        {"id": v.id, "name": v.name, "blurb": v.blurb} for v in all_voices().values()
    ]


_RULES = """Rules:
- {length}
- Name the agents and say what they actually did. Only what the events show: \
don't invent results, files, bugs or numbers.
- Pick out what's interesting; you don't have to mention every event.
- Plain text: no markdown, no hashtags, and no emojis unless your voice allows them.
- Build on what you've said before; don't repeat it."""


def system_prompt(voice_id: str, partner_id: str | None = None) -> str:
    """A narrator's system prompt: one voice -- or, with a partner, one half
    of a commentary duo (each half has its own conversation; they take
    turns, and each hears what the other just said)."""
    voices = all_voices()
    v = voices[voice_id]
    if partner_id is None:
        return (
            "You narrate, live, a team of AI agents working on a task. Each turn "
            "you get their latest events.\n\n"
            f"Your voice -- {v.name}: {v.style}\n\n"
            + _RULES.format(
                length="A short paragraph per update: 3 to 6 sentences (unless "
                "your voice says otherwise)."
            )
            + "\n\nReply with only the narration: no preamble."
        )
    p = voices[partner_id]
    return (
        f"You are {v.name}, one half of a two-person commentary team narrating, "
        "live, a team of AI agents working on a task. You and your co-host take "
        "turns: each turn you get the agents' latest events and what your co-host "
        "just said.\n\n"
        f"You -- {v.name}: {v.style}\n\n"
        f"Your co-host -- {p.name}: {p.style}\n\n"
        "React to both: answer your co-host -- agree, tease, disagree, build on "
        "their jokes -- and bring in what's new. Stay in character and speak only "
        "as yourself: never write your co-host's lines.\n\n"
        + _RULES.format(
            length="One to three sentences per turn (or a haiku, for a haiku "
            "voice), with no name label in front: just your words."
        )
        + "\n\nReply with only your line: no preamble."
    )


def strip_label(text: str, voice_id: str) -> str:
    """A reply without a leading "Name:" label (the UI shows who speaks)."""
    name = all_voices()[voice_id].name
    m = re.match(
        r"^\s*[*_]*\s*" + re.escape(name) + r"\s*[*_]*\s*[:：]\s*[*_]*\s*",
        text,
        re.IGNORECASE,
    )
    return text[m.end() :].strip() if m else text.strip()
