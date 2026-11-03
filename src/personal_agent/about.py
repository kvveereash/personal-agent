"""Fixed answers to "who are you?" and "what can you do?", built from what the code supports.

A small local model asked about itself gives a generic AI introduction or invents features
(games, recipes). These questions need no model call: the replies below describe only what the
tools and commands implement, and say what is switched off right now. Anything phrased
differently goes to the model as before (the compact chat prompt carries the same contract).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from personal_agent.config import CONTACT_ENV

_IDENTITY = (r"(?:who|what) are you|who am i (?:talking|speaking) (?:to|with)|what is your name|"
             r"what's your name|introduce yourself|tell me about yourself")
_CAPABILITIES = (r"what (?:can|could) you (?:do|help(?: me)?(?: do| with)?)(?: for me)?|what do you do|"
                 r"how (?:can|could) you help(?: me)?|what (?:features|capabilities) do you (?:have|support|offer)|"
                 r"what are your (?:features|capabilities|skills)|what features are supported")
_GREETING = re.compile(r"^(?:(?:hi|hello|hey)(?: there)?[,!.]?\s+)?(?:please\s+)?", re.IGNORECASE)
_ENDING = re.compile(r"[\s?.!,]*(?:please)?[\s?.!]*$", re.IGNORECASE)  # "what can you do, please?"
_KINDS = (("identity", re.compile(_IDENTITY, re.IGNORECASE)),
          ("capabilities", re.compile(_CAPABILITIES, re.IGNORECASE)))

SEARCH_NAMES = {"wikipedia": "Wikipedia", "marginalia": "Marginalia"}
CANNOT = ("I can't send email or messages, play games, manage recipes or calendars, run programs, "
          "or open files outside my notes.")


@dataclass(frozen=True)
class Status:
    """What is available in this chat, as ChatSession sees it."""
    model: str  # e.g. "qwen3.5:2b"
    local: bool
    provider_name: str
    memory: bool  # the memory store opened
    memory_in_chat: bool  # the model may search and change memories (local model, or share_with_remote)
    keyword_only: bool  # the semantic index is off; memory search uses keywords
    research: bool  # web research is enabled in the config
    search_name: str  # "wikipedia" or "marginalia"
    search_off: bool  # web search cannot run (e.g. no contact set)
    label: str = ""  # a readable model name for people ("Qwen 3.8 27B on Groq"); "" shows provider and model id
    planning: bool = False  # the daily planner runs on this remote model too (the hosted app); local always plans
    search_setting: str = CONTACT_ENV  # the setting that turns web search on when search_off


def about_kind(request: str) -> str | None:
    """"identity", "capabilities" or None. Only the plain question, optionally after a greeting."""
    text = (request or "").replace("\ufeff", "").replace("\u2019", "'").strip()
    if "\n" in text or len(text) > 80:
        return None
    text = _ENDING.sub("", _GREETING.sub("", text, count=1))
    text = " ".join(text.lower().split())
    for kind, pattern in _KINDS:
        if pattern.fullmatch(text):
            return kind
    return None


def _remote_name(status: Status) -> str:
    return status.label or status.provider_name


CALCULATOR = ("- **Calculator:** add, subtract, multiply, divide, powers and percentages (\"what is 15% of 240?\"), "
              "worked out exactly by code and shown step by step, never by the model. Word problems still go to "
              "the model.")


def about_reply(kind: str, status: Status) -> str:
    if status.local:
        where = f"a local model on this computer ({status.model})"
    elif status.label:
        where = f"{status.label}, a hosted model in the cloud"
    else:
        where = f"{status.provider_name}, a hosted model ({status.model})"
    if kind == "identity":
        return (f"I'm Personal Agent, your assistant running on {where}. I can keep your "
                "to-dos, notes and memories, chat, and do read-only web research when you ask. "
                "Ask \"what can you do?\" for details, or type `help` for examples.")
    if status.local:
        model = f"the local model ({status.model})"
    else:
        model = status.label or f"{status.provider_name} ({status.model})"
    return "\n".join([
        "I'm Personal Agent. Here is what I can do:",
        f"- **Chat:** answer general questions with {model}, from its general knowledge. It can be wrong; "
        "for facts you want checked, ask me to research them.",
        "- **To-dos:** add, list, complete and delete to-dos. Deleting asks you to confirm first.",
        "- **Notes:** create, read and list notes. An existing note is never overwritten, and notes can't be "
        "edited or deleted from the chat.",
        CALCULATOR,
        _planning_line(status),
        _memory_line(status),
        _research_line(status),
        CANNOT + " Type `help` for examples.",
    ])


def _planning_line(status: Status) -> str:
    if not status.local and not status.planning:
        return "- **Daily planning:** only with the local model."
    return ("- **Daily planning:** say \"plan my day: ...\" with your tasks (or just \"plan my day\" to use your "
            "open to-dos) and I suggest an order of work. A plan changes nothing; I add the tasks to your "
            "to-dos only if you say yes.")


def _memory_line(status: Status) -> str:
    if not status.memory:
        return "- **Memory:** unavailable right now (see the warning when the chat started)."
    commands = ("`memory status`, `memory backup`, `memory backups`, `memory restore NAME`, `memory reindex` "
                "and `clear history`")
    if not status.memory_in_chat:
        return (f"- **Memory:** \"remember that ...\" saves a fact, and {commands} work. Your saved memories are "
                f"not shared with {_remote_name(status)}, so I can't search or change them in chat.")
    keyword = " (semantic search is off, so search uses keywords)" if status.keyword_only else ""
    return ("- **Memory:** remember facts you tell me (\"remember that ...\"), then search, list, change and "
            f"forget them{keyword}. Changing and forgetting ask you first. Commands: {commands}.")


def _research_line(status: Status) -> str:
    if not status.research:
        return "- **Web research:** switched off in config/providers.toml."
    name = SEARCH_NAMES.get(status.search_name, status.search_name)
    if status.search_off:
        return (f"- **Web research (read-only):** {name} search is off until {status.search_setting} is set; "
                "I can still read a public page you link.")
    return ("- **Web research (read-only):** start a message with \"research ...\" and I search "
            f"{name}, read a page and answer with its sources. Links and quotations are checked against "
            "what was retrieved.")
