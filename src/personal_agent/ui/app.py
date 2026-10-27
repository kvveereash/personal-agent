"""Personal Agent web UI. Streamlit runs this file; start it with `python -m personal_agent ui`.

The page only submits requests to a ChatWorker and shows what comes back. Every request
goes through ChatSession.reply, the code the CLI uses: routing, memory, web research with
its citation and quotation checks, confirmations, and secret-free error messages.
"""

import logging
import re
import time

import streamlit as st
from dotenv import load_dotenv

from personal_agent.chat import EXIT_WORDS
from personal_agent.config import PROJECT_ROOT, ConfigError, load_settings
from personal_agent.research import SNIPPET_QUOTE, UNCHECKED_QUOTE, UNVERIFIED, UNVERIFIED_QUOTE, WRONG_PAGE_QUOTE
from personal_agent.ui import theme
from personal_agent.ui import worker as backend
from personal_agent.ui.launch import HOST

LOCAL_ADDRESSES = {"127.0.0.1", "localhost", "::1"}
SOURCES = "\n\nSources checked:\n"
MARKERS = {
    UNVERIFIED: "unverified link",
    UNVERIFIED_QUOTE: "unverified quote",
    WRONG_PAGE_QUOTE: "quote not on the cited page",
    SNIPPET_QUOTE: "quote only in a search snippet",
    UNCHECKED_QUOTE: "quote not checked",
}
HEALTH_MAX_AGE_S = 60
STOP_HELP = ("The UI runs on this computer only. To stop it, press Ctrl+C in the terminal where you "
             "started `python -m personal_agent ui`.")
# Welcome cards: (key, icon, label, the start of a request they put in the message box). Each one is
# something the agent really does; the person finishes the sentence and sends it.
CARDS = (
    ("todo", ":material/checklist:", "Add a to-do", "Add to my to-dos: "),
    ("research", ":material/travel_explore:", "Research a topic", "research "),
    ("note", ":material/edit_note:", "Save a note", "Save a note called ideas: "),
    ("remember", ":material/bookmark_heart:", "Remember something", "Remember that "),
)
# Sidebar shortcuts: (key, icon, label, request). All are handled by code, with no model call; the memory
# ones are shown only when this chat has its memory commands.
SHORTCUTS = (
    ("nav_help", ":material/help:", "Help", "help"),
    ("nav_status", ":material/database:", "Memory status", "memory status"),
    ("nav_backups", ":material/inventory_2:", "Memory backups", "memory backups"),
)
RECENT_MAX = 8
PREVIEW_CHARS = 70

st.set_page_config(page_title="Personal Agent", page_icon=":material/chat:", layout="wide")

# Started some other way than `python -m personal_agent ui`, Streamlit would listen on every network.
if st.get_option("server.address") not in LOCAL_ADDRESSES:
    st.error(f"Personal Agent's UI only runs on this computer ({HOST}). "
             "Start it with: python -m personal_agent ui")
    st.stop()

theme.apply()

state = st.session_state
if "settings" not in state:
    load_dotenv(PROJECT_ROOT / ".env")
    logging.disable(logging.ERROR)  # CrewAI logs raw tracebacks; the page shows short messages instead
    try:
        state.settings = load_settings()
    except ConfigError as exc:
        st.error(f"Config error: {exc}")
        st.stop()
    state.messages = []  # this browser session's conversation only
settings = state.settings
if "worker" not in state:
    state.worker = backend.start_worker(settings)
worker: backend.ChatWorker = state.worker


def markdown(text: str) -> str:
    return text.replace("$", "\\$")  # a dollar sign is money here, not the start of a formula


_PUNCTUATION = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$])")
_LABEL = re.compile(r"([A-Z][a-z]+:)\s+(.*)")  # "Commands:  help ..." or "Backup:   C:\..."
_ITEMS = re.compile(r"\s+\|\s+")  # "a   |   b   |   c"
_GAP = re.compile(r"\s{2,}")  # "name        description"


def _escape(text: str) -> str:
    return _PUNCTUATION.sub(r"\\\1", text)


def _code(text: str) -> str:
    return f"`{text}`" if "`" not in text else _escape(text)


def _columns(text: str) -> bool:
    return bool(_ITEMS.search(text) or _GAP.search(text))


def _row(text: str) -> list[str]:
    if _ITEMS.search(text):
        return [f"- {_code(item)}" for item in _ITEMS.split(text)]
    name, description = _GAP.split(text, maxsplit=1)
    return [f"- {_code(name)}: {_escape(description)}"]


def readable(text: str) -> str:
    """Help and command replies are laid out in columns for a terminal; in the narrow chat bubble
    they read better as Markdown: a "Label:" column becomes a bold label, "a | b | c" a list and
    "name   description" rows `name`: description. Everything else is plain, escaped text."""
    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        label = _LABEL.fullmatch(line)
        if label and _columns(label[2]):
            lines += ["", f"**{label[1]}**", "", *_row(label[2])]
            continue
        if lines and lines[-1].startswith("- ") and not (line and _columns(line)):
            lines.append("")  # end the list, so this line is not read as part of its last item
        if label:
            lines.append(f"**{label[1]}** {_escape(label[2])}  ")
        elif line and _columns(line):
            lines += _row(line)
        else:
            lines.append(_escape(line) + "  ")  # two spaces: keep the line break
    return "\n".join(lines).strip()


def show_answer(text: str) -> None:
    body, found, sources = text.partition(SOURCES)
    st.markdown(markdown(body))
    if found:
        st.markdown("**Sources checked**")
        st.markdown(markdown(sources))
    flagged = {label: text.count(marker) for marker, label in MARKERS.items() if marker in text}
    if flagged:
        st.warning("Verification: " + ", ".join(f"{count} x {label}" for label, count in flagged.items())
                   + ". Treat the marked parts with caution.", icon=":material/report:")
    elif found:
        st.caption("No verification warnings: every link came from the research tools and no quotation was flagged.")


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        kind = message.get("kind", "answer")
        if message["role"] == "user":
            st.markdown(markdown(message["text"]))
        elif kind == "error":
            st.error(message["text"], icon=":material/error:")
        elif kind in ("help", "command"):
            st.markdown(readable(message["text"]))
        elif kind == "info":  # the page's own Markdown (STOP_HELP)
            st.markdown(message["text"])
        else:
            show_answer(message["text"])
        for note in message.get("notes", ()):
            st.caption(note)
        if "seconds" in message:
            st.caption(f"{message['seconds']:.1f} s")


def health() -> backend.Health:
    """The doctor checks, at most once a minute (or when "Check again" is clicked)."""
    if "health" not in state or time.monotonic() - state.health_at > HEALTH_MAX_AGE_S:
        state.health = backend.check_health(settings)
        state.health_at = time.monotonic()
    return state.health


@st.fragment(run_every=0.5)
def live_status() -> None:
    """Refreshes twice a second while a request runs: the reply as it streams, or what the agent is doing."""
    if worker.ready.is_set() and not worker.busy:
        st.rerun()  # finished: redraw the whole page with the answer
    question = worker.pending_confirmation()
    if question:
        st.warning(question, icon=":material/help:")
        yes, no = st.columns(2)
        if yes.button("Yes, go ahead", type="primary", key="confirm_yes"):
            worker.answer_confirmation(True)
        if no.button("No", key="confirm_no"):
            worker.answer_confirmation(False)
        st.caption(f"Nothing changes unless you click Yes. No answer within "
                   f"{backend.CONFIRM_TIMEOUT_S // 60} minutes counts as No.")
        return
    progress = worker.progress()
    if progress and progress.text:  # the fast chat route streams its reply
        with st.chat_message("assistant"):
            st.markdown(markdown(progress.text) + " ...")
            st.caption(f"Writing ({progress.seconds:.0f} s)")
    elif progress:
        st.info(f"Working on it ({progress.seconds:.0f} s): {progress.stage}", icon=":material/hourglass_top:")
        if progress.model:
            st.caption("A local research request can take a few minutes; each model call has a 120 s limit.")
    elif not worker.ready.is_set():
        st.info("Starting the chat: checking Ollama and opening memory...", icon=":material/hourglass_top:")


def send(text: str) -> None:
    """Show the person's message and hand it to the worker; an exit word is answered on the page."""
    if " ".join(text.lower().split()) in EXIT_WORDS:
        state.messages += [{"role": "user", "text": text}, {"role": "assistant", "kind": "info", "text": STOP_HELP}]
    elif worker.submit(text):
        state.messages.append({"role": "user", "text": text})


def prefill(text: str) -> None:
    state.composer = text  # Streamlit puts it in the message box; nothing is sent until the person does


def short(text: str) -> str:
    line = " ".join(text.split())
    return line if len(line) <= PREVIEW_CHARS else line[: PREVIEW_CHARS - 3].rstrip() + "..."


def exchanges() -> list[tuple[str, str | None]]:
    """This tab's questions with the start of each reply (None while it is being answered), newest first."""
    pairs, messages = [], state.messages
    for i, message in enumerate(messages):
        if message["role"] == "user":
            answer = messages[i + 1] if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant" else None
            pairs.append((message["text"], answer["text"] if answer else None))
    return pairs[::-1]


for result in worker.results():
    state.messages.append({"role": "assistant", "kind": result.reply.kind, "text": result.reply.text,
                           "seconds": result.seconds, "notes": list(result.notes)})
idle = worker.ready.is_set() and not worker.busy and not worker.unavailable
provider = settings.active
where = "on this computer" if provider.is_local else "hosted"

# --- sidebar: brand, shortcuts, readiness and how to stop ---------------------------------------------
with st.sidebar:
    with st.container(key="brand"):
        st.header("Personal Agent")
    with st.container(key="nav_chat"):
        st.markdown(":material/forum: Chat")
    for key, icon, label, request in SHORTCUTS:
        if request != "help" and not worker.has_command(request):
            continue
        if st.button(label, key=key, icon=icon, type="tertiary", width="stretch", disabled=not idle):
            send(request)
            st.rerun()
    with st.container(key="section_label"):
        st.markdown("Settings & Help")
    st.caption(f"Model: {provider.label()}")
    if st.button("Check again", key="health_refresh", icon=":material/refresh:"):
        state.pop("health", None)
    status = health()
    if status.ready:
        st.success("Local model ready", icon=":material/check_circle:")
    for problem in status.problems:
        st.error(problem)
    for warning in status.warnings:
        st.warning(warning)
    if worker.startup_notes:
        with st.expander("Session details"):
            for note in worker.startup_notes:
                st.caption(note)
    st.divider()
    st.caption(STOP_HELP)

# --- top bar ------------------------------------------------------------------------------------------
with st.container(key="topbar"):
    title, actions = st.columns([3, 2], vertical_alignment="center")
    title.markdown("### Chat")
    with actions, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        if status.ready:
            st.badge(f"{provider.model} · {where}", icon=":material/check_circle:", color="green")
        else:
            st.badge("Setup needed: see the sidebar", icon=":material/error:", color="red")
        if st.button("?", key="help", help="What I can do, and the commands", disabled=not idle):
            send("help")
            st.rerun()

# --- conversation, and this chat's questions on the right ---------------------------------------------
chat_column, recent_column = st.columns([2.8, 1], gap="large")
with chat_column, st.container(key="chat"):
    if not state.messages:
        with st.container(key="welcome"):
            st.title("Welcome to Personal Agent")
            st.markdown("Ask me anything, or let me keep your to-dos, notes and memories. "
                        "Not sure where to start? Pick one, or type `help`.")
            with st.container(key="cards"):
                for row in (CARDS[:2], CARDS[2:]):
                    for column, (key, icon, label, start) in zip(st.columns(2), row):
                        column.button(label, key=f"card_{key}", icon=icon, width="stretch", on_click=prefill,
                                      args=(start,))
    for message in state.messages:
        show(message)

    if worker.unavailable:
        st.error(f"The chat cannot start: {worker.unavailable}", icon=":material/error:")
        if st.button("Try again", key="retry"):
            worker.stop()
            state.worker = backend.start_worker(settings)
            state.pop("health", None)
            st.rerun()
    elif worker.busy or not worker.ready.is_set():
        live_status()

    with st.container(key="composer_box"):
        prompt = st.chat_input("Message Personal Agent", key="composer", disabled=not idle)
        st.caption(f"Personal Agent can make mistakes, so check important facts. Model: {provider.model} ({where}).")

with recent_column, st.container(key="recent"):
    pairs = exchanges()
    st.markdown(f"##### This chat ({len(pairs)})")
    if not pairs:
        st.caption("The questions you ask in this tab appear here, newest first.")
    for i, (question, answer) in enumerate(pairs[:RECENT_MAX]):
        with st.container(key=f"recent_{i}"):
            st.markdown(_escape(short(question)))
            st.caption(_escape(short(answer)) if answer is not None else "Working on it...")

if prompt:
    send(prompt)
    st.rerun()
