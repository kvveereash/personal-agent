"""Personal Agent web UI. Streamlit runs this file; start it with `python -m personal_agent ui`.

The page only submits requests to a ChatWorker and shows what comes back. Every request
goes through ChatSession.reply, the code the CLI uses: routing, memory, web research with
its citation and quotation checks, confirmations, and secret-free error messages.
"""

import logging
import time

import streamlit as st
from dotenv import load_dotenv

from personal_agent.chat import EXIT_WORDS
from personal_agent.config import PROJECT_ROOT, ConfigError, load_settings
from personal_agent.research import SNIPPET_QUOTE, UNCHECKED_QUOTE, UNVERIFIED, UNVERIFIED_QUOTE, WRONG_PAGE_QUOTE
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

st.set_page_config(page_title="Personal Agent", page_icon=":material/chat:")

# Started some other way than `python -m personal_agent ui`, Streamlit would listen on every network.
if st.get_option("server.address") not in LOCAL_ADDRESSES:
    st.error(f"Personal Agent's UI only runs on this computer ({HOST}). "
             "Start it with: python -m personal_agent ui")
    st.stop()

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
        elif kind in ("help", "command", "info"):
            st.code(message["text"], language=None, wrap_lines=True)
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


@st.fragment(run_every=1.0)
def live_status() -> None:
    """Refreshes every second while a request runs, so a long request never looks frozen."""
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
    if progress:
        st.info(f"Working on it ({progress.seconds:.0f} s): {progress.stage}", icon=":material/hourglass_top:")
        st.caption("A local research request can take a few minutes; each model call has a 120 s limit.")
    elif not worker.ready.is_set():
        st.info("Starting the chat: checking Ollama and opening memory...", icon=":material/hourglass_top:")


# --- sidebar: readiness and how to stop -------------------------------------------------------------
with st.sidebar:
    st.header("Personal Agent")
    st.caption(f"Model: {settings.active.label()}")
    if st.button("Check again", key="health_refresh"):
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

# --- conversation --------------------------------------------------------------------------------------
st.title("Personal Agent")
st.caption("Your local assistant: chat, to-dos, notes, memory and read-only web research. "
           "Type `help` for examples.")

for result in worker.results():
    state.messages.append({"role": "assistant", "kind": result.reply.kind, "text": result.reply.text,
                           "seconds": result.seconds, "notes": list(result.notes)})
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

prompt = st.chat_input("Message Personal Agent", disabled=bool(worker.unavailable) or worker.busy
                       or not worker.ready.is_set())
if prompt:
    if " ".join(prompt.lower().split()) in EXIT_WORDS:
        state.messages += [{"role": "user", "text": prompt}, {"role": "assistant", "kind": "info", "text": STOP_HELP}]
    elif worker.submit(prompt):
        state.messages.append({"role": "user", "text": prompt})
    st.rerun()
