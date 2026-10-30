"""The public demo's page (Phase 2.3). Run through demo/streamlit_app.py, never through `personal_agent ui`.

It reads one secret, GROQ_DEMO_API_KEY (Streamlit Community Cloud secrets, or the environment), and never loads
.env. Each browser session gets its own sandbox (sandbox.py) and its own worker thread; the daily ledger and the
concurrency limit are shared by every session of this server process. If the configuration is incomplete or
unsafe, the page says so and stops: nothing is answered.
"""

from __future__ import annotations

import os

import streamlit as st

from personal_agent.demo.config import DEMO_KEY_ENV, DEMO_MODEL, DemoConfigError, load_limits
from personal_agent.demo.limits import Concurrency, DailyLedger, SessionQuota
from personal_agent.demo.sandbox import demo_root, new_sandbox, remove_sandbox, sweep
from personal_agent.demo.session import NOTICE, DemoChatSession
from personal_agent.ui.worker import ChatWorker

st.set_page_config(page_title="Personal Agent demo", page_icon=":material/chat:", layout="centered")
state = st.session_state


def _secret(name: str) -> str | None:
    """A root-level Streamlit secret, or None when there is no secrets file (local runs use the environment)."""
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets.toml at all
        return None
    return str(value) if value else None


for name in [DEMO_KEY_ENV] + [k for k in ("PA_DEMO_ROOT", "PA_DEMO_MAX_MESSAGES_PER_SESSION",
                                          "PA_DEMO_MAX_INPUT_CHARS", "PA_DEMO_MAX_OUTPUT_TOKENS",
                                          "PA_DEMO_DAILY_BUDGET", "PA_DEMO_MAX_CONCURRENT", "PA_DEMO_SANDBOX_TTL_S")]:
    value = _secret(name)
    if value and not os.environ.get(name):
        os.environ[name] = value  # the process environment of this server only; never shown on the page

try:
    LIMITS = load_limits()
    ROOT = demo_root()
except DemoConfigError as exc:
    st.error(f"The demo is not configured safely, so it is stopped: {exc}")
    st.stop()
if not os.environ.get(DEMO_KEY_ENV):
    st.error(f"The demo is not configured: the {DEMO_KEY_ENV} secret is missing, so it is stopped.")
    st.stop()


@st.cache_resource
def shared(root: str, budget: int, concurrent: int):
    """One ledger and one concurrency limit for every session of this server process."""
    return DailyLedger(os.path.join(root, "usage.json"), budget), Concurrency(concurrent)


LEDGER, CONCURRENCY = shared(str(ROOT), LIMITS.daily_budget, LIMITS.max_concurrent)


def start() -> None:
    """A fresh copy of the demo data and a worker for it. The session's message count is kept."""
    sweep(ROOT, LIMITS.sandbox_ttl_s)
    sandbox = new_sandbox(ROOT)
    quota = state.setdefault("quota", SessionQuota(LIMITS.max_messages_per_session))
    limits, ledger, concurrency = LIMITS, LEDGER, CONCURRENCY  # the worker thread cannot read session_state
    state.sandbox = sandbox
    state.worker = ChatWorker(lambda confirm, write: DemoChatSession(sandbox, confirm, write, limits, quota,
                                                                     ledger, concurrency))
    state.messages = []


def reset() -> None:
    state.worker.stop()
    remove_sandbox(state.sandbox, ROOT)
    start()


if "worker" not in state:
    start()
worker: ChatWorker = state.worker


@st.fragment(run_every=0.7)
def live() -> None:
    """While a request runs: its confirmation question, if any, or a short status line."""
    if worker.ready.is_set() and not worker.busy:
        st.rerun()
    question = worker.pending_confirmation()
    if question:
        with st.chat_message("assistant"):
            st.warning(question, icon=":material/help:")
            yes, no = st.columns(2)
            if yes.button("Yes, go ahead", type="primary", key="confirm_yes"):
                worker.answer_confirmation(True)
            if no.button("No", key="confirm_no"):
                worker.answer_confirmation(False)
            st.caption("Nothing changes unless you click Yes.")
        return
    progress = worker.progress()
    with st.chat_message("assistant"):
        st.caption(f"{progress.stage} ({progress.seconds:.0f} s)" if progress else "Starting the demo...")


# One look at the worker before collecting results (the same race fix as the private app).
ready, busy = worker.ready.is_set(), worker.busy
for result in worker.results():
    state.messages.append({"role": "assistant", "kind": result.reply.kind, "text": result.reply.text,
                           "seconds": result.seconds})
idle = ready and not busy and not worker.unavailable
quota: SessionQuota = state.quota

with st.sidebar:
    st.header("Personal Agent demo")
    st.caption(f"Answers come from {DEMO_MODEL} on Groq. Your to-dos and notes here are a made-up copy for you.")
    st.metric("Messages left this session", quota.left)
    if st.button("Reset demo data", icon=":material/restart_alt:", disabled=not idle,
                 help="A fresh copy of the made-up to-dos and notes. Your message count stays."):
        reset()
        st.rerun()
    st.caption("Try: show my to-dos | add a to-do called call the plumber | complete #1 | list my notes | "
               "read note trip ideas | delete #2 (asks first)")

st.title("Personal Agent")
st.info(NOTICE, icon=":material/science:")
for message in state.messages:
    with st.chat_message(message["role"]):
        if message.get("kind") == "error":
            st.error(message["text"], icon=":material/error:")
        else:
            st.markdown(message["text"])
        if message["role"] == "assistant" and "seconds" in message:
            st.caption(f"{message['seconds']:.1f} s")

if worker.unavailable:
    st.error(f"The demo cannot start: {worker.unavailable}", icon=":material/error:")
elif busy or not ready:
    live()

prompt = st.chat_input("Message the demo", max_chars=LIMITS.max_input_chars, disabled=not idle or quota.left <= 0)
if prompt and worker.submit(prompt):
    state.messages.append({"role": "user", "text": prompt})
    st.rerun()
