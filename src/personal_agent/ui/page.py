"""The page both web apps draw: the private Personal Agent (ui/app.py) and the public demo (demo/app.py).

One design, two profiles. Everything that looks or behaves the same lives here: the sidebar with New chat, the
chat list and its search, the top bar with the model badge, the welcome screen and its cards, the messages with
their chips and context cards, the approval card, the streaming text, the research timeline and the message box.
What differs is a Profile: how the app starts, which worker it runs, its health line, its badge, its cards and
shortcuts, its notice and its settings panel. This module itself loads no settings, .env, workspace or memory:
the private profile does that in ui/app.py, and the demo profile never does.
"""

from __future__ import annotations

import re
from html import escape
from urllib.parse import urlsplit

import streamlit as st

from personal_agent.chat import EXIT_WORDS
from personal_agent.config import ProviderConfig, model_display_name
from personal_agent.research import SNIPPET_QUOTE, UNCHECKED_QUOTE, UNVERIFIED, UNVERIFIED_QUOTE, WRONG_PAGE_QUOTE
from personal_agent.ui import theme
from personal_agent.ui import worker as backend

SOURCES = "\n\nSources checked:\n"
MARKERS = {
    UNVERIFIED: "unverified link",
    UNVERIFIED_QUOTE: "unverified quote",
    WRONG_PAGE_QUOTE: "quote not on the cited page",
    SNIPPET_QUOTE: "quote only in a search snippet",
    UNCHECKED_QUOTE: "quote not checked",
}
RECENT_MAX = 8
PREVIEW_CHARS = 70
# How a reply was made, as the first chip under it: (icon, label on the local model, label on a hosted one).
# The component ideas on this page (reply chips, loading state, approval card, source tiles) follow
# beautifului.dev's AI-interface primitives (MIT), redrawn in this app's own style with Streamlit and CSS.
ROUTE_CHIPS = {
    "code": ("bolt", "Handled by code", "Handled by code"),
    "calc": ("calculate", "Calculated by code", "Calculated by code"),
    "chat": ("chat_bubble", "Local model", "Hosted model"),
    "plan": ("event_note", "Planner, local model", "Planner, hosted model"),
    "agent": ("handyman", "Agent with tools", "Agent with tools"),
    "research": ("travel_explore", "Web research", "Web research"),
    "cloud": ("cloud", "Cloud model, this message only", "Cloud model, this message only"),
}
# Where one message is answered (cloud_gateway.py): local by default, the cloud only when chosen for that message.
LOCAL_MODE, CLOUD_MODE, BACKUP_MODE = "Local (private)", "Cloud", "Backup"
_SOURCE_LINE = re.compile(r"- (.+): (https?://\S+)")  # research.finalize_answer: "- Title: URL"
BADGE_TONES = 3  # .pa-tone-0 .. .pa-tone-2 in theme.py: the site's letter badge on a context card


class Profile:
    """What differs between the private app and the public demo. The defaults are neutral; each app fills them."""

    page_title = "Personal Agent"
    brand = "Personal Agent"
    welcome_title = "Welcome to Personal Agent"
    # Welcome cards: (key, icon, label, what it does, the start of a request they put in the message box).
    cards: tuple = ()
    # Sidebar shortcuts: (key, icon, label, request), handled by code; shown if the chat has that command.
    shortcuts: tuple = ()
    notice: str | None = None  # a banner on the welcome screen and a line above the message box
    stop_help = ""  # the answer to "exit" on the page
    starting_text = "Starting the chat..."
    activity_caption = ""  # under a request a model is working on
    new_chat_help = "Start a fresh chat in this tab"
    cloud: ProviderConfig | None = None  # the remote model for the Local/Cloud switch, or None (no switch)
    # The backup cloud model the person may choose for one message (backup_mode "manual"), or None: no Backup choice.
    backup: ProviderConfig | None = None
    route_labels: dict = {}  # route -> chip label, replacing ROUTE_CHIPS' label (the demo says "Cloud model")

    def guard(self) -> None:
        """Before anything is drawn: stop the page when it must not run here."""

    def setup(self, state) -> None:
        """Every run, before the worker: load what the app needs (may stop the page with an error)."""

    def start_worker(self, state) -> backend.ChatWorker:
        raise NotImplementedError

    @property
    def provider(self) -> ProviderConfig:
        raise NotImplementedError

    def health(self, state) -> backend.Health:
        return backend.Health(True, (), ())

    def ready_label(self) -> str:
        return "Model ready"

    def badge(self, ready: bool) -> tuple[str, str, str]:
        """(text, icon, colour) of the model badge in the top bar."""
        raise NotImplementedError

    def welcome_text(self) -> str:
        raise NotImplementedError

    def composer_caption(self) -> str:
        raise NotImplementedError

    def settings_panel(self, state, worker: backend.ChatWorker, idle: bool) -> None:
        """Inside the sidebar's "Settings and help" fold."""

    # G3.5: more views beside the chat and Tasks, as (key, icon, label, help); drawn by render_view. None here: the
    # private app keeps its page as it was.
    def views(self, state) -> tuple:
        return ()

    def render_view(self, name: str, state, idle: bool, on_back) -> None:
        """Draw one of views() instead of the conversation."""

    def identity(self, state) -> str | None:
        """G3.5: who is signed in, for the sidebar (None: nobody, or no sign-in)."""
        return None

    def earlier_chats(self, state) -> list[list[dict]]:
        """G3.5: a signed-in person's saved conversations, oldest first, each a list of messages, for a new tab's
        Chats list. [] (the default): a new tab starts empty, as before."""
        return []

    task_app = "private"  # G2.8: the app the Tasks view validates against ("private" or "hosted")
    task_limits = None  # G2.9: TaskLimits for each task; None: task_service's defaults for the app

    def task_owner(self, state) -> str:
        """Whose tasks these are: the private app has one person; the demo gives each visitor their own."""
        return "local"

    def tenant_tasks(self, state):
        """G3.3: a signed-in person's tasks in the shared database (their tenant store's), or None: the tasks.db in
        the chat's folder, as before. The chat session itself never holds the tasks (G2: no chat code uses them)."""
        return None

    def task_service(self, state):
        """G2.8: the Tasks view's service, built once the chat has started; None before then."""
        worker = state.get("worker")
        session = getattr(worker, "session", None) if worker is not None else None
        if session is None:
            return None
        if state.get("task_service_for") is not session:
            from pathlib import Path

            from personal_agent.task_service import TaskService, conditions_for, services_for
            # G3.3: a signed-in person's tasks live in their tenant store (owner = tenant id); otherwise the folder's
            store = self.tenant_tasks(state)
            workspace = Path(session.workspace) if store is not None else Path(session.todos.db_path).parent
            state.task_service = TaskService(workspace, self.task_owner(state),
                                             self.task_app, conditions_for(session),
                                             lambda: services_for(session), session.provider.is_local,
                                             self.task_limits, store=store)
            state.task_service_for = session
        return state.task_service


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


def _icon(name: str) -> str:
    """A Material Symbols glyph (served by Streamlit itself); translate="no" keeps the page's one-face rule off it."""
    return f'<span class="pa-icon" translate="no" aria-hidden="true">{name}</span>'


def _plain(text: str) -> str:
    """Text from the request or the web, safe inside the page's own HTML."""
    return escape(text).replace("$", "&#36;")


def _card(icon: str, title: str, chars: int | None, excerpt: str, chip: str) -> str:
    """One context card (after beautifului.dev's context cards): a head with the title and its size, then
    under a hairline the excerpt and the source chip. Every text is escaped."""
    size = f'<span class="pa-ctx-size">{chars:,} characters</span>' if chars else ""
    text = f'<p class="pa-ctx-excerpt">{_plain(excerpt)}</p>' if excerpt else ""
    return (f'<div class="pa-ctx"><div class="pa-ctx-head">{_icon(icon)}<span class="pa-ctx-title">{_plain(title)}'
            f'</span>{size}</div><div class="pa-ctx-body">{text}{chip}</div></div>')


def _block(icon: str, label: str, cards: list[str]) -> str:
    head = f'<div class="pa-sources-head">{_icon(icon)}{label}<span class="pa-count">{len(cards)}</span></div>'
    return f'<div class="pa-sources-block">{head}<div class="pa-sources">{"".join(cards)}</div></div>'


def source_tiles(sources: str, details: list[dict] | tuple = ()) -> tuple[str, str]:
    """The "Sources checked" lines as context cards: the page title, how much text was fetched and the start
    of the page (from the request's own research log, when the worker has it), and a chip for the site that
    opens the page. Lines that are not sources (notes the checks added) stay Markdown. Only http(s) links
    become cards, and only lines the app's own check wrote: a link it marked unverified is not a source."""
    known = {d.get("url"): d for d in details}
    cards, rest = [], []
    for line in sources.splitlines():
        match = _SOURCE_LINE.fullmatch(line.strip())
        if match:
            title, url = match.groups()
            site = (urlsplit(url).hostname or url).removeprefix("www.")
            badge = sum(map(ord, site)) % BADGE_TONES  # one steady colour per site
            page = known.get(url, {})
            chip = (f'<a class="pa-ctx-chip" href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                    f'<span class="pa-ctx-badge pa-tone-{badge}">{_plain(site[:1].upper())}</span>'
                    f'<span class="pa-source-site">{_plain(site)}</span>{_icon("north_east")}</a>')
            cards.append(_card("subject", title, page.get("chars"), page.get("excerpt", ""), chip))
        elif line.strip():
            rest.append(line)
    if not cards:
        return "", "\n".join(rest)
    return _block("verified", "Sources checked", cards), "\n".join(rest)


def memory_cards(facts: list[dict] | tuple) -> str:
    """The saved facts the model was given for this answer, as context cards: the fact, its size, and a chip
    with its number and category (the id that "forget memory #N" and "update memory #N" use)."""
    cards = []
    for fact in facts:
        chip = (f'<span class="pa-ctx-chip"><span class="pa-ctx-badge pa-tone-memory">M</span>'
                f'<span class="pa-source-site">Memory #{int(fact["id"])} \u00b7 {_plain(str(fact.get("category", "")))}'
                f'</span></span>')
        cards.append(_card("bookmark", f'Saved memory #{int(fact["id"])}', len(fact.get("text", "")),
                           fact.get("text", ""), chip))
    return _block("psychology", "Saved memories used", cards) if cards else ""


_SCHEME = re.compile(r"https?://")
_LAST_URL = re.compile(r": https?://\S+$")  # "Writing the answer from 1 page(s) read: <url>"
_STEP = re.compile(r"(Searched the web for|Read): ?(.*)")


def task_row(step: str) -> str:
    """One finished research step as a task row (after beautifului.dev's task rows): a check, what was done,
    its detail (the query, or the page without its scheme) and a "Done" pill."""
    match = _STEP.fullmatch(step) or re.fullmatch(r"(Read) (.*)", step)
    title, detail = (match.groups() if match else (step, ""))
    title = {"Searched the web for": "Searched the web", "Read": "Read a page"}.get(title, title)
    meta = f'<span class="pa-step-meta">{_plain(_SCHEME.sub("", detail))}</span>' if detail else ""
    return (f'<li class="pa-step-done"><span class="pa-step-title">{_plain(title)}</span>{meta}'
            f'<span class="pa-step-pill">Done</span></li>')


_WORD = re.compile(r"\S+\s*|\s+")
STREAM_STAGGER_MS, STREAM_STAGGER_MAX = 35, 12  # new words resolve one after another within one refresh


def streamed(state, request: str, text: str) -> str:
    """The reply so far, word by word (after beautifului.dev's streaming text): words already on screen stay
    still, and the words that arrived since the last refresh resolve out of a blur one after another. Plain,
    escaped text while it streams; the finished reply is shown as Markdown."""
    words = _WORD.findall(text)
    seen_request, seen = state.get("stream_seen", ("", 0))
    if seen_request != request or seen > len(words):
        seen = 0  # a new reply (or a reply that started over)
    state.stream_seen = (request, len(words))
    parts = []
    for i, word in enumerate(words):
        body = _plain(word).replace("\n", "<br>")
        if i < seen:
            parts.append(body)
        else:
            delay = min(i - seen, STREAM_STAGGER_MAX) * STREAM_STAGGER_MS
            parts.append(f'<span class="pa-word" style="animation-delay:{delay}ms">{body}</span>')
    return f'<div class="pa-stream">{"".join(parts)}<span class="pa-caret" aria-hidden="true"></span></div>'


_PREVIEW_MARKUP = re.compile(r"\*\*|`|^\s*[-*]\s+", re.MULTILINE)  # bold, code and list markers


def short(text: str) -> str:
    line = " ".join(_PREVIEW_MARKUP.sub("", text).split())
    return line if len(line) <= PREVIEW_CHARS else line[: PREVIEW_CHARS - 3].rstrip() + "..."


def chat_title(messages: list[dict]) -> str:
    """A chat's name in the sidebar: its first question."""
    first = next((m["text"] for m in messages if m["role"] == "user"), "")
    return short(first) if first else "New chat"


def render(profile: Profile) -> None:
    """Draw the whole page for one run of the Streamlit script."""
    st.set_page_config(page_title=profile.page_title, page_icon=":material/chat:", layout="wide")
    profile.guard()
    theme.apply()

    state = st.session_state
    profile.setup(state)
    if "chats" not in state:
        state.messages = []  # the open chat's messages
        state.chats = {1: state.messages}  # every chat in this browser tab, by number; "New chat" adds one
        state.chat_id = 1
        earlier = profile.earlier_chats(state)  # G3.5: saved conversations, listed below the new one
        for number, messages in enumerate(reversed(earlier), start=1):
            state.chats[-number] = messages
    if "worker" not in state:
        state.worker = profile.start_worker(state)
    worker: backend.ChatWorker = state.worker
    provider = profile.provider

    def reply_chips(message: dict) -> str:
        """Under a reply: how it was made, which model wrote it, whether code corrected the model's words, and how
        long it took. The model chip means a change of model (local, cloud, a backup) is never silent."""
        chips = []
        route = ROUTE_CHIPS.get(message.get("route", ""))
        if message.get("route") == "cloud" and message.get("kind", "answer") == "command":
            route = ("lock", "Not sent to the cloud", "Not sent to the cloud")  # kept local or not approved
        if route and message.get("kind", "answer") != "error":
            icon, local, hosted = route
            label = profile.route_labels.get(message.get("route", ""), local if provider.is_local else hosted)
            chips.append(f'<span class="pa-chip">{_icon(icon)}{_plain(label)}</span>')
        if message.get("model"):
            chips.append(f'<span class="pa-chip pa-chip-model">{_icon("memory")}{_plain(message["model"])}</span>')
        corrections = message.get("corrections", ())
        if corrections:
            detail = _plain("; ".join(corrections))
            chips.append(f'<span class="pa-chip pa-chip-checked" title="{detail}">{_icon("rule")}Checked by code</span>')
        chips.append(f'<span class="pa-chip pa-chip-time">{message["seconds"]:.1f} s</span>')
        return f'<div class="pa-chips">{"".join(chips)}</div>'

    def show_answer(text: str, message: dict | None = None) -> None:
        message = message or {}
        body, found, sources = text.partition(SOURCES)
        st.markdown(markdown(body))
        if found:
            tiles, rest = source_tiles(sources, message.get("sources", ()))
            if tiles:
                st.markdown(tiles, unsafe_allow_html=True)
            if rest.strip():
                st.markdown(markdown(rest))
        if message.get("facts"):
            st.markdown(memory_cards(message["facts"]), unsafe_allow_html=True)
        flagged = {label: text.count(marker) for marker, label in MARKERS.items() if marker in text}
        if flagged:
            st.warning("Verification: " + ", ".join(f"{count} x {label}" for label, count in flagged.items())
                       + ". Treat the marked parts with caution.", icon=":material/report:")
        elif found:
            st.caption("No verification warnings: every link came from the research tools and no quotation was "
                       "flagged.")

    def show(message: dict) -> None:
        with st.chat_message(message["role"]):
            kind = message.get("kind", "answer")
            if message["role"] == "user":
                st.markdown(markdown(message["text"]))
                if message.get("cloud"):
                    st.caption("Chosen for the cloud: checked and asked about first")
            elif kind == "error":
                st.error(message["text"], icon=":material/error:")
            elif kind in ("help", "command"):
                st.markdown(readable(message["text"]))
            elif kind == "info":  # the page's own Markdown (the answer to "exit")
                st.markdown(message["text"])
            else:
                show_answer(message["text"], message)
            for note in message.get("notes", ()):
                st.caption(note)
            if message["role"] == "assistant" and "seconds" in message:
                st.markdown(reply_chips(message), unsafe_allow_html=True)

    def activity(progress: backend.Progress) -> None:
        """What the agent is doing, as a reply in progress: a status line with a live timer and, during
        research, the steps finished so far and the current one; then how long a request may take."""
        if progress.done:
            head = "Researching"
            steps = "".join(task_row(step) for step in progress.done[-6:])
            now = _LAST_URL.sub("", progress.stage)  # the page it read is already listed above
            if progress.stage == progress.done[-1]:  # just searched: the model now decides what to do next
                now = "Thinking with the local model..." if provider.is_local else "Thinking..."
            timeline = (f'<ol class="pa-steps">{steps}<li class="pa-step-now"><span class="pa-step-title">'
                        f'{_plain(now)}</span></li></ol>')
        else:
            head, timeline = progress.stage, ""
        # the dots while a model has not written its first word; code-handled requests take a moment at most
        dots = '<span class="pa-dots" aria-hidden="true"><i></i><i></i><i></i></span>' if progress.model else ""
        with st.chat_message("assistant"), st.container(key="activity"):
            st.markdown(
                f'<div class="pa-activity"><div class="pa-activity-head"><span class="pa-shimmer">'
                f'{_plain(head)}</span>{dots}<span class="pa-timer">{progress.seconds:.0f} s</span></div>'
                f'{timeline}</div>', unsafe_allow_html=True)
            if progress.model and profile.activity_caption:
                st.caption(profile.activity_caption)

    @st.fragment(run_every=0.5)
    def live_status() -> None:
        """Refreshes twice a second while a request runs: the reply as it streams, or what the agent is doing."""
        if worker.ready.is_set() and not worker.busy:
            st.rerun()  # finished: redraw the whole page with the answer
        question = worker.pending_confirmation()
        if question:  # the approval card: the agent's question, the two answers, and what silence means
            with st.chat_message("assistant"), st.container(key="approval"):
                st.markdown(f'<div class="pa-approval-head">{_icon("front_hand")}<span>Needs your OK</span></div>'
                            f'<div class="pa-approval-question">{_plain(question)}</div>', unsafe_allow_html=True)
                with st.container(horizontal=True, horizontal_alignment="right", key="approval_actions"):
                    if st.button("Yes, go ahead", type="primary", key="confirm_yes"):
                        worker.answer_confirmation(True)
                    if st.button("No", key="confirm_no"):
                        worker.answer_confirmation(False)
                st.caption(f"Nothing changes unless you click Yes. No answer within "
                           f"{backend.CONFIRM_TIMEOUT_S // 60} minutes counts as No.")
            return
        progress = worker.progress()
        if progress and progress.text:  # a streamed reply
            with st.chat_message("assistant"), st.container(key="stream"):
                st.markdown(streamed(state, progress.request, progress.text), unsafe_allow_html=True)
                st.caption(f"Writing ({progress.seconds:.0f} s)")
        elif progress:
            activity(progress)
        elif not worker.ready.is_set():
            st.info(profile.starting_text, icon=":material/hourglass_top:")

    def send(text: str, cloud: bool = False, backup: bool = False) -> None:
        """Show the person's message and hand it to the worker; an exit word is answered on the page. cloud: this
        one message goes through the privacy gateway; backup: the same, to the backup model. The choice goes back
        to Local for the next one."""
        if " ".join(text.lower().split()) in EXIT_WORDS:
            state.messages += [{"role": "user", "text": text},
                               {"role": "assistant", "kind": "info", "text": profile.stop_help}]
        elif (worker.submit(text, backup=True) if backup else
              worker.submit(text, cloud=True) if cloud else worker.submit(text)):
            state.messages.append({"role": "user", "text": text, "cloud": cloud or backup})
        if cloud or backup:
            state.reset_mode = True  # applied before the selector is drawn again: one message at a time

    def prefill(text: str) -> None:
        state.composer = text  # Streamlit puts it in the message box; nothing is sent until the person does

    # One look at the worker for the whole redraw, taken before its results are collected. The worker queues a
    # result before it turns idle, so idle here means the result is collected just below; busy means the live
    # status runs and redraws the page once the request is done. Looking again later could see a request that
    # finished in between: no reply shown, no live status, and a disabled message box until the next click (a
    # 0.1 s reply from code hit this in the sandbox UI on 2026-10-29).
    ready, busy = worker.ready.is_set(), worker.busy
    for result in worker.results():
        state.messages.append({"role": "assistant", "kind": result.reply.kind, "text": result.reply.text,
                               "seconds": result.seconds, "notes": list(result.notes), "route": result.route,
                               "corrections": list(result.corrections), "sources": list(result.sources),
                               "facts": list(result.facts), "request": result.request, "model": result.model})
    idle = ready and not busy and not worker.unavailable

    def new_chat() -> None:
        """A fresh chat in this tab: a new session and an empty screen. The chat before it stays in the sidebar's
        Chats, to open again; the stored to-dos and notes (and, in the private app, memories) are not touched."""
        state.worker.stop()
        state.worker = profile.start_worker(state)
        state.chat_id = max(state.chats) + 1
        state.messages = state.chats[state.chat_id] = []

    def open_chat(chat_id: int) -> None:
        """Show an earlier chat of this tab again, as it was. Only while nothing is running (the buttons are
        disabled otherwise), so a reply can never land in another chat."""
        state.chat_id, state.messages = chat_id, state.chats[chat_id]

    def toggle(name: str) -> None:
        state[name] = not state.get(name, name == "chats_open")

    # --- sidebar (after beautifului.dev's sidebar nav): the product, the nav, this chat's questions with a
    # gliding hover and a search, then readiness and settings ----------------------------------------------
    with st.sidebar:
        with st.container(key="brand"):
            st.header(profile.brand)
        st.button("New chat", key="nav_new", icon=":material/edit_square:", type="tertiary", width="stretch",
                  disabled=not idle or not state.messages, on_click=new_chat, help=profile.new_chat_help)
        current = state.get("view") or "chat"  # the open view is the one highlighted in the nav
        with st.container(key="nav_chat" if current == "chat" else "nav_chat_idle"):
            st.markdown(":material/forum: Chat")
        for key, icon, label, request in profile.shortcuts:
            if request != "help" and not worker.has_command(request):
                continue
            if st.button(label, key=key, icon=icon, type="tertiary", width="stretch", disabled=not idle):
                send(request)
                st.rerun()
        st.button("Tasks", key="nav_tasks", icon=":material/checklist_rtl:", width="stretch",
                  type="secondary" if current == "tasks" else "tertiary",
                  on_click=lambda: state.update(view="chat" if state.get("view") == "tasks" else "tasks"),
                  help="Multi-step tasks: see the plan, approve it, follow its progress")
        views = profile.views(state)
        for key, icon, label, about in views:  # G3.5: memory, usage, account
            st.button(label, key=f"nav_{key}", icon=icon, width="stretch", help=about,
                      type="secondary" if current == key else "tertiary",
                      on_click=lambda k=key: state.update(view="chat" if state.get("view") == k else k))

        # This tab's chats, newest first; an empty chat is not listed (it is the one on screen)
        chats = [(cid, msgs) for cid, msgs in sorted(state.chats.items(), reverse=True) if msgs]
        chats_open = state.get("chats_open", True)
        with st.container(key="chats_head", horizontal=True, vertical_alignment="center"):
            st.button(f"Chats ({len(chats)})", key="chats_toggle", type="tertiary", on_click=toggle,
                      args=("chats_open",), icon=":material/expand_more:" if chats_open else ":material/chevron_right:")
            st.button("Search", key="chats_search", type="tertiary", icon=":material/search:", on_click=toggle,
                      args=("chats_searching",), disabled=not chats, help="Search this tab's chats")
        if chats_open:
            wanted = ""
            if state.get("chats_searching") and chats:
                wanted = st.text_input("Search chats", key="chats_filter", placeholder="Search chats",
                                       label_visibility="collapsed").strip().casefold()
            shown = [(cid, msgs) for cid, msgs in chats
                     if not wanted or any(wanted in m["text"].casefold() for m in msgs)][:RECENT_MAX]
            with st.container(key="chats"):
                if not chats:
                    st.caption("Your chats in this tab appear here, newest first.")
                elif not shown:
                    st.caption("No chat matches.")
                for i, (cid, msgs) in enumerate(shown):
                    with st.container(key=f"chatrow_{i}"):  # a row: opens that chat; the open one is highlighted
                        st.button(_escape(chat_title(msgs)), key=f"chatrow_btn_{i}", width="stretch",
                                  type="secondary" if cid == state.chat_id else "tertiary",
                                  on_click=open_chat, args=(cid,), disabled=not idle or cid == state.chat_id,
                                  help="This chat" if cid == state.chat_id else "Open this chat")
        # The foot: one status line, problems in full, and everything else folded away
        with st.container(key="sidebar_foot"):
            who = profile.identity(state)
            if who:
                st.caption(f":material/account_circle: Signed in as {_escape(who)}")
            status = profile.health(state)
            if status.ready:
                st.success(profile.ready_label(), icon=":material/check_circle:")
            for problem in status.problems:
                st.error(problem)
            for warning in status.warnings:
                st.warning(warning)
            with st.expander("Settings and help", icon=":material/tune:"):
                profile.settings_panel(state, state.worker, idle)

    if state.get("view") == "tasks":  # G2.8: the Tasks view instead of the conversation; the chat is kept
        from personal_agent.ui.tasks import render_tasks
        render_tasks(profile.task_service(state), state, lambda: state.update(view="chat"))
        return
    if state.get("view") in {key for key, *_ in views}:  # G3.5: one of the profile's views; the chat is kept
        profile.render_view(state.view, state, idle, lambda: state.update(view="chat"))
        return

    # --- top bar ----------------------------------------------------------------------------------------
    with st.container(key="topbar"):
        title, actions = st.columns([3, 2], vertical_alignment="center")
        if state.messages:  # the welcome's greeting is the screen's h1 until the conversation starts
            title.markdown("# Chat")
        with actions, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            text, icon, color = profile.badge(status.ready)
            st.badge(text, icon=icon, color=color)
            if st.button("?", key="help", help="What I can do, and the commands", disabled=not idle):
                send("help")
                st.rerun()

    # --- the conversation (this chat's questions are listed in the sidebar) -----------------------------
    with st.container(key="chat"):
        if not state.messages:
            with st.container(key="welcome"):
                st.title(profile.welcome_title)
                st.markdown(profile.welcome_text())
                if profile.notice:
                    st.info(profile.notice, icon=":material/science:")
                with st.container(key="cards"):
                    cards = profile.cards
                    for row in (cards[:2], cards[2:]):
                        for column, (key, icon, label, about, start) in zip(st.columns(2), row):
                            with column, st.container(key=f"tile_{key}"):  # the whole tile is the button
                                st.button(label, key=f"card_{key}", icon=icon, width="stretch", on_click=prefill,
                                          args=(start,))
                                st.caption(about)
        for message in state.messages:
            show(message)

        if worker.unavailable:
            st.error(f"The chat cannot start: {worker.unavailable}", icon=":material/error:")
            if st.button("Try again", key="retry"):
                worker.stop()
                state.worker = profile.start_worker(state)
                state.pop("health", None)
                st.rerun()
        elif busy or not ready:  # the same look as above, never a second one
            live_status()

        # A cloud message that was kept local, not approved or failed: answering it here is the person's choice.
        last = state.messages[-1] if state.messages else None
        if (idle and last and last["role"] == "assistant" and last.get("route") == "cloud"
                and last.get("kind") != "answer" and last.get("request")):
            if st.button("Answer on this computer", key="answer_locally", icon=":material/computer:",
                         help="Send the same message to the local model. Nothing goes to the cloud."):
                send(last["request"])
                st.rerun()

        with st.container(key="composer_box"):
            cloud_provider = profile.cloud
            mode = LOCAL_MODE
            if cloud_provider is not None:
                if state.pop("reset_mode", False):
                    state.mode = LOCAL_MODE  # the cloud is chosen per message, never left on
                backup_provider = profile.backup
                modes = [LOCAL_MODE, CLOUD_MODE] + ([BACKUP_MODE] if backup_provider is not None else [])
                mode = st.segmented_control(
                    "Where to answer", modes, default=LOCAL_MODE, key="mode", disabled=not idle,
                    label_visibility="collapsed", help=f"Cloud sends only this message to {cloud_provider.name}, "
                    "after a privacy check and your approval." + (
                        f" Backup sends it to {model_display_name(backup_provider.model)} instead, the same way."
                        if backup_provider is not None else "")) or LOCAL_MODE
                if mode == CLOUD_MODE:
                    st.caption(f"Cloud: only this message goes to {cloud_provider.name} ({cloud_provider.model}), "
                               "after a privacy check and your approval. No memories, notes, to-dos, earlier "
                               "messages, files or tools. Personal or unclear messages stay on this computer.")
                elif mode == BACKUP_MODE and backup_provider is not None:
                    st.caption(f"Backup: only this message goes to the backup model "
                               f"{model_display_name(backup_provider.model)} ({backup_provider.name}, "
                               f"{backup_provider.model}), not the usual cloud model, after a privacy check and your "
                               "approval. Text only. No memories, notes, to-dos, earlier messages, files or tools.")
            elif profile.notice and state.messages:
                st.caption(profile.notice)
            prompt = st.chat_input("Message Personal Agent", key="composer", disabled=not idle)
            st.caption(profile.composer_caption())

    if prompt:
        send(prompt, cloud=mode == CLOUD_MODE, backup=mode == BACKUP_MODE)
        st.rerun()
