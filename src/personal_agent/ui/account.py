"""G3.5: a signed-in person's own views beside the chat and Tasks (docs/g3.5-streamlit-application.md): their memory,
their usage, and their account.

Each view draws only what it is handed: the person's own memory service, their own usage numbers, their own account.
Nothing here reads another person's data, caches anything (no st.cache_data or st.cache_resource: Streamlit shares
those between every session of the server), or takes an identity from the browser. Every list is read afresh on each
draw, so a second tab or a restart shows the same thing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import streamlit as st

MEMORY_LIST_MAX = 200  # facts listed at once (newest first); a search narrows it down
DELETE_WORD = "DELETE"  # typed to confirm deleting an account


def _header(title: str, on_back, key: str) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header(title)
        st.button("Back to chat", key=f"{key}_back", icon=":material/forum:", on_click=on_back)


# --- memory ---

def _forget(service, fact_id: int, state) -> None:
    outcome = service.forget(fact_id)
    state.memory_notice = outcome.message.split(". ")[0] + "." if outcome.fact is not None else outcome.message
    state.memory_confirm = None


def render_memory(service, state, idle: bool, on_back, cloud_note: str) -> None:
    """The person's saved facts: list, search, delete (after a second click). service: their MemoryService, or None
    while the chat is starting."""
    _header("Memory", on_back, "memory")
    st.caption(cloud_note)
    if service is None:
        st.info("Your memory is available once the chat has started.")
        return
    if state.get("memory_notice"):
        st.success(state.pop("memory_notice"), icon=":material/check_circle:")
    query = st.text_input("Search your memory", key="memory_search", placeholder="Search your saved facts").strip()
    facts = service.search(query, 50) if query else service.list(limit=MEMORY_LIST_MAX)
    if not facts:
        st.caption("No saved fact matches." if query else
                   "Nothing saved yet. Say \"remember that ...\" in the chat to save a fact.")
        return
    st.caption(f"{len(facts)} saved fact{'s' if len(facts) != 1 else ''}"
               + (" matching your search" if query else "") + ". Only you can see them.")
    confirm = state.get("memory_confirm")
    for fact in facts:
        with st.container(border=True, key=f"memory_fact_{fact.id}"):
            st.markdown(f"**#{fact.id}** · {fact.category}")
            st.text(fact.content)  # plain text: a saved fact is never read as Markdown or HTML
            st.caption(f"Saved {fact.created_at[:16].replace('T', ' ')}"
                       + (f" · from {fact.source}" if fact.source else ""))
            if confirm == fact.id:
                st.warning("Delete this fact for good? It is never shown or used again.")
                cols = st.columns(2)
                cols[0].button("Yes, delete it", key=f"memory_yes_{fact.id}", type="primary", disabled=not idle,
                               on_click=_forget, args=(service, fact.id, state))
                cols[1].button("Keep it", key=f"memory_no_{fact.id}",
                               on_click=lambda: state.update(memory_confirm=None))
            else:
                st.button("Delete", key=f"memory_del_{fact.id}", icon=":material/delete:", disabled=not idle,
                          on_click=lambda fid=fact.id: state.update(memory_confirm=fid),
                          help="Asks once more before deleting")


# --- usage ---

@dataclass(frozen=True)
class UsageSummary:
    """One person's usage, as their usage view shows it. Only their own numbers and the limits that apply to them:
    never the shared totals, another person's numbers or a secret."""
    model: str  # the model's name, as people read it
    provider: str  # where it runs, e.g. "Groq (cloud)"
    session_left: int | None = None  # this browser session's messages left (the hosted app's own limit)
    session_limit: int | None = None
    limits: object | None = None  # usage_controls.UserLimits, when per-person limits are on
    today: object | None = None  # usage_controls.Totals: the person's own totals today
    calls_today: int = 0  # model calls recorded today (any outcome)
    blocked_today: int = 0  # of those, refused by a limit or by the provider
    unavailable: bool = False  # the numbers couldn't be read


def _metric(column, label: str, used, limit, fmt: str = "{:,}") -> None:
    if limit is None:
        column.metric(label, fmt.format(used))
        return
    left = max(0, limit - used)
    column.metric(label, fmt.format(used), f"{fmt.format(left)} left of {fmt.format(limit)}", delta_color="off")


def render_usage(summary: UsageSummary, on_back) -> None:
    _header("Usage", on_back, "usage")
    st.markdown(f"**Model:** {summary.model} · **Runs on:** {summary.provider}")
    st.caption("Only one model is offered here. When a limit is reached, nothing is sent and no other model is used "
               "instead.")
    if summary.session_limit is not None:
        st.caption(f"Messages left in this browser session: {summary.session_left} of {summary.session_limit}.")
    if summary.unavailable:
        st.error("Your usage can't be read right now, so new requests are paused until it can.",
                 icon=":material/error:")
        return
    if summary.limits is None or summary.today is None:
        st.info("Per-person daily limits aren't turned on for this app. The session's message limit above and the "
                "app's shared limits still apply.", icon=":material/info:")
        return
    limits, today = summary.limits, summary.today
    st.subheader("Today (UTC)")
    row = st.columns(2)
    _metric(row[0], "Model requests", today.requests, limits.daily_requests)
    _metric(row[1], "Estimated cost (USD)", today.cost_usd, limits.daily_cost_usd, "{:.4f}")
    row = st.columns(2)
    _metric(row[0], "Input tokens", today.input_tokens, limits.daily_input_tokens)
    _metric(row[1], "Output tokens", today.output_tokens, limits.daily_output_tokens)
    st.caption(f"Model calls recorded today: {summary.calls_today}; blocked by a limit or refused by the provider: "
               f"{summary.blocked_today}.")
    st.caption(f"Other limits: {limits.max_concurrent} request{'s' if limits.max_concurrent != 1 else ''} at a time; "
               f"answers of up to {limits.max_output_tokens:,} tokens per model call. Limits start again at midnight "
               "UTC. The cost is an estimate, not a bill.")


# --- account ---

@dataclass(frozen=True)
class AccountInfo:
    display_name: str
    email: str
    signed_in_at: str
    expires_at: str
    model: str
    provider: str
    where: str  # local or cloud, in words
    data_location: str  # where their data is kept, in words
    memory_facts: int | None = None
    history_turns: int | None = None
    usage_line: str = ""


def render_account(info: AccountInfo, state, idle: bool, on_back, *, sign_out: Callable[[], None],
                   export: Callable[[], bytes] | None, clear_history: Callable[[], int] | None,
                   delete_account: Callable[[], None] | None) -> None:
    _header("Account", on_back, "account")
    st.subheader("You")
    st.markdown(f"**{info.display_name}**" + (f" · {info.email}" if info.email and info.email != info.display_name
                                              else ""))
    st.caption(f"Signed in {info.signed_in_at}; this sign-in lasts until {info.expires_at}.")
    st.button("Sign out", key="account_sign_out", icon=":material/logout:", on_click=sign_out)

    st.subheader("Model and privacy")
    st.markdown(f"**Model:** {info.model} on {info.provider} · **{info.where}**")
    st.caption("This is the only model offered here, so there is nothing to choose: no other model or provider is "
               "ever used instead, even when a limit is reached.")
    st.caption(info.data_location)

    st.subheader("Memory and history")
    parts = []
    if info.memory_facts is not None:
        parts.append(f"{info.memory_facts} saved fact{'s' if info.memory_facts != 1 else ''}")
    if info.history_turns is not None:
        parts.append(f"{info.history_turns} chat message{'s' if info.history_turns != 1 else ''} in your history")
    if parts:
        st.caption(" · ".join(parts) + ". See and delete facts under Memory.")
    if clear_history is not None:
        if state.get("account_clear_confirm"):
            st.warning("Delete your whole chat history? Saved facts, notes, to-dos and tasks stay.")
            cols = st.columns(2)
            if cols[0].button("Yes, delete my history", key="account_clear_yes", type="primary", disabled=not idle):
                removed = clear_history()
                state.account_clear_confirm = False
                state.account_notice = f"Deleted {removed} chat message{'s' if removed != 1 else ''}."
                st.rerun()
            cols[1].button("Keep it", key="account_clear_no",
                           on_click=lambda: state.update(account_clear_confirm=False))
        else:
            st.button("Delete my chat history", key="account_clear", icon=":material/history:", disabled=not idle,
                      on_click=lambda: state.update(account_clear_confirm=True))
    if state.get("account_notice"):
        st.success(state.pop("account_notice"), icon=":material/check_circle:")

    st.subheader("Usage")
    st.caption(info.usage_line or "See Usage for your requests, tokens and limits today.")

    st.subheader("Your data")
    if export is not None:
        st.download_button("Download my data", data=export, file_name="personal-agent-my-data.zip",
                           mime="application/zip", key="account_export", icon=":material/download:",
                           disabled=not idle,
                           help="Your to-dos, notes, saved facts, chat history and settings as a zip file.")
    if delete_account is not None:
        with st.expander("Delete my account", icon=":material/warning:"):
            st.write("This deletes everything kept under your account: chat history, saved facts, notes, to-dos, "
                     "tasks, settings and usage records. It can't be undone. Download your data first if you want "
                     "a copy.")
            typed = st.text_input(f"Type {DELETE_WORD} to confirm", key="account_delete_word")
            if st.button("Delete my account", key="account_delete", type="primary",
                         disabled=not idle or typed.strip() != DELETE_WORD, icon=":material/delete_forever:"):
                delete_account()  # signs the person out; the page then shows the sign-in view
                st.rerun()


__all__ = ["AccountInfo", "UsageSummary", "render_account", "render_memory", "render_usage"]
