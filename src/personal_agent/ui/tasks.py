"""G2.8: the Tasks view, beside the chat in both apps. Everything it shows is read from the task store on every
draw (TaskService), so a redraw, a second tab or a restart shows the same thing; Streamlit's session state only
remembers which task is open and the request being turned into a task.

A request becomes a plan (the permission preview); nothing runs until the person approves it here. Steps that ask on
their own get Yes/No buttons when they are reached. Running happens on the service's own thread; the open task
redraws itself every two seconds while it runs.
"""

from __future__ import annotations

import uuid

import streamlit as st

from personal_agent.task_service import ACTIVE, TaskService
from personal_agent.task_store import TaskStoreError, TransitionError

STATUS_ICON = {"draft": ":material/edit:", "awaiting_confirmation": ":material/approval:",
               "ready": ":material/play_circle:", "running": ":material/autorenew:",
               "waiting": ":material/pause_circle:", "completed": ":material/check_circle:",
               "partially_completed": ":material/rule:", "failed": ":material/error:",
               "cancelled": ":material/cancel:"}
STEP_ICON = {"pending": "○", "ready": "○", "awaiting_confirmation": "?", "running": "…",
             "succeeded": "✓", "failed": "✗", "skipped": "-", "cancelled": "-"}


# G3.5: the task list's groups, in this order; every status is in exactly one
GROUPS = (("Needs your approval", lambda t: t.status == "awaiting_confirmation"),
          ("Active", lambda t: t.status in ACTIVE and t.status != "awaiting_confirmation"),
          ("Completed", lambda t: t.status in ("completed", "partially_completed")),
          ("Failed", lambda t: t.status == "failed"),
          ("Cancelled", lambda t: t.status == "cancelled"))


def _label(status: str) -> str:
    return status.replace("_", " ")


def _act(action, *args) -> None:
    """A button's action; the store's refusal is shown, never swallowed."""
    try:
        action(*args)
    except (TaskStoreError, TransitionError) as exc:
        st.session_state["task_error"] = str(exc)


def _new_task(service: TaskService, state) -> None:
    with st.form("task_new", clear_on_submit=True):
        text = st.text_input("What should I do?", key="task_request",
                             placeholder="plan my day: gym 1h, groceries 30m  ·  research X and save it in my notes")
        submitted = st.form_submit_button("Prepare the plan", icon=":material/checklist:")
    if submitted and text.strip():
        state.task_pending = {"token": uuid.uuid4().hex, "text": text.strip()}
    pending = state.get("task_pending")
    if pending:  # created once per token: a redraw before this finishes finds the same task
        try:
            task = service.start(pending["text"], pending["token"])
        except TaskStoreError as exc:
            st.error(str(exc))
            task = None
        else:
            if task is None:
                st.info("That isn't a multi-step task I can plan yet, so ask it in the chat. Tasks today: "
                        "\"plan my day: ...\" with your tasks, or \"research ... and save it in my notes\".")
            else:
                state.task_open = task.id
        state.task_pending = None


def _task_list(service: TaskService, state) -> None:
    tasks = service.tasks()
    if not tasks:
        st.caption("No tasks yet.")
        return
    for title, wanted in GROUPS:  # G3.5: what needs the person first, then what runs, then the history
        group = [t for t in tasks if wanted(t)]
        if not group:
            continue
        st.markdown(f"**{title}** ({len(group)})")
        for t in group:
            label = f"{_label(t.status).capitalize()} · {t.objective[:70]}"
            st.button(label, key=f"task_row_{t.id}", icon=STATUS_ICON.get(t.status), width="stretch",
                      type="secondary" if state.get("task_open") == t.id else "tertiary",
                      on_click=lambda tid=t.id: state.update(task_open=tid))


def _detail(service: TaskService, state) -> None:
    task_id = state.get("task_open")
    if not task_id:
        return
    try:
        view = service.view(task_id)
    except TaskStoreError:
        state.task_open = None
        return
    task = view.task
    st.subheader(task.objective)
    st.caption(f"{_label(task.status).capitalize()} · created {task.created_at}"
               + (f" · finished {task.finished_at}" if task.finished_at else "")
               + (f" · verification: {_label(task.verification)}" if task.verification else "")
               + (f" · tokens {task.tokens_used:,} of {task.limits.token_ceiling:,}"
                  if task.limits.token_ceiling else f" · tokens {task.tokens_used:,}"))
    if task.status == "awaiting_confirmation":
        st.markdown(service.preview_text(task_id))
        fingerprint = view.preview.fingerprint  # the plan on screen: approval is for exactly this
        cols = st.columns(3)
        cols[0].button("Approve", key="task_approve", type="primary", icon=":material/check:",
                       on_click=_act, args=(service.approve, task_id, fingerprint))
        cols[1].button("Reject", key="task_reject", icon=":material/close:", on_click=_act,
                       args=(service.reject, task_id))
        cols[2].button("Cancel", key="task_cancel_pre", icon=":material/cancel:", on_click=_act,
                       args=(service.cancel, task_id))
    elif task.status in ("ready", "waiting", "running"):
        cols = st.columns(2)
        cols[0].button("Run" if task.status == "ready" else "Resume", key="task_run", type="primary",
                       icon=":material/play_arrow:", disabled=service.busy,
                       on_click=lambda: service.run_in_background(task_id))
        cols[1].button("Cancel", key="task_cancel", icon=":material/cancel:", on_click=_act,
                       args=(service.cancel, task_id))
    for step in view.steps:
        line = f"{STEP_ICON.get(step.status, '')} **{step.description}** · {_label(step.status)}"
        if step.attempts > 1:
            line += f" · {step.attempts} attempts"
        if step.error_class:
            line += f" · {_label(step.error_class)}"
        st.markdown(line)
        if step.status == "awaiting_confirmation" and step.confirmation is None:
            st.warning(f"This step asks first: {step.purpose or step.description}")
            cols = st.columns(2)
            cols[0].button("Yes, do it", key=f"step_yes_{step.id}", on_click=_act,
                           args=(service.confirm_step, step.id, True))
            cols[1].button("No, skip it", key=f"step_no_{step.id}", on_click=_act,
                           args=(service.confirm_step, step.id, False))
        if step.status == "failed" and step.error_class == "interrupted" and step.effect == "unknown":
            st.warning("The app stopped while this step was running, and whether it finished can't be told. "
                       "Check, then choose.")
            cols = st.columns(2)
            cols[0].button("Run it again", key=f"step_retry_{step.id}", on_click=_act,
                           args=(service.person_retry, step.id))
            cols[1].button("Leave it", key=f"step_giveup_{step.id}", on_click=_act,
                           args=(service.give_up, step.id))
    if task.status not in ACTIVE:
        st.markdown(service.report(task_id))
        st.button("Delete this task's record", key="task_delete", icon=":material/delete:",
                  on_click=lambda: (_act(service.delete, task_id), state.update(task_open=None)),
                  help="Removes the task and its steps from your task history. Your to-dos and notes stay.")


def render_tasks(service: TaskService | None, state, on_back) -> None:
    """The Tasks view. service: None while the chat is still starting."""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.header("Tasks")
        st.button("Back to chat", key="tasks_back", icon=":material/forum:", on_click=on_back)
    if service is None:
        st.info("Tasks are available once the chat has started.")
        return
    service.recover()  # once: steps a restart cut off are decided from the stores before anything runs
    if state.get("task_error"):
        st.error(state.pop("task_error"))
    _new_task(service, state)
    _task_list(service, state)

    @st.fragment(run_every=2 if service.busy else None)
    def detail() -> None:
        _detail(service, state)

    detail()


__all__ = ["render_tasks"]
