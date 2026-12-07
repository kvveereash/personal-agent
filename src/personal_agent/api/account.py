"""W6: the signed-in person's account through the API, with the hosted app's own account logic (demo/app.py's Account
view): the counts it shows, `export_tenant` for "Download my data", `clear_history` for "Delete my chat history", and
`SqlStore.delete_account` (one transaction) for "Delete my account".

    GET    /api/account            the profile and a summary of what is stored under the account
    GET    /api/account/export     a zip of the person's own data (the hosted page's "Download my data")
    GET    /api/account/sessions   this sign-in (sessions aren't stored on the server: others can't be listed)
    POST   /api/account/logout     sign out: this session is ended and its cookies cleared
    DELETE /api/account/chats      {"confirm": "DELETE"}  delete the chat history (facts, notes, to-dos, tasks stay)
    DELETE /api/account            {"confirm": "DELETE"}  delete everything under the account, then sign out

Who: only the signed-in session (deps.current_user). Every read and every deletion goes through the person's own
`SqlStore(connector, tenant)`, so nothing can reach another person's rows; no route takes a tenant id. Destructive
routes need the typed confirmation, are refused while a reply is being written or a task runs (nothing half-saved),
and log only that they happened (with the request id) or the type of the error: never who, never content."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from personal_agent.api import session
from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import config, current_user, full_account, shared_database, tenant_store, usage_ledger
from personal_agent.api.errors import ApiError, envelope
from personal_agent.api.guests import is_guest
from personal_agent.api.routes import DATA_LOCATION, me, where_answered
from personal_agent.auth import AuthUser

log = logging.getLogger("personal_agent.api")

CONFIRM_WORD = "DELETE"  # as typed on the hosted page's "Delete my account" (ui/account.DELETE_WORD)
EXPORT_NAME = "personal-agent-my-data.zip"
CONFIRM_NEEDED = f'Type {CONFIRM_WORD} to confirm. Nothing was deleted.'
EXPORT_FAILED = "Your data can't be exported right now. Please try again later."
CLEAR_FAILED = "Your chat history couldn't be deleted right now. Nothing was deleted; please try again."
DELETE_FAILED = "Your account couldn't be deleted right now. Nothing was deleted; please try again."
SESSIONS_NOTE = ("Sign-ins aren't stored on the server: each one lives in its own browser's cookie and ends when it "
                 "expires, when that browser signs out, or when the account is deleted. So other devices' sign-ins "
                 "can't be listed or ended from here. Signing out of your Google account doesn't end them either.")


class ConfirmIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a tenant id or user id in the body is refused (422)
    confirm: str = Field(max_length=64)


def _confirmed(body: ConfirmIn) -> None:
    if body.confirm != CONFIRM_WORD:
        raise ApiError(422, "confirmation_required", CONFIRM_NEEDED)


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "?")


def _storage(store) -> dict:
    """What is kept under the account, counted from the person's own rows. None where a count can't be read."""
    out = {"memory_facts": None, "history_messages": None, "todos_open": None, "todos_done": None, "notes": None,
           "tasks": None, "tasks_open": None}
    try:
        out["memory_facts"], out["history_messages"] = store.count_facts(), store.count_turns()
        todos = store.list_todos(include_done=True)
        out["todos_open"] = sum(not t.done for t in todos)
        out["todos_done"] = sum(t.done for t in todos)
        out["notes"] = len(store.list_notes())
        tasks = store.tasks()
        out["tasks"], out["tasks_open"] = len(tasks.list_tasks()), tasks.count_active()
    except Exception:
        pass
    return out


def _drop_open_work(request: Request, tenant_id: str) -> None:
    """Close the person's open chat and task service in this process; 409 while either is working."""
    request.app.state.task_hub.drop(tenant_id)
    request.app.state.chat_hub.drop(tenant_id)


def _sign_out(request: Request, response: Response, cfg: ApiConfig) -> bool:
    """W8b: the session ended in the shared database and the cookie cleared; False when the revocation couldn't be
    recorded (the cookie is cleared anyway)."""
    if cfg.sessions is None:
        return True
    return session.end_session(request, response, secret=cfg.sessions.session_secret, max_age_s=cfg.session_max_age_s,
                               secure=cfg.sessions.secure, revocations=request.app.state.revocations)


def remove_account_data(cfg: ApiConfig, chats, tenant_id: str, store, request_id: str = "?") -> None:
    """Everything kept under one account (account deletion, and an expired demo account's removal): every row of this
    person, their tasks included, in ONE transaction (on any failure nothing is deleted, and it is raised); then their
    usage totals, chat run, task leases and content-free logs, each logged by type if it fails."""
    store.delete_account()
    try:  # usage totals are numbers under a hashed id; they also age out (UsageLedger.prune)
        ledger = usage_ledger(cfg)
        if ledger is not None:
            ledger.forget_user(tenant_id)
    except Exception as exc:
        log.warning("forgetting usage totals failed: %s (request %s)", type(exc).__name__, request_id)
    if chats.runs is not None:  # W8d: the person's shared chat-run row (their own text, briefly kept) goes too
        try:
            chats.runs.delete(tenant_id)
        except Exception as exc:
            log.warning("deleting the chat run failed: %s (request %s)", type(exc).__name__, request_id)
    try:  # W8e: the leases of the deleted tasks (task ids and times under the person's id) go too
        from personal_agent.shared_state import transaction

        with transaction(shared_database(cfg)) as conn:
            conn.execute("DELETE FROM pa_task_leases WHERE owner = ?", (tenant_id,))
    except Exception as exc:
        log.warning("deleting the task leases failed: %s (request %s)", type(exc).__name__, request_id)
    shutil.rmtree((Path(cfg.root) / "tenant-logs" / tenant_id), ignore_errors=True)  # content-free logs


router = APIRouter(prefix="/api/account")


@router.get("")
def account(user: AuthUser = Depends(current_user), store=Depends(tenant_store),
            cfg: ApiConfig = Depends(config)) -> dict:
    storage = _storage(store)
    where = ("Runs on the demo's own computer, with a local model on Ollama" if cfg.local_model else
             "Runs in the cloud: the hosted app has no local model")
    return {**me(user), **where_answered(cfg), "model": cfg.model_name, "provider": cfg.provider_name,
            "where": where, "data_location": DATA_LOCATION,
            "memory_facts": storage["memory_facts"], "history_messages": storage["history_messages"],
            "storage": storage}


@router.get("/export")
def export(request: Request, user: AuthUser = Depends(full_account), store=Depends(tenant_store)):
    from personal_agent.demo.export import export_tenant

    try:
        data = export_tenant(store)  # every read through the person's own store
    except Exception as exc:
        log.error("export failed: %s (request %s)", type(exc).__name__, _request_id(request))
        raise ApiError(503, "export_failed", EXPORT_FAILED) from None
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{EXPORT_NAME}"',
                             "Cache-Control": "no-store"})


@router.get("/sessions")
def sessions(user: AuthUser = Depends(current_user), cfg: ApiConfig = Depends(config)) -> dict:
    current = me(user)
    provider = "the temporary demo" if is_guest(user) else user.issuer.removeprefix("https://").rstrip("/")
    return {"current": {"signed_in_at": current["signed_in_at"], "expires_at": current["expires_at"],
                        "provider": provider, "ends_on_sign_out": cfg.sessions is not None},
            "others_listed": False, "others_can_be_ended": False, "note": SESSIONS_NOTE}


@router.post("/logout", status_code=204)
def logout(request: Request, cfg: ApiConfig = Depends(config)):
    """Always succeeds (signing out twice is fine). A reply or task still running finishes and is saved."""
    try:
        user = current_user(request, cfg)
    except ApiError:
        user = None
    if user is not None:
        try:
            _drop_open_work(request, user.tenant.id)
        except ApiError:
            pass  # still working: it finishes and saves; the chat closes when it has been idle long enough
    response = Response(status_code=204)
    if not _sign_out(request, response, cfg):  # cleared here, but not recorded for other workers: say so
        log.warning("sign-out not recorded (request %s)", _request_id(request))
        refused = envelope(503, "signout_not_recorded", session.NOT_RECORDED, request)
        session.clear_cookies(refused, secure=cfg.sessions.secure if cfg.sessions else False)
        return refused
    return response


@router.delete("/chats")
def delete_chats(body: ConfirmIn, request: Request, user: AuthUser = Depends(full_account),
                 store=Depends(tenant_store)) -> dict:
    _confirmed(body)
    request.app.state.chat_hub.forget_replies(user.tenant.id)  # 409 while a reply is being written
    try:
        removed = store.clear_history()  # one statement, in one transaction: all of the history or none of it
    except Exception as exc:
        log.error("clearing chat history failed: %s (request %s)", type(exc).__name__, _request_id(request))
        raise ApiError(503, "delete_failed", CLEAR_FAILED) from None
    log.info("chat history cleared (request %s)", _request_id(request))
    return {"deleted_messages": removed}


@router.delete("", status_code=204)
def delete_account(body: ConfirmIn, request: Request, user: AuthUser = Depends(full_account),
                   store=Depends(tenant_store), cfg: ApiConfig = Depends(config)):
    _confirmed(body)
    tenant_id = user.tenant.id
    _drop_open_work(request, tenant_id)  # nothing of this person runs while their data goes (409 if it does)
    try:
        remove_account_data(cfg, request.app.state.chat_hub, tenant_id, store, _request_id(request))
    except Exception as exc:
        log.error("account deletion failed: %s (request %s)", type(exc).__name__, _request_id(request))
        raise ApiError(503, "delete_failed", DELETE_FAILED) from None
    log.info("account deleted (request %s)", _request_id(request))
    response = Response(status_code=204)
    if cfg.sessions is not None:
        try:  # W8b: every session of this person issued before now ends, on every worker and device
            request.app.state.revocations.end_all(tenant_id, cfg.session_max_age_s)
        except session.RevocationUnavailable:
            log.warning("ending the deleted account's sessions failed (request %s)", _request_id(request))
    if not _sign_out(request, response, cfg):  # this session ends here too; the browser's cookie is cleared
        log.warning("sign-out after deletion not recorded (request %s)", _request_id(request))
    return response
