"""W2 routes: health, the signed-in person, to-dos, notes, memory and usage (the account is W6's api/account.py). All
read-only except the to-do list's three actions (add, mark done, delete), which the To-dos page uses.

Every data route depends on `tenant_store`, so it reads only the signed-in person's rows. Object ids in paths (a note
name) are looked up inside that tenant; another person's object behaves exactly like one that doesn't exist."""

from __future__ import annotations

import datetime

from fastapi import APIRouter, Depends, Query, Response
from pydantic import BaseModel, ConfigDict, Field

from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import config, current_user, tenant_store, usage_ledger
from personal_agent.api.errors import ApiError
from personal_agent.api.guests import is_guest
from personal_agent.auth import AuthUser
from personal_agent.todos import MAX_TITLE_CHARS, TodoError

STAMP = "%Y-%m-%dT%H:%M:%SZ"
MAX_QUERY_CHARS = 200
# A demo account's list, done ones included: the page's actions ask no model and cost nothing, so they take none of the
# day's messages; this bounds what one demo can store.
MAX_GUEST_TODOS = 50
TOO_MANY_TODOS = "A demo account can keep 50 to-dos. Delete some to add more."
DATA_LOCATION = ("Your chats, saved facts, notes, to-dos, tasks and settings are kept in the app's database under your "
                 "account, separate from everyone else's.")

health = APIRouter()
api = APIRouter(prefix="/api")


@health.get("/healthz")
def healthz() -> dict:
    """Liveness only: no database call, no personal data, no configuration detail."""
    return {"status": "ok"}


def _when(value: datetime.datetime) -> str:
    return value.astimezone(datetime.timezone.utc).strftime(STAMP)


def where_answered(cfg: ApiConfig) -> dict:
    """For the page's own words: sent only when a local model answers (otherwise as before: Groq, in the cloud)."""
    return {"local_model": True} if cfg.local_model else {}


@api.get("/me")
def signed_in_person(user: AuthUser = Depends(current_user), cfg: ApiConfig = Depends(config)) -> dict:
    return {**me(user), **where_answered(cfg)}


def me(user: AuthUser) -> dict:
    out = {"display_name": user.display_name, "email": user.email, "signed_in_at": _when(user.signed_in_at),
           "expires_at": _when(user.expires_at)}
    if is_guest(user):  # the page shows that this is a temporary demo account
        out["guest"] = True
    return out


def _todo(t) -> dict:
    return {"id": t.id, "title": t.title, "done": t.done, "created_at": t.created_at, "completed_at": t.completed_at}


@api.get("/todos")
def todos(include_done: bool = False, store=Depends(tenant_store)) -> dict:
    return {"todos": [_todo(t) for t in store.list_todos(include_done=include_done)]}


class TodoIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # an owner or an id in the body is refused
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS)


def _on_one(action, todo_id: int):
    """An action on one of this person's to-dos: another person's number behaves like one that doesn't exist."""
    try:
        return action(todo_id)
    except TodoError:
        raise ApiError(404, "not_found", "No such to-do.") from None


@api.post("/todos", status_code=201)
def add_todo(body: TodoIn, user: AuthUser = Depends(current_user), store=Depends(tenant_store)) -> dict:
    if is_guest(user) and len(store.list_todos(include_done=True)) >= MAX_GUEST_TODOS:
        raise ApiError(429, "guest_limit", TOO_MANY_TODOS)
    try:
        return _todo(store.add_todo(body.title))
    except TodoError as exc:  # an empty or unusable title, in words that are safe to show
        raise ApiError(422, "invalid_request", str(exc)) from None


@api.post("/todos/{todo_id}/complete")
def complete_todo(todo_id: int, store=Depends(tenant_store)) -> dict:
    return _todo(_on_one(store.complete_todo, todo_id))


@api.delete("/todos/{todo_id}", status_code=204)
def delete_todo(todo_id: int, store=Depends(tenant_store)) -> Response:
    _on_one(store.delete_todo, todo_id)
    return Response(status_code=204)


@api.get("/notes")
def notes(store=Depends(tenant_store)) -> dict:
    return {"notes": store.list_notes()}


@api.get("/notes/{name}")
def note(name: str, store=Depends(tenant_store)) -> dict:
    from personal_agent.notes import NoteError

    try:
        return {"name": name, "content": store.read_note(name)}
    except NoteError:  # missing, another person's, or an invalid name: all look the same
        raise ApiError(404, "not_found", "No note with that name.") from None


def _fact(f) -> dict:
    return {"id": f.id, "content": f.content, "category": f.category, "source": f.source,
            "created_at": f.created_at, "updated_at": f.updated_at}


@api.get("/memory")
def memory(q: str | None = Query(default=None, max_length=MAX_QUERY_CHARS), store=Depends(tenant_store)) -> dict:
    facts = store.search_facts(q, limit=50) if q and q.strip() else store.list_facts()
    return {"facts": [_fact(f) for f in facts], "total": store.count_facts()}


def _usage(user: AuthUser, store, cfg: ApiConfig) -> dict:
    from personal_agent.usage_controls import UsageRefused

    where = "this demo's computer" if cfg.local_model else "cloud"
    out = {"model": cfg.model_name, "provider": f"{cfg.provider_name} ({where})", "limits": None, "today": None,
           "calls_today": 0, "blocked_today": 0, "unavailable": False}
    ledger = usage_ledger(cfg)
    if ledger is not None:
        limits = (cfg.guest.policy if cfg.guest is not None and is_guest(user) else cfg.usage).user
        out["limits"] = {"daily_requests": limits.daily_requests, "daily_input_tokens": limits.daily_input_tokens,
                         "daily_output_tokens": limits.daily_output_tokens, "daily_cost_usd": limits.daily_cost_usd}
        try:
            today = ledger.today(user.tenant.id)
            out["today"] = {"requests": today.requests, "input_tokens": today.input_tokens,
                            "output_tokens": today.output_tokens, "cost_usd": round(today.cost_usd, 6)}
        except (UsageRefused, Exception):
            out["unavailable"] = True
    try:
        records = store.usage(datetime.datetime.now(datetime.timezone.utc).date())
        out["calls_today"] = len(records)
        out["blocked_today"] = sum(r.outcome in ("budget", "refused") for r in records)
    except Exception:
        out["unavailable"] = True
    return out


@api.get("/usage")
def usage(user: AuthUser = Depends(current_user), store=Depends(tenant_store), cfg: ApiConfig = Depends(config)) -> dict:
    return _usage(user, store, cfg)
