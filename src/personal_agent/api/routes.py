"""W2 routes, all read-only: health, the signed-in person, to-dos, notes, memory, usage and account.

Every data route depends on `tenant_store`, so it reads only the signed-in person's rows. Object ids in paths (a note
name) are looked up inside that tenant; another person's object behaves exactly like one that doesn't exist."""

from __future__ import annotations

import datetime

from fastapi import APIRouter, Depends, Query

from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import config, current_user, tenant_store, usage_ledger
from personal_agent.api.errors import ApiError
from personal_agent.auth import AuthUser

STAMP = "%Y-%m-%dT%H:%M:%SZ"
MAX_QUERY_CHARS = 200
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


@api.get("/me")
def me(user: AuthUser = Depends(current_user)) -> dict:
    return {"display_name": user.display_name, "email": user.email, "signed_in_at": _when(user.signed_in_at),
            "expires_at": _when(user.expires_at)}


@api.get("/todos")
def todos(include_done: bool = False, store=Depends(tenant_store)) -> dict:
    return {"todos": [{"id": t.id, "title": t.title, "done": t.done, "created_at": t.created_at,
                       "completed_at": t.completed_at} for t in store.list_todos(include_done=include_done)]}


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

    out = {"model": cfg.model_name, "provider": f"{cfg.provider_name} (cloud)", "limits": None, "today": None,
           "calls_today": 0, "blocked_today": 0, "unavailable": False}
    ledger = usage_ledger(cfg)
    if ledger is not None:
        limits = cfg.usage.user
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


@api.get("/account")
def account(user: AuthUser = Depends(current_user), store=Depends(tenant_store),
            cfg: ApiConfig = Depends(config)) -> dict:
    facts = turns = None
    try:
        facts, turns = store.count_facts(), store.count_turns()
    except Exception:
        pass
    return {**me(user), "model": cfg.model_name, "provider": cfg.provider_name,
            "where": "Runs in the cloud: the hosted app has no local model", "data_location": DATA_LOCATION,
            "memory_facts": facts, "history_messages": turns}
