"""W4: chat through the API, on the hosted app's own engine.

Each signed-in person gets one chat at a time: a `ChatWorker` (ui/worker.py, the thread the Streamlit app uses) that
builds and owns a `DemoChatSession` (demo/session.py) on that person's store in the shared database. So every message
goes through exactly what the hosted app does, in the same order: help, input length, personal data, the session's
quota, the app-wide concurrency limit, the person's usage limits (G3.4), the daily budget; inside, every model call
is checked again against the person's and the shared limits and the G0.3 per-minute budget, tried once, never on
another model. The engine saves the exchange to the person's history and records their usage on its own thread.

    POST /api/chat/messages   {"text": ...}  -> a Server-Sent Events stream: start, status, delta|replace, confirm,
                                                done (the reply, final and authoritative). delta/replace are the
                                                reply so far, read every POLL_S: a reply that finishes between two
                                                reads arrives in done alone, and the engine's checks may change the
                                                text after streaming, so a client shows done's text in the end.
    POST /api/chat/confirm    {"answer": true|false}  -> answers the question a "confirm" event asked
    GET  /api/chat            -> this chat's state: busy, a pending question, the latest reply (after a disconnect)
    POST /api/chat/new        -> a fresh chat (history, to-dos, notes and memories stay; so does the message count)
    GET  /api/chat/history    -> the person's saved conversations, newest last

Who is chatting comes only from the signed-in session (deps.current_user); the request body has one field, `text`.
The stream only reads the worker: a browser that disconnects stops reading, while the engine finishes the message,
saves it and settles its usage exactly as if the reply had been read. The reply is then waiting in GET /api/chat."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import _connector, current_user, tenant_store, usage_ledger
from personal_agent.api.errors import ApiError
from personal_agent.auth import AuthUser

IDLE_S = 30 * 60  # a chat nobody used for this long is closed (its history is already saved)
MAX_CHATS = 32  # chats open at once in this process: each holds one thread
START_TIMEOUT_S = 60.0
POLL_S = 0.05
HEARTBEAT_S = 15.0
MAX_BODY_CHARS = 20_000  # far above the hosted limit (the engine refuses long messages itself, for free)
HISTORY_EXCHANGES, HISTORY_CHATS = 100, 10  # as the hosted page lists earlier chats

BUSY_SELF = "Your previous message is still being answered. Wait for it, or answer its question, then send again."
FULL = "The app is busy with other people's chats right now. Please try again in a minute. Nothing was sent."
UNAVAILABLE = "The chat can't start right now. Nothing was sent; please try again later."
NOTHING_PENDING = "There is no question waiting for an answer."


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a tenant id, user id or model choice in the body is refused (422)
    text: str = Field(min_length=1, max_length=MAX_BODY_CHARS)


class ConfirmIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: bool


def result_payload(result) -> dict:
    """What a client sees of a finished message: the reply as the hosted app shows it, how it was answered, and its
    context cards. Never the request's tool arguments, raw model output or a provider's own error text."""
    reply = result.reply
    return {"kind": reply.kind, "text": reply.text, "route": result.route, "model": result.model,
            "seconds": round(result.seconds, 2), "notes": list(result.notes),
            "sources": [{"title": s["title"], "url": s["url"], "excerpt": s["excerpt"]} for s in result.sources],
            "facts": [{"id": f["id"], "category": f["category"], "text": f["text"]} for f in result.facts]}


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


@dataclass
class Chat:
    """One person's open chat. `last` keeps the latest finished reply for a client that stopped reading."""
    tenant_id: str
    worker: object
    quota: object
    used: float
    last: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def chat_id(self) -> str:
        session = self.worker.session
        return session.session_id if session is not None else ""

    def take_results(self) -> dict | None:
        """The worker's finished replies, kept as `last`; returns the newest one taken now, if any."""
        newest = None
        for result in self.worker.results():
            newest = self.last = result_payload(result)
        return newest

    def shown(self, text: str) -> str:
        """A partial reply in the hosted app's words, with any key value removed (the final reply already is)."""
        from personal_agent.chat import redact

        session = self.worker.session
        if session is None:
            return ""
        hosted = getattr(session, "_hosted", None)
        return redact(hosted(text) if hosted is not None else text, session.secrets)


class ChatHub:
    """Every open chat of this process, by tenant id, with the limits all of them share: the app's daily message
    budget, its concurrency limit and the per-minute token budget (the same files the Streamlit app uses under the
    same root), and the shared usage ledger."""

    def __init__(self, cfg: ApiConfig, *, idle_s: float = IDLE_S, max_chats: int = MAX_CHATS,
                 clock=time.monotonic):
        from personal_agent.demo.limits import Concurrency, DailyLedger

        self.cfg, self.idle_s, self.max_chats, self._clock = cfg, idle_s, max_chats, clock
        self.ledger = DailyLedger(Path(cfg.root) / "usage.json", cfg.limits.daily_budget)
        self.concurrency = Concurrency(cfg.limits.max_concurrent)
        self._chats: dict[str, Chat] = {}
        self._lock = threading.Lock()
        self._budget_on = False

    # --- building a person's chat ---

    def _token_budget(self) -> None:
        """G0.3: every Groq call must fit the shared per-minute budget before it is sent (as on the hosted page)."""
        if self._budget_on:
            return
        from personal_agent import budget
        from personal_agent.demo.config import demo_provider

        budget.enable(budget.TokenBudget(Path(self.cfg.root) / "tokens.json", self.cfg.limits.tokens_per_minute,
                                         primary_model=demo_provider().litellm_model, admission=True))
        self._budget_on = True

    def _session_factory(self, user: AuthUser, quota):
        from personal_agent.demo.session import DemoChatSession
        from personal_agent.sql_store import SqlStore
        from personal_agent.tenant_storage import storage_for

        cfg, tenant = self.cfg, user.tenant
        try:
            store = SqlStore(_connector(cfg), tenant)
        except Exception:
            raise ApiError(503, "data_unavailable", "Your data can't be opened right now. Nothing was changed.") \
                from None
        usage = None
        if cfg.usage is not None:
            from personal_agent.demo.config import demo_provider
            from personal_agent.usage_controls import UsageScope, provider_of

            usage = UsageScope(user_id=tenant.id, provider=provider_of(demo_provider().litellm_model)[0],
                               ledger=usage_ledger(cfg), policy=cfg.usage, record=store.record_usage)
        logs = (Path(cfg.root) / "tenant-logs" / tenant.id).resolve()  # content-free logs, as on the hosted app
        logs.mkdir(parents=True, exist_ok=True)
        storage, limits, ledger, concurrency = storage_for(store), cfg.limits, self.ledger, self.concurrency
        return lambda confirm, write: DemoChatSession(logs, confirm, write, limits, quota, ledger, concurrency,
                                                      storage=storage, usage=usage)

    def _new_chat(self, user: AuthUser, quota=None) -> Chat:
        from personal_agent.demo.limits import SessionQuota
        from personal_agent.ui.worker import ChatWorker

        quota = quota or SessionQuota(self.cfg.limits.max_messages_per_session)
        worker = ChatWorker(self._session_factory(user, quota))
        return Chat(user.tenant.id, worker, quota, self._clock())

    def _evict_idle(self) -> None:
        """Close chats left idle too long (called with the hub lock held)."""
        now = self._clock()
        for tenant_id, chat in list(self._chats.items()):
            if now - chat.used >= self.idle_s and not chat.worker.busy:
                chat.worker.stop()
                del self._chats[tenant_id]

    def get(self, user: AuthUser) -> Chat:
        self._token_budget()
        with self._lock:
            chat = self._chats.get(user.tenant.id)
            if chat is None:
                self._evict_idle()
                if len(self._chats) >= self.max_chats:
                    raise ApiError(503, "busy", FULL)
                chat = self._chats[user.tenant.id] = self._new_chat(user)
            chat.used = self._clock()
            return chat

    def peek(self, user: AuthUser) -> Chat | None:
        with self._lock:
            return self._chats.get(user.tenant.id)

    def renew(self, user: AuthUser) -> Chat:
        """A fresh chat for this person (a new chat id); the session's message count carries over."""
        with self._lock:
            old = self._chats.get(user.tenant.id)
            if old is not None and old.worker.busy:
                raise ApiError(409, "busy", BUSY_SELF)
            quota = old.quota if old is not None else None
            if old is not None:
                old.worker.stop()
                del self._chats[user.tenant.id]
            else:
                self._evict_idle()
                if len(self._chats) >= self.max_chats:
                    raise ApiError(503, "busy", FULL)
            chat = self._chats[user.tenant.id] = self._new_chat(user, quota)
            return chat

    def close(self) -> None:
        with self._lock:
            for chat in self._chats.values():
                chat.worker.stop()
            self._chats.clear()

    # --- one message ---

    @staticmethod
    async def ready(chat: Chat) -> None:
        worker = chat.worker
        waited = 0.0
        while not worker.ready.is_set():
            if waited >= START_TIMEOUT_S:
                raise ApiError(503, "chat_unavailable", UNAVAILABLE)
            await asyncio.sleep(POLL_S)
            waited += POLL_S
        if worker.unavailable:  # the engine's reason may name settings: the client gets a fixed sentence
            raise ApiError(503, "chat_unavailable", UNAVAILABLE)

    @staticmethod
    def submit(chat: Chat, text: str) -> None:
        with chat.lock:  # two requests for one person never both get in
            chat.take_results()
            if not chat.worker.submit(text):
                raise ApiError(409, "busy", BUSY_SELF)

    async def stream(self, chat: Chat):
        """The events of the message just submitted, read from the worker until its reply is done."""
        yield sse("start", {"chat_id": chat.chat_id})
        shown, stage, asked, quiet = "", None, None, 0.0
        while True:
            with chat.lock:
                done = chat.take_results()
            if done is not None:
                chat.used = self._clock()
                yield sse("done", done)
                return
            progress = chat.worker.progress()
            if progress is not None:
                if progress.stage != stage:
                    stage = progress.stage
                    yield sse("status", {"stage": stage, "model": progress.model})
                    quiet = 0.0
                text = chat.shown(progress.text) if progress.text else ""
                if text and text != shown:
                    if text.startswith(shown):
                        yield sse("delta", {"text": text[len(shown):]})
                    else:  # the engine revised what it had streamed: send it whole
                        yield sse("replace", {"text": text})
                    shown, quiet = text, 0.0
            question = chat.worker.pending_confirmation()
            if question != asked:
                asked = question
                if question is not None:
                    yield sse("confirm", {"question": chat.shown(question)})
                    quiet = 0.0
            await asyncio.sleep(POLL_S)
            quiet += POLL_S
            if quiet >= HEARTBEAT_S:
                yield ": keep-alive\n\n"
                quiet = 0.0


def hub(request: Request) -> ChatHub:
    return request.app.state.chat_hub


router = APIRouter(prefix="/api/chat")


@router.post("/messages")
async def send_message(body: MessageIn, user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.get(user)
    await chats.ready(chat)
    chats.submit(chat, body.text)
    return StreamingResponse(chats.stream(chat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/confirm", status_code=204)
async def confirm(body: ConfirmIn, user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.peek(user)
    if chat is None or chat.worker.pending_confirmation() is None:
        raise ApiError(409, "nothing_to_confirm", NOTHING_PENDING)
    chat.worker.answer_confirmation(body.answer)
    return Response(status_code=204)


@router.get("")
async def state(user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.peek(user)
    if chat is None:
        return {"chat_id": None, "busy": False, "pending_confirmation": None, "progress": None, "last": None,
                "messages_left": None, "messages_limit": None}
    with chat.lock:
        chat.take_results()
    progress = chat.worker.progress()
    question = chat.worker.pending_confirmation()
    return {"chat_id": chat.chat_id or None, "busy": chat.worker.busy,
            "pending_confirmation": chat.shown(question) if question else None,
            "progress": {"stage": progress.stage, "text": chat.shown(progress.text)} if progress else None,
            "last": chat.last, "messages_left": chat.quota.left, "messages_limit": chat.quota.limit}


@router.post("/new")
async def new_chat(user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.renew(user)
    await chats.ready(chat)
    return {"chat_id": chat.chat_id}


@router.get("/history")
def history(store=Depends(tenant_store)):
    from personal_agent.demo.session import earlier_chats

    try:
        turns = store.recent_turns(HISTORY_EXCHANGES)
    except Exception:
        raise ApiError(503, "data_unavailable", "Your saved chats can't be read right now.") from None
    return {"chats": earlier_chats(turns, HISTORY_CHATS)}
