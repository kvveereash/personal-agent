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
import functools
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from personal_agent.api.config import ApiConfig
from personal_agent.api.deps import (_connector, current_user, give_back_allowance, take_allowance, tenant_store,
                                     usage_ledger)
from personal_agent.api.errors import ApiError
from personal_agent.api.guests import is_guest
from personal_agent.auth import AuthUser

log = logging.getLogger("personal_agent.api")

IDLE_S = 30 * 60  # a chat nobody used for this long is closed (its history is already saved)
MAX_CHATS = 32  # chats open at once in this process: each holds one thread
START_TIMEOUT_S = 60.0
POLL_S = 0.05
HEARTBEAT_S = 15.0
POLL_RUN_S = 0.25  # W8d: how often the answering worker mirrors its run into the shared row (and looks for an answer)
PUBLISH_S = 0.5  # at most this often a changed run is written
RENEW_S = 15.0  # and at least this often, which renews its lease
MAX_BODY_CHARS = 20_000  # far above the hosted limit (the engine refuses long messages itself, for free)
HISTORY_EXCHANGES, HISTORY_CHATS = 100, 10  # as the hosted page lists earlier chats

BUSY_SELF = "Your previous message is still being answered. Wait for it, or answer its question, then send again."
FULL = "The app is busy with other people's chats right now. Please try again in a minute. Nothing was sent."
UNAVAILABLE = "The chat can't start right now. Nothing was sent; please try again later."
NOTHING_PENDING = "There is no question waiting for an answer."
TASK_RUNNING = "One of your tasks is running on this chat. Wait for it to finish, or cancel it, then start a new chat."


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
    guest: bool = False  # a temporary demo account's: only so many of these are open at once
    last: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    seq: int = 0  # W8d: finished replies taken so far (whoever took one: the stream or the run's publisher)

    @property
    def chat_id(self) -> str:
        session = self.worker.session
        return session.session_id if session is not None else ""

    def take_results(self) -> dict | None:
        """The worker's finished replies, kept as `last`; returns the newest one taken now, if any."""
        newest = None
        for result in self.worker.results():
            newest = self.last = result_payload(result)
            self.seq += 1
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
        if cfg.shared_state == "database":  # W8a: every worker, host and app on the database counts against these
            from personal_agent.api.deps import shared_database
            from personal_agent.shared_state import SharedConcurrency, SharedDailyLedger

            self.ledger = SharedDailyLedger(shared_database(cfg), cfg.limits.daily_budget)
            self.concurrency = SharedConcurrency(shared_database(cfg), cfg.limits.max_concurrent)
        else:  # one process: the hosted app's files under the same root, and a semaphore
            self.ledger = DailyLedger(Path(cfg.root) / "usage.json", cfg.limits.daily_budget)
            self.concurrency = Concurrency(cfg.limits.max_concurrent)
        self._chats: dict[str, Chat] = {}
        self._lock = threading.Lock()
        self._budget_on = False
        # the guest demo's own ceilings below the app's: answers at once, messages a day and open chats
        self.guest_slots = self.guest_ledger = None
        self.guest_max_chats = max_chats
        if cfg.guest is not None:
            from personal_agent.api.deps import shared_database
            from personal_agent.api.guests import GuestLedger, GuestSlots
            from personal_agent.shared_state import SharedConcurrency

            own = SharedConcurrency(shared_database(cfg), cfg.guest.app_slots, kind="guest", key="guests")
            self.guest_slots = GuestSlots(own, self.concurrency)
            self.guest_ledger = GuestLedger(shared_database(cfg), cfg.guest.total_daily_messages, self.ledger,
                                            refunds=cfg.guest.daily_refunds)
            self.guest_max_chats = cfg.guest.shared(max_chats)
        # W8d: with the limits shared (database mode), the person's chat run is shared too: any worker can show its
        # progress, answer its question and hand over its reply; one message at a time per person across workers
        self.runs = None
        if cfg.shared_state == "database":
            from personal_agent.api.chat_runs import ChatRuns
            from personal_agent.api.deps import shared_database

            self.runs = ChatRuns(shared_database(cfg))
        # W5: whether a person's task is running on their chat session (api/tasks.py sets it); that session is kept
        self.in_use = lambda tenant_id: False

    # --- building a person's chat ---

    def _provider(self):
        """The demo's one model, as configured (a configuration built without it, in tests: Groq's)."""
        from personal_agent.demo.config import demo_provider

        return self.cfg.provider or demo_provider()

    def _token_budget(self) -> None:
        """G0.3: every Groq call must fit the shared per-minute budget before it is sent (as on the hosted page)."""
        if self._budget_on:
            return
        from personal_agent import budget

        model = self._provider().litellm_model
        if self.cfg.shared_state == "database":  # W8a: one window for every worker, host and app on the database
            from personal_agent.api.deps import shared_database
            from personal_agent.shared_state import DbTokenBudget

            budget.enable(DbTokenBudget(shared_database(self.cfg), self.cfg.limits.tokens_per_minute,
                                        primary_model=model, admission=True))
        else:
            budget.enable(budget.TokenBudget(Path(self.cfg.root) / "tokens.json", self.cfg.limits.tokens_per_minute,
                                             primary_model=model, admission=True))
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
        guest = is_guest(user)
        if guest and cfg.guest is None:  # current_user refuses first; never a demo account on a person's limits
            raise ApiError(401, "not_signed_in", "Please sign in to continue.")
        usage = None
        provider = self._provider()
        if cfg.usage is not None:
            from personal_agent.usage_controls import UsageScope, provider_of

            usage = UsageScope(user_id=tenant.id, provider=provider_of(provider.litellm_model)[0],
                               ledger=usage_ledger(cfg), policy=cfg.guest.policy if guest else cfg.usage,
                               record=store.record_usage)
        logs = (Path(cfg.root) / "tenant-logs" / tenant.id).resolve()  # content-free logs, as on the hosted app
        logs.mkdir(parents=True, exist_ok=True)
        storage, limits, ledger, concurrency = storage_for(store), cfg.limits, self.ledger, self.concurrency
        refund = None
        if guest:  # their own ceilings first, then the app's; a temporary refusal gives the message back
            ledger, concurrency = self.guest_ledger, self.guest_slots
            refund = functools.partial(self.guest_ledger.refund, tenant.id)
        return lambda confirm, write: DemoChatSession(logs, confirm, write, limits, quota, ledger, concurrency,
                                                      storage=storage, usage=usage, web=not guest, provider=provider,
                                                      everyday=guest, refund=refund)

    def _new_chat(self, user: AuthUser, quota=None) -> Chat:
        from personal_agent.demo.limits import SessionQuota
        from personal_agent.ui.worker import ChatWorker

        if quota is None:  # W8d (decision D1): with shared limits, each person's G3.4 daily limits replace it
            from personal_agent.demo.limits import UnlimitedQuota

            quota = UnlimitedQuota() if self.runs is not None else SessionQuota(self.cfg.limits.max_messages_per_session)
        worker = ChatWorker(self._session_factory(user, quota))
        return Chat(user.tenant.id, worker, quota, self._clock(), guest=is_guest(user))

    def _evict_idle(self) -> None:
        """Close chats left idle too long (called with the hub lock held)."""
        now = self._clock()
        for tenant_id, chat in list(self._chats.items()):
            if now - chat.used >= self.idle_s and not chat.worker.busy and not self.in_use(tenant_id):
                chat.worker.stop()
                del self._chats[tenant_id]

    def _full(self, user: AuthUser) -> bool:
        """No room for another chat (called with the hub lock held): the process's chats, or the guests' share."""
        if len(self._chats) >= self.max_chats:
            return True
        return is_guest(user) and sum(c.guest for c in self._chats.values()) >= self.guest_max_chats

    def get(self, user: AuthUser) -> Chat:
        self._token_budget()
        with self._lock:
            chat = self._chats.get(user.tenant.id)
            if chat is None:
                self._evict_idle()
                if self._full(user):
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
            if old is not None and self.in_use(user.tenant.id):
                raise ApiError(409, "busy", TASK_RUNNING)
            self._refuse_if_live_elsewhere(user.tenant.id)
            quota = old.quota if old is not None else None
            if old is not None:
                old.worker.stop()
                del self._chats[user.tenant.id]
            else:
                self._evict_idle()
                if self._full(user):
                    raise ApiError(503, "busy", FULL)
            chat = self._chats[user.tenant.id] = self._new_chat(user, quota)
            return chat

    def drop(self, tenant_id: str) -> None:
        """W6: close this person's open chat (sign-out, account deletion); its saved history is untouched. Refused
        while a reply is being written or a task runs on it, so nothing is half-saved."""
        with self._lock:
            chat = self._chats.get(tenant_id)
            if chat is None:
                return
            if chat.worker.busy:
                raise ApiError(409, "busy", BUSY_SELF)
            if self.in_use(tenant_id):
                raise ApiError(409, "busy", TASK_RUNNING)
            chat.worker.stop()
            del self._chats[tenant_id]
        self._refuse_if_live_elsewhere(tenant_id)

    def forget_replies(self, tenant_id: str) -> None:
        """W6: after the person deletes their chat history, the latest reply kept for a disconnected client goes too.
        The chat itself (and its message count) stays. Refused while a reply is being written."""
        self._refuse_if_live_elsewhere(tenant_id)
        if self.runs is not None:
            self.runs.forget(tenant_id)
        with self._lock:
            chat = self._chats.get(tenant_id)
        if chat is None:
            return
        with chat.lock:
            if chat.worker.busy:
                raise ApiError(409, "busy", BUSY_SELF)
            chat.take_results()
            chat.last = None

    def close(self) -> None:
        with self._lock:
            for chat in self._chats.values():
                chat.worker.stop()
            self._chats.clear()

    # --- W8d: the run shared across workers ---

    def _refuse_if_live_elsewhere(self, tenant_id: str) -> None:
        """409 while this person's run is live on any worker (database mode); a run store that can't be read
        refuses too (fail closed)."""
        if self.runs is None:
            return
        from personal_agent.api.chat_runs import RunsUnavailable

        try:
            live = self.runs.live(tenant_id)
        except RunsUnavailable:
            raise ApiError(503, "chat_unavailable", UNAVAILABLE) from None
        if live:
            raise ApiError(409, "busy", BUSY_SELF)

    def claim(self, chat: Chat) -> str | None:
        """Database mode: take the person's run row for this message (409 while a run is live on any worker)."""
        if self.runs is None:
            return None
        import uuid

        from personal_agent.api.chat_runs import RunsUnavailable

        run_id = uuid.uuid4().hex
        try:
            taken = self.runs.claim(chat.tenant_id, run_id, chat.chat_id or None)
        except RunsUnavailable:
            raise ApiError(503, "chat_unavailable", UNAVAILABLE) from None
        if not taken:
            raise ApiError(409, "busy", BUSY_SELF)
        return run_id

    def publish(self, chat: Chat, run_id: str, start_seq: int) -> None:
        """Mirror this worker's run into the shared row until its reply is done, on a thread of its own (so a client
        that stops reading changes nothing): the stage, the reply so far and the question (in the hosted app's words,
        secrets removed), the lease renewed; an answer given on another worker is passed to the engine here."""
        def loop() -> None:
            runs, last_write, last_state = self.runs, 0.0, None
            try:
                while True:
                    with chat.lock:
                        chat.take_results()
                        finished = chat.seq > start_seq
                    if finished:
                        runs.finish(chat.tenant_id, run_id, chat.last)
                        return
                    if not chat.worker.busy and chat.worker.unavailable:
                        runs.finish(chat.tenant_id, run_id, None, status="interrupted")
                        return
                    progress = chat.worker.progress()
                    question = chat.worker.pending_confirmation()
                    state = (progress.stage if progress else None,
                             chat.shown(progress.text) if progress and progress.text else None,
                             chat.shown(question) if question else None)
                    now = time.monotonic()
                    if state != last_state and now - last_write >= PUBLISH_S or now - last_write >= RENEW_S:
                        if not runs.publish(chat.tenant_id, run_id, stage=state[0], partial=state[1],
                                            question=state[2]):
                            return  # this run no longer holds the row (its lease lapsed and another took it)
                        last_write, last_state = now, state
                    if question is not None:
                        answer = runs.take_answer(chat.tenant_id, run_id)
                        if answer is not None:
                            chat.worker.answer_confirmation(answer)
                    time.sleep(POLL_RUN_S)
            except Exception as exc:  # the row can't be written: the lease lapses and the run shows as interrupted
                log.warning("chat run could not be published: %s", type(exc).__name__)

        threading.Thread(target=loop, daemon=True, name="pa-chat-run").start()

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
    def submit(chat: Chat, text: str) -> int:
        """Queue the message; returns how many replies had been taken before it (its reply is the next one)."""
        with chat.lock:  # two requests for one person never both get in
            chat.take_results()
            if not chat.worker.submit(text):
                raise ApiError(409, "busy", BUSY_SELF)
            return chat.seq

    async def stream(self, chat: Chat, start_seq: int | None = None, run_id: str | None = None):
        """The events of the message just submitted, read from the worker until its reply is done. W8d: the shared
        run is marked finished before "done" is sent, so whatever the client asks next (on any worker) sees it done."""
        yield sse("start", {"chat_id": chat.chat_id})
        shown, stage, asked, quiet = "", None, None, 0.0
        if start_seq is None:
            start_seq = chat.seq
        while True:
            with chat.lock:
                chat.take_results()
                finished = chat.seq > start_seq
            if finished:
                chat.used = self._clock()
                if run_id is not None and self.runs is not None:
                    from fastapi.concurrency import run_in_threadpool

                    try:
                        await run_in_threadpool(self.runs.finish, chat.tenant_id, run_id, chat.last)
                    except Exception:
                        pass  # the publisher finishes it too
                yield sse("done", chat.last)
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
async def send_message(body: MessageIn, request: Request, user: AuthUser = Depends(current_user),
                       chats: ChatHub = Depends(hub)):
    chat = chats.get(user)
    await chats.ready(chat)
    run_id = chats.claim(chat)  # W8d: one message at a time per person, on every worker
    try:
        taken = await run_in_threadpool(take_allowance, request, user, "message")  # a demo account's day
        try:
            start_seq = chats.submit(chat, body.text)
        except ApiError:
            if taken:
                await run_in_threadpool(give_back_allowance, request, user, "message")
            raise
    except ApiError:
        if run_id is not None:
            chats.runs.finish(chat.tenant_id, run_id, None)
        raise
    if run_id is not None:
        chats.publish(chat, run_id, start_seq)
    return StreamingResponse(chats.stream(chat, start_seq, run_id), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.post("/confirm", status_code=204)
async def confirm(body: ConfirmIn, user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.peek(user)
    if chat is not None and chat.worker.pending_confirmation() is not None:
        chat.worker.answer_confirmation(body.answer)  # asked on this worker: answered at once
        return Response(status_code=204)
    if chats.runs is not None:  # W8d: asked on another worker: the answer goes through the shared row
        from personal_agent.api.chat_runs import RunsUnavailable

        try:
            if chats.runs.answer(user.tenant.id, body.answer):
                return Response(status_code=204)
        except RunsUnavailable:
            raise ApiError(503, "chat_unavailable", UNAVAILABLE) from None
    raise ApiError(409, "nothing_to_confirm", NOTHING_PENDING)


@router.get("")
async def state(user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.peek(user)
    if chats.runs is not None and (chat is None or not chat.worker.busy):
        # W8d: the run may be on another worker (or have been, before a restart): the shared row says
        from personal_agent.api.chat_runs import RunsUnavailable

        try:
            run = chats.runs.read(user.tenant.id)
        except RunsUnavailable:
            raise ApiError(503, "chat_unavailable", UNAVAILABLE) from None
        if run is not None and (run.live or chat is None or run.interrupted):
            return {"chat_id": run.chat_id or (chat.chat_id if chat else None) or None, "busy": run.live,
                    "pending_confirmation": run.question,
                    "progress": {"stage": run.stage, "text": run.partial or ""} if run.live else None,
                    "last": run.reply if not run.live else None, "interrupted": run.interrupted,
                    "messages_left": None, "messages_limit": None}
    if chat is None:
        return {"chat_id": None, "busy": False, "pending_confirmation": None, "progress": None, "last": None,
                "interrupted": False, "messages_left": None, "messages_limit": None}
    with chat.lock:
        chat.take_results()
    progress = chat.worker.progress()
    question = chat.worker.pending_confirmation()
    limit = chat.quota.limit  # W8d (D1): None with shared limits: no per-session count to show
    return {"chat_id": chat.chat_id or None, "busy": chat.worker.busy,
            "pending_confirmation": chat.shown(question) if question else None,
            "progress": {"stage": progress.stage, "text": chat.shown(progress.text)} if progress else None,
            "last": chat.last, "interrupted": False,
            "messages_left": chat.quota.left if limit is not None else None, "messages_limit": limit}


@router.post("/new")
async def new_chat(user: AuthUser = Depends(current_user), chats: ChatHub = Depends(hub)):
    chat = chats.renew(user)
    await chats.ready(chat)
    return {"chat_id": chat.chat_id}


@router.get("/history")
def history(user: AuthUser = Depends(current_user), store=Depends(tenant_store)):
    from personal_agent.demo.session import earlier_chats

    try:
        turns = store.recent_turns(HISTORY_EXCHANGES)
    except Exception:
        raise ApiError(503, "data_unavailable", "Your saved chats can't be read right now.") from None
    return {"chats": earlier_chats(turns, HISTORY_CHATS, guest=is_guest(user))}
