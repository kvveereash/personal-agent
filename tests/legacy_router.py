"""ChatSession._ask as it was at be5a35f, before G1b.5 (registry-based routing): the hand-written 12-step chain,
copied verbatim (only renamed), for test_registry_routing.py to compare the new router with. Do not edit it: it is the
reference. It runs against the current module's helpers, which G1b.5 does not change."""
from personal_agent.chat import (  # noqa: F401  (the names the old chain used)
    DECLINED_REPLY,
    MemoryContext,
    MemoryStoreError,
    RESEARCH_OFF_REPLY,
    RequestLog,
    _save_exchange,
    about_kind,
    about_reply,
    answer_from_memory,
    asks_for_sources,
    calculation_reply,
    confirmation,
    finalize_answer,
    flag_unbacked_actions,
    flag_unbacked_claim,
    flag_unsearched,
    is_chat_request,
    is_planning_request,
    is_research_request,
    parse_note_request,
    parse_remember_that,
    parse_research_task,
    parse_todo_request,
    reply,
    run_note_request,
    run_todo_request,
    sqlite3,
    tool_groups,
    verification_request,
)


def legacy_ask(self, request: str, on_text=None) -> str:
    service, research, write = self.service, self.research, self.write
    self._asked = True
    offer, self._plan_offer = self._plan_offer, None
    answer_to_offer = confirmation(request) if offer else None
    if answer_to_offer is not None:  # "yes" / "no" right after a plan offered to add its tasks
        answer = self._add_planned(offer) if answer_to_offer == "yes" else DECLINED_REPLY
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    fact = parse_remember_that(request)
    if fact is not None:  # explicit save: handled by code, no model call
        if service is None:
            return "Not saved: memory is unavailable (see the warning when the chat started)."
        answer = service.remember(fact, "general", source="user typed 'remember that'").message
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    kind = about_kind(request)
    if kind is not None:  # "who are you?" / "what can you do?": a fixed, accurate answer, no model call
        answer = about_reply(kind, self._status())
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    answer = calculation_reply(request)
    if answer is not None:  # plain arithmetic: worked out exactly by code (calculator.py), no model call
        self._route = "calc"
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    todo = parse_todo_request(request, self.todos)
    if todo is not None:  # a plain add, list, complete or "delete #N" (confirmed): the to-do tools, no model
        answer = run_todo_request(todo, self.todos, self.confirm)
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    note = parse_note_request(request)
    if note is not None:  # a plain save, read or list of notes: the note tools and store, no model call
        answer = run_note_request(note, self.notes)
        _save_exchange(service, self.session_id, request, answer, self.secrets, write)
        return answer
    verify = verification_request(request)
    if verify is not None:  # "verify ...", "... cite sources": checked on the web, or a fixed reply
        return self._verify_answer(request, verify)
    task = parse_research_task(request) if self.provider.is_local or self.remote_routes else None
    if task is not None:  # articles, sources, reviews...: code searches and reads first, then saves (if asked)
        return self._researched(request, task, on_text)
    if research is not None and is_research_request(request):
        if self.research_needs_search and (reason := research.unavailable_reason()) is not None:
            answer = RESEARCH_OFF_REPLY.format(reason=reason)  # no model call: there is nothing to research with
            _save_exchange(service, self.session_id, request, answer, self.secrets, write)
            return answer
        with self._model_call("research"):
            return self._research_answer(request)
    plan = getattr(self.assistant, "plan", None)
    if plan is not None and (self.provider.is_local or self.remote_routes) and is_planning_request(request):
        return self._plan_answer(request, plan, on_text)
    if service is not None:  # simple question about saved facts: answered from them, no model call
        try:
            direct = answer_from_memory(request, service)
        except (sqlite3.Error, MemoryStoreError):
            direct = None  # fall through to the agent
        if direct is not None:
            _save_exchange(service, self.session_id, request, direct, self.secrets, write)
            return direct
    chat = getattr(self.assistant, "chat", None)
    if chat is not None and (self.provider.is_local or self.remote_routes) and is_chat_request(request):
        with self._model_call("chat"):
            return self._chat_answer(request, chat, on_text)
    context = self._context(request, self.mem.history_turns, self.mem.max_context_chars)
    self.active_log = research.new_request(request) if research is not None else None
    if self.active_log is not None and context.memory_context != MemoryContext().memory_context:
        self.active_log.user_texts.append(context.memory_context)  # the user's saved facts, not web text
    changes, before = self.todos.changes, self._data_state()
    try:
        with self._model_call("agent"), self._stage("model"):
            answer = self.assistant.ask(
                request, recent_conversation=context.recent_conversation, memory_context=context.memory_context
            )
    finally:
        log, self.active_log = self.active_log, None
        self._sources = list(log.pages) if log is not None else []
    # links the tools never returned are marked unverified, and with web research off every link is
    answer = finalize_answer(answer, log if log is not None else RequestLog(request=request))
    answer = flag_unsearched(answer, searched=log is not None and log.used,  # "I found these articles", or
                             research_asked=asks_for_sources(request))  # sources named with no search
    about_todos = "todos" in (tool_groups(request) or ())  # a to-do request: "I've completed it" counts too
    answer = flag_unbacked_claim(answer, changed=self.todos.changes != changes,  # "added" with no tool call
                                 about_todos=about_todos)
    after = self._data_state()  # "I've saved a note" / "I'll remember that" with no tool call, or a reminder
    answer = flag_unbacked_actions(answer, notes_changed=after.notes != before.notes,
                                   memory_changed=after.facts != before.facts)
    return self._checked_save(request, answer)
