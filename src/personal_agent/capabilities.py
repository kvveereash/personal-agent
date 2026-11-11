"""The capability registry (G1b, docs/g1b-capability-registry-plan.md): one record per thing Personal Agent can do,
as the source of truth for the commands, the routes code answers, research and the planner, the chat and agent
routes, and the agent's tools.

Data only. Handlers, matchers and input schemas are written as "module:attribute" references and resolved only by
resolve() (tests, and the code that reads the registry), so importing this module imports nothing else from the app:
no model client, no CrewAI, no Streamlit, no network. tests/test_capabilities.py checks every record against the
code (each tool, schema, confirmation, command, handler and matcher), and test_capability_routes.py checks every
example against the routing baseline (tests/baselines/routing_baseline.json).
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from enum import StrEnum


class Execution(StrEnum):
    CODE = "code"  # answered by code, no model
    TOOL = "tool"  # a tool the full agent may call
    RESEARCH = "research"  # web search and page reads, then an answer
    MODEL = "model"  # a model writes the answer
    CLOUD = "cloud"  # one approved message to a cloud model (Cloud and Backup mode)


class Privacy(StrEnum):
    PRIVATE_DATA = "private-data"  # reads or changes the person's to-dos, notes, memories or history
    LOCAL_CODE = "local-code"  # no personal data; worked out by code on this computer
    PUBLIC_WEB = "public-web"  # sends a search query or fetches a public page; never to a cloud model
    GENERAL = "general"  # general text a model answers; may be offered to the cloud after the checks and approval
    CLOUD_APPROVED = "cloud-approved"  # the approved text itself, sent to the cloud model


class Confirmation(StrEnum):
    NONE = "none"
    ASK = "ask"  # the person types yes before anything changes
    APPROVE = "approve"  # the exact text and the model are shown, and the person approves sending it


class Gateway(StrEnum):
    """How the cloud gateway's local-only check (ChatSession._handled_locally) recognises this capability today."""
    COMMAND = "command"  # a command name ("help", the exit words, the session's commands)
    MATCHER = "matcher"  # its gateway_matcher function says yes
    NONE = "none"  # not part of the local-only check (the gateway's own personal-data check still runs)


PRIVATE, HOSTED = "private", "hosted"
BOTH = frozenset({PRIVATE, HOSTED})
# Conditions a capability needs, by name (test_capability_routes.py knows which hold in which configuration):
# "web" (web research on), "memory" (the memory store), "model_routes" (a local model, or the hosted app's remote
# routes), "cloud" (a cloud model configured), "backup_manual" (backup_mode = "manual"), "cli" (the command line).


@dataclass(frozen=True)
class Example:
    request: str
    setup: tuple[str, ...] = ()  # messages sent first in the same session (not part of the example)


@dataclass(frozen=True)
class Capability:
    id: str  # stable, dotted
    key: str  # the name the code already uses: the command, the tool's name, or the route's parser
    name: str
    description: str
    request_types: tuple[str, ...]  # "command", "question", "request", "tool-call"
    execution: Execution
    route: str  # ChatSession._route it produces: code | calc | chat | plan | agent | research | cloud
    handler: str  # "module:attribute" that runs it
    input_schema: str  # "module:Class" (a pydantic model or dataclass) or "text:<what>"
    privacy: Privacy
    confirmation: Confirmation
    apps: frozenset[str]
    gateway: Gateway
    gateway_matcher: str | None = None  # "module:function", called as gateway_args say
    gateway_args: tuple[str, ...] = ("message",)  # "message", "todos"
    conditions: tuple[str, ...] = ()
    examples: tuple[Example, ...] = ()  # requests it answers (for a tool: none; see tool_args)
    not_examples: tuple[Example, ...] = ()  # near misses it must leave to another route
    tool_args: tuple[dict, ...] = ()  # tools only: arguments its input schema accepts
    bad_tool_args: tuple[dict, ...] = ()  # tools only: arguments its input schema refuses
    hosted_handler: str | None = None  # where the hosted app answers it differently
    note: str = ""  # anything a reader of the registry should know
    # G1b.5: a top-level route of ChatSession._ask, tried in route_order; capabilities that share one parser share
    # one step (the four to-do routes are the step "todos"). None for commands, Cloud and Backup, and the tools.
    route_step: str | None = None
    route_order: int | None = None
    # G2.2: whether running it can change the person's data or the app's stores (set from CHANGES below). A capability
    # that changes nothing needs no confirmation as a task step; one that does needs at least the task's approval.
    changes: bool = False


def ex(*requests: str, setup: tuple[str, ...] = ()) -> tuple[Example, ...]:
    return tuple(Example(r, setup) for r in requests)


_TODO = 'add "buy milk" to my to-dos'
_NOTE = "save a note called ideas: try the new cafe"
_TEA = "remember that I prefer green tea"
_PLAN = "plan my day: gym 1h, groceries 30m"
_ALLERGY = "remember that I'm allergic to shellfish"

COMMANDS = (
    Capability("command.help", "help", "Help", "Shows example requests and the commands.", ("command",),
               Execution.CODE, "code", "personal_agent.chat:HELP", "text:none", Privacy.LOCAL_CODE, Confirmation.NONE,
               BOTH, Gateway.COMMAND, examples=ex("help"), not_examples=ex("help me plan my day"),
               hosted_handler="personal_agent.demo.session:DemoChatSession.help_text"),
    Capability("command.exit", "exit", "Exit", "Ends the command-line chat (also: quit).", ("command",),
               Execution.CODE, "code", "personal_agent.chat:EXIT_WORDS", "text:none", Privacy.LOCAL_CODE,
               Confirmation.NONE, frozenset({PRIVATE}), Gateway.COMMAND, conditions=("cli",),
               examples=ex("exit", "quit"),
               note="Handled by the command-line loop (run_chat). In a chat session (the web UI) these words reach "
                    "the chat route, although the local-only check counts them as commands (routing baseline)."),
    Capability("memory.status", "memory status", "Memory status", "Where memory is stored, and how search works.",
               ("command",), Execution.CODE, "code", "personal_agent.memory_service:MemoryService.status",
               "text:none", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.COMMAND, conditions=("memory",),
               examples=ex("memory status"),
               hosted_handler="personal_agent.demo.session:DemoChatSession._memory_status"),
    Capability("memory.backup", "memory backup", "Back up memory", "Saves a copy of the memory database.",
               ("command",), Execution.CODE, "code", "personal_agent.memory_service:MemoryService.create_backup",
               "text:none", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.COMMAND, conditions=("memory",),
               examples=ex("memory backup")),
    Capability("memory.backups", "memory backups", "List memory backups", "Lists the saved copies.", ("command",),
               Execution.CODE, "code", "personal_agent.memory_service:MemoryService.list_backups", "text:none",
               Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.COMMAND, conditions=("memory",),
               examples=ex("memory backups")),
    Capability("memory.restore", "memory restore", "Restore memory", "Restores a saved copy, after asking.",
               ("command",), Execution.CODE, "code", "personal_agent.memory_service:MemoryService.restore",
               "text:the backup's name", Privacy.PRIVATE_DATA, Confirmation.ASK, BOTH, Gateway.COMMAND,
               conditions=("memory",), examples=ex("memory restore memory_backup_20260101-000000.db"),
               note="The example names a backup that does not exist, so nothing is asked or restored."),
    Capability("memory.reindex", "memory reindex", "Rebuild the memory index",
               "Rebuilds the semantic search index from the backup.", ("command",), Execution.CODE, "code",
               "personal_agent.memory_service:MemoryService.reindex", "text:none", Privacy.PRIVATE_DATA,
               Confirmation.NONE, BOTH, Gateway.COMMAND, conditions=("memory",), examples=ex("memory reindex"),
               hosted_handler="personal_agent.demo.session:NO_REINDEX",
               note="The hosted app has keyword search only and answers that there is no index to rebuild."),
    Capability("history.clear", "clear history", "Clear history", "Deletes the saved conversation, after asking.",
               ("command",), Execution.CODE, "code", "personal_agent.memory_service:MemoryService.clear_history",
               "text:none", Privacy.PRIVATE_DATA, Confirmation.ASK, BOTH, Gateway.COMMAND, conditions=("memory",),
               examples=ex("clear history"), note="With no saved conversation there is nothing to ask about."),
    Capability("cloud.send", "/cloud", "Send one message to the cloud model",
               "After the privacy checks, shows the exact text and the model and sends that message only if the "
               "person approves.", ("command",), Execution.CLOUD, "cloud",
               "personal_agent.chat:ChatSession.cloud_reply",
               "text:the message", Privacy.CLOUD_APPROVED, Confirmation.APPROVE, frozenset({PRIVATE}), Gateway.NONE,
               conditions=("cloud",), examples=ex("/cloud Explain how rainbows form in one sentence."),
               hosted_handler="personal_agent.demo.session:NO_CLOUD_MODE"),
    Capability("backup.send", "/backup", "Send one message to the backup model",
               "The same gateway as Cloud mode, for the backup model the person chooses.", ("command",),
               Execution.CLOUD, "cloud", "personal_agent.chat:ChatSession.cloud_reply", "text:the message",
               Privacy.CLOUD_APPROVED, Confirmation.APPROVE, frozenset({PRIVATE}), Gateway.NONE,
               conditions=("backup_manual",), examples=ex("/backup Explain how rainbows form in one sentence."),
               hosted_handler="personal_agent.demo.session:NO_BACKUP_MODEL"),
)

CODE_ROUTES = (
    Capability("plan.offer_reply", "confirmation", "Answer a plan's offer",
               "Right after a plan offers to add its tasks, \"yes\" adds them to the to-dos and \"no\" adds nothing.",
               ("request",), Execution.CODE, "code", "personal_agent.chat:ChatSession._add_planned", "text:yes or no",
               Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.NONE, conditions=("model_routes",),
               examples=ex("yes", "no", setup=(_PLAN,)),
               note="Not in the local-only check today: it only means something right after a plan's offer."),
    Capability("memory.remember", "parse_remember_that", "Remember a fact",
               "\"Remember that ...\" saves the fact, with no model call.", ("request",), Execution.CODE, "code",
               "personal_agent.memory_service:MemoryService.remember", "text:the fact", Privacy.PRIVATE_DATA,
               Confirmation.NONE, BOTH, Gateway.MATCHER, "personal_agent.chat:parse_remember_that",
               conditions=("memory",),
               examples=ex(_TEA, "remember that my favourite city is Lisbon", "remember that 2 + 2 = 4"),
               not_examples=ex("forget memory #2")),
    Capability("about.identity", "identity", "Who are you?", "A fixed, accurate answer about Personal Agent.",
               ("question",), Execution.CODE, "code", "personal_agent.about:about_reply", "text:none",
               Privacy.LOCAL_CODE, Confirmation.NONE, BOTH, Gateway.MATCHER, "personal_agent.about:about_kind",
               examples=ex("who are you?", "What is your name?"), not_examples=ex("who is the president?")),
    Capability("about.capabilities", "capabilities", "What can you do?",
               "A fixed answer listing what this chat can do right now.", ("question",), Execution.CODE, "code",
               "personal_agent.about:about_reply", "text:none", Privacy.LOCAL_CODE, Confirmation.NONE, BOTH,
               Gateway.MATCHER, "personal_agent.about:about_kind",
               examples=ex("what can you do?", "What features do you support?"),
               not_examples=ex("what can you tell me about mars?")),
    Capability("calc.arithmetic", "parse_calculation", "Calculator",
               "Arithmetic and percentages worked out exactly by code, with the working shown.", ("question",),
               Execution.CODE, "calc", "personal_agent.calculator:calculation_reply", "text:the arithmetic",
               Privacy.LOCAL_CODE, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.calculator:parse_calculation",
               examples=ex("what is 15% of 240?", "calculate 12 * (3 + 4)", "2^10", "84 ÷ 12"),
               not_examples=ex("what is 2 + 2 in binary?", "calculate my budget for the trip", "2026-11-03", "3-2",
                               "add 2 + 2 to my to-dos", "remember that 2 + 2 = 4")),
    Capability("todos.add", "add", "Add a to-do", "A plain add request, carried out by code with the to-do tool.",
               ("request",), Execution.CODE, "code", "personal_agent.todo_commands:run_todo_request",
               "personal_agent.todo_commands:TodoRequest", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH,
               Gateway.MATCHER, "personal_agent.todo_commands:parse_todo_request", ("message", "todos"),
               examples=ex(_TODO, "add a to-do called water the plants", "add 2 + 2 to my to-dos"),
               not_examples=ex("Put two things on my list for me: email Priya about the slides, and call the "
                               "plumber.")),
    Capability("todos.list", "list", "List to-dos", "Shows the to-do list.", ("request",), Execution.CODE, "code",
               "personal_agent.todo_commands:run_todo_request", "personal_agent.todo_commands:TodoRequest",
               Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.todo_commands:parse_todo_request", ("message", "todos"),
               examples=ex("show my to-dos")),
    Capability("todos.complete", "complete", "Complete a to-do",
               "By number, or by its exact title (\"tick off ...\", \"mark ... as done\").", ("request",),
               Execution.CODE, "code", "personal_agent.todo_commands:run_todo_request",
               "personal_agent.todo_commands:TodoRequest", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH,
               Gateway.MATCHER, "personal_agent.todo_commands:parse_todo_request", ("message", "todos"),
               examples=ex("complete #1", "tick off buy milk", "mark buy milk as done", setup=(_TODO,))),
    Capability("todos.delete", "delete", "Delete a to-do", "\"delete #N\": names the to-do and asks first.",
               ("request",), Execution.CODE, "code", "personal_agent.todo_commands:run_todo_request",
               "personal_agent.todo_commands:TodoRequest", Privacy.PRIVATE_DATA, Confirmation.ASK, BOTH,
               Gateway.MATCHER, "personal_agent.todo_commands:parse_todo_request", ("message", "todos"),
               examples=ex("delete #1", setup=(_TODO,)),
               not_examples=ex("Remove the to-do about the plumber.", setup=('add "call the plumber" to my to-dos',))),
    Capability("notes.save", "save", "Save a note", "\"save a note called NAME: TEXT\", by code; never overwrites.",
               ("request",), Execution.CODE, "code", "personal_agent.note_commands:run_note_request",
               "personal_agent.note_commands:NoteRequest", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH,
               Gateway.MATCHER, "personal_agent.note_commands:parse_note_request",
               examples=ex(_NOTE, "save a note called sums: 2 + 2"), not_examples=ex("summarise my notes")),
    Capability("notes.read", "read", "Read a note", "\"read note NAME\", by code.", ("request",), Execution.CODE,
               "code", "personal_agent.note_commands:run_note_request", "personal_agent.note_commands:NoteRequest",
               Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.note_commands:parse_note_request", examples=ex("read note ideas", setup=(_NOTE,))),
    Capability("notes.list", "list", "List notes", "\"list my notes\", by code.", ("request",), Execution.CODE,
               "code", "personal_agent.note_commands:run_note_request", "personal_agent.note_commands:NoteRequest",
               Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.note_commands:parse_note_request", examples=ex("list my notes")),
    Capability("memory.answer", "answer_from_memory", "Answer from saved facts",
               "A simple question about saved facts is answered from them directly, with no model call.",
               ("question",), Execution.CODE, "code", "personal_agent.memory_answers:answer_from_memory",
               "text:the question", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.NONE,
               conditions=("memory",), examples=ex("what do you remember about me?", setup=(_TEA,)),
               not_examples=ex("what do I prefer to drink?", setup=(_TEA,)),
               note="Not in the local-only check today; the gateway's own personal-data check catches such "
                    "questions (\"about me\"). Recorded, not changed (G1b keeps the local-only decisions)."),
    Capability("food.choice_restricted", "is_food_choice_request", "Personal food suggestions (restricted)",
               "While an allergy is known, a request to suggest, choose, rank or approve food gets a fixed statement "
               "from code, before any model is asked (G1c.3b.8).", ("request", "question"), Execution.CODE, "code",
               "personal_agent.chat:ChatSession._route_food_choice", "text:the request", Privacy.PRIVATE_DATA,
               Confirmation.NONE, BOTH, Gateway.NONE,
               conditions=("memory",),
               examples=ex("Pho or a burrito?", "What should I cook tonight?", "Which should I choose?",
                           "Can I eat this?", setup=(_ALLERGY,)),
               not_examples=ex("Should I learn React or Vue for my next project?", "What is pho?",
                               setup=(_ALLERGY,)) + ex("What should I cook tonight?"),
               note="Gateway NONE: the cloud gateway is unchanged; Cloud and Backup mode apply the same restriction "
                    "in ChatSession._cloud before anything is sent. Without a known allergy the step takes nothing."),
)

RESEARCH_AND_PLANNER = (
    Capability("verify.claim", "verification_request", "Verify a claim",
               "\"verify ...\": checked on the web with sources; with no topic, a fixed reply.", ("request",),
               Execution.RESEARCH, "research", "personal_agent.chat:ChatSession._verify_answer", "text:the claim",
               Privacy.PUBLIC_WEB, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.research:verification_request", conditions=("web",),
               examples=ex("verify that the Moon has no air")),
    Capability("research.task", "parse_research_task", "Research task",
               "Articles, sources or reviews: code searches and reads first, then answers, and saves to notes or "
               "to-dos when asked.", ("request",), Execution.RESEARCH, "research",
               "personal_agent.chat:ChatSession._researched", "personal_agent.research_save:ResearchTask",
               Privacy.PUBLIC_WEB, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.research_save:parse_research_task", conditions=("web", "model_routes"),
               examples=ex("find articles about the history of tea and save them as a note")),
    Capability("research.answer", "is_research_request", "Web research",
               "\"research ...\", \"look ... up online\": the research agent with the two web tools only.",
               ("question",), Execution.RESEARCH, "research", "personal_agent.chat:ChatSession._research_answer",
               "text:the question", Privacy.PUBLIC_WEB, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.research:is_research_request", conditions=("web",),
               examples=ex("research the history of tea", "look up the boiling point of water online")),
    Capability("plan.day", "is_planning_request", "Daily planner",
               "\"plan my day: ...\": an order of work, checked by code; adds tasks only if the person says yes.",
               ("request",), Execution.MODEL, "plan", "personal_agent.chat:ChatSession._plan_answer",
               "text:the tasks", Privacy.PRIVATE_DATA, Confirmation.NONE, BOTH, Gateway.MATCHER,
               "personal_agent.planner:is_planning_request", conditions=("model_routes",),
               examples=ex(_PLAN, "plan my day: gym, groceries") + ex("plan my day",
                                                                       setup=('add "write the report" to my to-dos',))),
)

MODEL_ROUTES = (
    Capability("chat.fast", "is_chat_request", "Chat",
               "Small talk and general questions: a short prompt with no tools, streamed.", ("question",),
               Execution.MODEL, "chat", "personal_agent.chat:ChatSession._chat_answer", "text:the message",
               Privacy.GENERAL, Confirmation.NONE, BOTH, Gateway.NONE, conditions=("model_routes",),
               examples=ex("hi", "tell me a joke", "what is a black hole?", "I'm tired",
                           "In one sentence, what is DNA?",
                           "what is 2 + 2 in binary?", "what is love", "who is the president?",
                           "what can you tell me about mars?", "3-2"),
               not_examples=ex("summarise my notes")),
    Capability("agent.general", "agent", "Agent with tools",
               "Everything else: the full agent, with the tool groups the request names.", ("request", "question"),
               Execution.MODEL, "agent", "personal_agent.agent:Assistant.ask", "text:the message", Privacy.GENERAL,
               Confirmation.NONE, BOTH, Gateway.NONE,
               examples=ex("summarise my notes", "Put two things on my list for me: email Priya about the slides, and "
                           "call the plumber.", "forget memory #2", "remind me to call the bank tomorrow",
                           "calculate my budget for the trip")
               + ex("Remove the to-do about the plumber.", setup=('add "call the plumber" to my to-dos',)),
               note="Its tools ask before deleting, forgetting or changing anything (see the tool capabilities)."),
)


def _tool(name: str, cls: str, schema: str, desc: str, privacy: Privacy, confirmation: Confirmation,
          conditions: tuple[str, ...], good: tuple[dict, ...], bad: tuple[dict, ...]) -> Capability:
    return Capability(f"tool.{name}", name, name.replace("_", " ").capitalize(), desc, ("tool-call",), Execution.TOOL,
                      "agent", f"personal_agent.tools:{cls}", f"personal_agent.tools:{schema}", privacy, confirmation,
                      BOTH, Gateway.NONE, conditions=conditions, tool_args=good, bad_tool_args=bad)


P, W = Privacy.PRIVATE_DATA, Privacy.PUBLIC_WEB
TOOLS = (
    _tool("add_todo", "AddTodoTool", "AddTodoArgs", "Adds a to-do.", P, Confirmation.NONE, (),
          ({"title": "Buy milk"},), ({"title": ""}, {})),
    _tool("list_todos", "ListTodosTool", "ListTodosArgs", "Lists the to-dos.", P, Confirmation.NONE, (),
          ({}, {"include_done": True}), ({"include_done": "sometimes"},)),
    _tool("complete_todo", "CompleteTodoTool", "TodoIdArgs", "Marks a to-do done, by number.", P, Confirmation.NONE,
          (), ({"todo_id": 1},), ({"todo_id": 0}, {"todo_id": True})),
    _tool("delete_todo", "DeleteTodoTool", "TodoIdArgs", "Deletes a to-do, after asking.", P, Confirmation.ASK, (),
          ({"todo_id": 3},), ({"todo_id": -1}, {})),
    _tool("create_note", "CreateNoteTool", "CreateNoteArgs", "Creates a note; never overwrites.", P,
          Confirmation.NONE, (), ({"name": "Trip ideas", "content": "Visit Sintra"},),
          ({"name": "x"}, {"content": "y"})),
    _tool("read_note", "ReadNoteTool", "NoteNameArgs", "Reads a note.", P, Confirmation.NONE, (),
          ({"name": "ideas"},), ({"name": ""},)),
    _tool("list_notes", "ListNotesTool", "NoArgs", "Lists the notes.", P, Confirmation.NONE, (), ({},), ()),
    _tool("remember_fact", "RememberFactTool", "RememberArgs", "Saves a fact the person stated.", P,
          Confirmation.NONE, ("memory",), ({"content": "I prefer green tea"},), ({},)),
    _tool("search_memory", "SearchMemoryTool", "SearchMemoryArgs", "Searches saved facts.", P, Confirmation.NONE,
          ("memory",), ({"query": "tea"},), ({},)),
    _tool("list_memories", "ListMemoriesTool", "ListMemoriesArgs", "Lists saved facts.", P, Confirmation.NONE,
          ("memory",), ({},), ()),
    _tool("update_memory", "UpdateMemoryTool", "UpdateMemoryArgs", "Changes a saved fact, after asking.", P,
          Confirmation.ASK, ("memory",), ({"memory_id": 2, "content": "I prefer black tea"},), ({"memory_id": 2},)),
    _tool("forget_memory", "ForgetMemoryTool", "MemoryIdArgs", "Forgets a saved fact, after asking.", P,
          Confirmation.ASK, ("memory",), ({"memory_id": 2},), ({},)),
    _tool("search_web", "SearchWebTool", "SearchWebArgs", "Searches the web (read-only).", W, Confirmation.NONE,
          ("web",), ({"query": "history of tea"},), ({},)),
    _tool("fetch_webpage", "FetchWebpageTool", "FetchWebpageArgs", "Reads one public web page (read-only).", W,
          Confirmation.NONE, ("web",), ({"url": "https://en.wikipedia.org/wiki/Tea"},), ({},)),
)

# --- what the app says it can do: built from the registry, word for word (G1b.3) ----------------------------------

@dataclass(frozen=True)
class AboutLine:
    """One line of "what can you do?", owned by a capability: fixed text ("{model}" is the chat's model, as about.py
    describes it), or a function of about.py, by name, for a line that depends on what the chat has."""
    capability: str
    text: str | None = None
    builder: str | None = None


CALCULATOR_ABOUT = ("- **Calculator:** add, subtract, multiply, divide, powers and percentages (\"what is 15% of "
                    "240?\"), worked out exactly by code and shown step by step, never by the model. Word problems "
                    "still go to the model.")
ABOUT_LINES = (
    AboutLine("chat.fast", "- **Chat:** answer general questions with {model}, from its general knowledge. It can be "
                           "wrong; for facts you want checked, ask me to research them."),
    AboutLine("todos.add", "- **To-dos:** add, list, complete and delete to-dos. Deleting asks you to confirm first."),
    AboutLine("notes.save", "- **Notes:** create, read and list notes. An existing note is never overwritten, and "
                            "notes can't be edited or deleted from the chat."),
    AboutLine("calc.arithmetic", CALCULATOR_ABOUT),
    AboutLine("plan.day", builder="_planning_line"),
    AboutLine("memory.remember", builder="_memory_line"),
    AboutLine("research.answer", builder="_research_line"),
)

# The help's example grid: rows of (capability, entry, column width; 0 for the last), as laid out today.
HELP_EXAMPLES = {
    PRIVATE: (
        (("todos.add", 'add "buy milk" to my to-dos', 30),
         ("todos.list", "show my to-dos", 17),
         ("todos.complete", "complete #1", 0)),
        (("todos.delete", "delete #1 (asks you first)", 30),
         ("notes.save", "save a note called ideas: ...", 32),
         ("notes.read", "read note ideas", 0)),
        (("memory.remember", "remember that I prefer tea", 30),
         ("memory.answer", "what do you remember about me?", 32),
         ("tool.forget_memory", "forget memory #2", 0)),
        (("calc.arithmetic", "what is 15% of 240?", 30),
         ("calc.arithmetic", "calculate 12 * (3 + 4)", 32),
         ("calc.arithmetic", "2^10", 0)),
    ),
    HOSTED: (
        (("todos.add", 'add "buy milk" to my to-dos', 30),
         ("todos.list", "show my to-dos", 17),
         ("todos.complete", "complete #1", 0)),
        (("todos.delete", "delete #1 (asks you first)", 30),
         ("notes.save", "save a note called ideas: ...", 32),
         ("notes.read", "read note trip ideas", 0)),
        (("memory.remember", "remember that I prefer tea", 30),
         ("memory.answer", "what do you remember about me?", 32),
         ("tool.forget_memory", "forget memory #2", 0)),
        (("research.answer", "research the history of tea", 30),
         ("verify.claim", "verify that the Moon has no air", 34),
         ("plan.day", "plan my day: gym, groceries", 0)),
        (("calc.arithmetic", "what is 15% of 240?", 30),
         ("calc.arithmetic", "calculate 12 * (3 + 4)", 32),
         ("calc.arithmetic", "2^10", 0)),
    ),
}
# The help's commands: (capability, name, description lines).
HELP_COMMANDS = {
    PRIVATE: (
        ("command.help", "help", ("show this message",)),
        ("memory.status", "memory status", ("where memory is stored and whether semantic search is on",)),
        ("memory.backup", "memory backup", ("save a copy of memory_backup.db in workspace/backups",)),
        ("memory.backups", "memory backups", ("list saved copies",)),
        ("memory.restore", "memory restore NAME",
         ("restore a saved copy (asks you first; forgotten facts stay forgotten)",)),
        ("memory.reindex", "memory reindex", ("rebuild the semantic index from the backup",)),
        ("history.clear", "clear history", ("delete saved conversation history (asks you first)",)),
        ("cloud.send", "/cloud MESSAGE", ("send one general, non-personal message to the cloud model (checked, and",
                                         "asks you first; only that message is sent)")),
        ("command.exit", "exit", ("quit (also: quit, Ctrl+C)",)),
    ),
    HOSTED: (
        ("command.help", "help", ("show this message",)),
        ("memory.status", "memory status", ("how much is saved and how memory search works here",)),
        ("memory.backup", "memory backup", ("save a copy of your memory in your hosted storage",)),
        ("memory.backups", "memory backups", ("list saved copies",)),
        ("memory.restore", "memory restore NAME",
         ("restore a saved copy (asks you first; forgotten facts stay forgotten)",)),
        ("history.clear", "clear history", ("delete this session's conversation history (asks you first)",)),
    ),
}
_HELP_INDENT, _HELP_NAME_WIDTH = 11, 22


def help_body(app: str) -> str:
    """The help's "Examples:" and "Commands:" lines for an app, from HELP_EXAMPLES and HELP_COMMANDS."""
    lines = []
    for n, row in enumerate(HELP_EXAMPLES[app]):
        cells = [entry.ljust(width) if width else entry for _cap, entry, width in row]
        lines.append(("Examples:  " if n == 0 else " " * _HELP_INDENT) + "|   ".join(cells))
    for n, (_cap, name, description) in enumerate(HELP_COMMANDS[app]):
        first, *more = description
        lines.append(("Commands:  " if n == 0 else " " * _HELP_INDENT) + name.ljust(_HELP_NAME_WIDTH) + first)
        lines.extend(" " * (_HELP_INDENT + _HELP_NAME_WIDTH) + line for line in more)
    return "\n".join(lines)


# The top-level route steps, in the order ChatSession._ask tries them (the chain it had before G1b.5): the first
# step whose matcher says yes answers. "agent" always does: it is the fallback for anything not matched above.
TOP_LEVEL_ROUTES = {
    "plan.offer_reply": (1, "plan_offer"),
    "memory.remember": (2, "remember"),
    "about.identity": (3, "about"), "about.capabilities": (3, "about"),
    "calc.arithmetic": (4, "calculator"),
    "todos.add": (5, "todos"), "todos.list": (5, "todos"), "todos.complete": (5, "todos"), "todos.delete": (5, "todos"),
    "notes.save": (6, "notes"), "notes.read": (6, "notes"), "notes.list": (6, "notes"),
    # G1c.3b.8: before every step that can ask a model (verify, research, the planner, chat and the agent)
    "food.choice_restricted": (7, "food_choice"),
    "verify.claim": (8, "verify"),
    "research.task": (9, "research_task"),
    "research.answer": (10, "research"),
    "plan.day": (11, "planner"),
    "memory.answer": (12, "memory_answer"),
    "chat.fast": (13, "chat"),
    "agent.general": (14, "agent"),
}
FALLBACK_STEP = "agent"


# G2.2: the capabilities that can change the person's data or the app's stores. Everything else only reads, computes,
# searches or answers. tests/test_task_validation.py checks this against the code: every capability that asks first
# is here, and a tool is here exactly when it reports what it stored (it takes `actions`, action_claims.ActionResult).
CHANGES = frozenset({
    "memory.backup", "memory.restore", "memory.reindex", "history.clear", "memory.remember",
    "todos.add", "todos.complete", "todos.delete", "notes.save", "research.task", "agent.general",
    "tool.add_todo", "tool.complete_todo", "tool.delete_todo", "tool.create_note", "tool.remember_fact",
    "tool.update_memory", "tool.forget_memory",
})


def _routed(cap: Capability) -> Capability:
    order_step = TOP_LEVEL_ROUTES.get(cap.id)
    cap = replace(cap, changes=cap.id in CHANGES)
    return replace(cap, route_order=order_step[0], route_step=order_step[1]) if order_step else cap


REGISTRY: tuple[Capability, ...] = tuple(_routed(c) for c in COMMANDS + CODE_ROUTES + RESEARCH_AND_PLANNER
                                         + MODEL_ROUTES + TOOLS)
BY_ID = {c.id: c for c in REGISTRY}


def resolve(ref: str):
    """The object a "module:attribute[.attribute]" reference names (imported on demand, never at import time)."""
    module, _, path = ref.partition(":")
    obj = importlib.import_module(module)
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def by_execution(execution: Execution) -> tuple[Capability, ...]:
    return tuple(c for c in REGISTRY if c.execution == execution)


def route_steps() -> tuple[str, ...]:
    """The top-level route steps in order, each once. Raises ValueError when the registry is inconsistent: a step
    whose capabilities disagree on its order, two steps sharing an order, or a fallback that is not last."""
    orders: dict[str, int] = {}
    for cap in REGISTRY:
        if cap.route_step is None:
            continue
        if orders.setdefault(cap.route_step, cap.route_order) != cap.route_order:
            raise ValueError(f"step {cap.route_step!r} has two orders")
    if len(set(orders.values())) != len(orders):
        raise ValueError("two route steps share an order")
    steps = tuple(sorted(orders, key=orders.get))
    if not steps or steps[-1] != FALLBACK_STEP:
        raise ValueError("the fallback step must come last")
    return steps


def gateway_matchers() -> tuple[Capability, ...]:
    """The capabilities the local-only check recognises by a matcher function, in the order it checks them."""
    return tuple(c for c in REGISTRY if c.gateway == Gateway.MATCHER)
