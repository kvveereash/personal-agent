"""The Phase A assistant: one CrewAI agent, one task per request, no tools."""

from __future__ import annotations

from collections.abc import Mapping

from crewai import Agent, Crew, Process, Task

from personal_agent.config import ProviderConfig
from personal_agent.llm import build_crewai_llm

# Without tools the agent needs one model call; a small cap stops runaway loops
# that would burn free quota. CrewAI's default is 25.
MAX_ITER = 3
# Retries live in providers.toml (max_retries). A second retry layer here would
# multiply them: one hung local request cost 2 x 120s in testing.
MAX_RETRY_LIMIT = 0

TASK_DESCRIPTION = """User request:

{request}

Answer the request directly, starting with the answer itself. Follow any
format the user asks for. For planning requests, give numbered steps.
Only if the request truly needs live data, files, or actions, say in one
sentence that you cannot access them."""

TASK_EXPECTED_OUTPUT = (
    "The answer to the user's request, starting immediately with the answer, "
    "in the format the user asked for (plain text; Markdown lists are fine)."
)


class EmptyResponse(Exception):
    """The model finished without producing any text."""


def build_agent(llm) -> Agent:
    return Agent(
        role="Personal Assistant",
        goal="Answer the user's questions and help them plan projects clearly and accurately.",
        backstory=(
            "You are a careful, practical assistant. You have no tools: you cannot browse "
            "the web, read files, or run commands, and you never pretend otherwise."
        ),
        llm=llm,
        tools=[],
        allow_delegation=False,
        max_iter=MAX_ITER,
        max_retry_limit=MAX_RETRY_LIMIT,
        verbose=False,
    )


def build_crew(llm) -> Crew:
    agent = build_agent(llm)
    task = Task(description=TASK_DESCRIPTION, expected_output=TASK_EXPECTED_OUTPUT, agent=agent)
    return Crew(agents=[agent], tasks=[task], process=Process.sequential, tracing=False, verbose=False)


class Assistant:
    """Builds the model client once and a fresh crew per request, so no state leaks between requests."""

    def __init__(self, provider: ProviderConfig, env: Mapping[str, str] | None = None):
        self.provider = provider
        self.llm = build_crewai_llm(provider, env)

    def ask(self, request: str) -> str:
        result = build_crew(self.llm).kickoff(inputs={"request": request})
        text = (result.raw or "").strip()
        if not text:
            raise EmptyResponse("The model returned an empty answer.")
        return text
