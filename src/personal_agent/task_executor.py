"""G2.5: the task executor. Runs an approved task's steps, one at a time, in dependency order, through
task_runners (the capabilities' own code), and records every result in the task store.

For each step that is ready: the task is checked to be running and its plan unchanged since approval (task_store);
the step is validated again against today's registry and this session's context (task_validation), with its
references resolved from the results of the steps it waits for; a step that asks on its own waits for the person's
answer; then it is claimed in one write transaction (so two executors never both run it), run, and its own result
recorded. A failure is classified, and retried only by the policy below; a step that is not retried is given up, and
the steps that wait for it are skipped. Independent steps keep going, so finished work is never undone by a later
failure. When nothing more can run, the task settles (G2.7 adds the verification it settles with).

Retry policy (on top of task_store's floor, which already refuses an unknown outcome on a non-idempotent step):
- a transient provider failure (a per-minute limit, a timeout, an unreachable or failing server): retried with a
  growing pause, within the step's attempts and the task's limits;
- malformed arguments: never retried here, because a template's arguments are written by code and would fail the same
  way again;
- a tool's refusal, the model's own failure, a permanent provider failure, the budget, a declined confirmation:
  never retried;
- an unknown outcome on a step that changes data: never retried; the person decides (G2.6).
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from personal_agent.task_recovery import intent_for
from personal_agent.task_runners import SUPPORTED, BudgetRefused, StepOutcome, TaskServices, run_step
from personal_agent.task_store import BudgetExhausted, Step, TaskStore, TransitionError
from personal_agent.task_verification import verify
from personal_agent.task_validation import (REFERENCE_KEY, ProposedStep, ValidationContext, references,
                                            validate)


# G2.9: what one model call of each kind is expected to cost, in tokens: a call is refused before it is made when the
# task's measured usage plus this would pass its ceiling. Estimates only decide whether to start; what is charged is
# always the provider's measured count.
MODEL_ESTIMATES = {"plan": 1_500, "research": 4_000}
DEFAULT_ESTIMATE = 2_000


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2  # beyond the first attempt, and never more than the step's max_attempts allows
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0

    def delay(self, attempt: int, retry_after_s: float | None) -> float:
        wait = self.base_delay_s * (2 ** max(0, attempt - 1))
        if retry_after_s is not None:
            wait = max(wait, retry_after_s)
        return min(wait, self.max_delay_s)


@dataclass
class RunReport:
    task_id: str
    status: str
    ran: list[str] = field(default_factory=list)  # step ids claimed by this run, in order
    waiting_for: list[str] = field(default_factory=list)  # steps waiting for the person's own answer
    retries: int = 0
    stopped: str | None = None  # why the run stopped early: budget, cancelled, plan_changed, not_running


class Executor:
    def __init__(self, store: TaskStore, services: TaskServices, context: ValidationContext,
                 policy: RetryPolicy = RetryPolicy(), sleep: Callable[[float], None] = time.sleep,
                 runner: Callable[..., StepOutcome] = run_step, on_progress: Callable[[str, str], None] | None = None):
        self.store = store
        self.services = services
        self.context = context
        self.policy = policy
        self.sleep = sleep
        self.runner = runner
        self.on_progress = on_progress or (lambda step_id, status: None)

    # --- checks before a step runs ---

    def _resolved(self, step: Step, steps: dict[str, Step]) -> dict | None:
        """The step's arguments with each reference replaced by the text its dependency produced; None when a
        reference has nothing to give (that dependency's result has no such text)."""
        args = dict(step.arguments)
        by_ref = {s.ref_id: s for s in steps.values() if s.ref_id}
        for name, ref in references(step.arguments):
            source = by_ref.get(ref[REFERENCE_KEY])
            value = (source.result or {}).get(ref.get("field", "text")) if source is not None else None
            if source is None or source.id not in step.depends_on or not isinstance(value, str) or not value.strip():
                return None
            args[name] = value
        return args

    def _still_valid(self, step: Step, args: dict) -> bool:
        """The step on its own, as it would run now, against today's registry and this context."""
        proposed = ProposedStep(step.ref_id or step.id, step.capability, args, (), step.confirm, step.description)
        task = self.store.get_task(step.task_id)
        context = ValidationContext(self.context.app, self.context.entry, self.context.conditions, task.objective,
                                    self.context.max_steps)
        return validate([proposed], context).ok and step.capability in SUPPORTED

    # --- running ---

    def run(self, task_id: str, max_steps: int | None = None) -> RunReport:
        """Run what can run now. Returns when the task settles, waits for the person, hits a limit, or max_steps
        steps were claimed by this call. Safe to call again (and from two places at once)."""
        task = self.store.get_task(task_id)
        report = RunReport(task_id, task.status)
        if task.status in ("ready", "waiting"):
            try:
                task = self.store.start(task_id)
            except TransitionError as exc:
                report.stopped = "plan_changed" if "changed" in str(exc) else "not_running"
                report.status = self.store.get_task(task_id).status
                return report
        if task.status != "running":
            report.stopped = "not_running"
            return report
        while max_steps is None or len(report.ran) < max_steps:
            if self.store.get_task(task_id).cancel_requested:
                report.stopped = "cancelled"
                break
            steps = {s.id: s for s in self.store.steps(task_id)}
            candidates = sorted((s for s in steps.values() if s.status == "ready" or
                                 (s.status == "awaiting_confirmation" and s.confirmation == "approved")),
                                key=lambda s: s.position)
            outcome = None
            for step in candidates:
                if step.confirm == "step" and step.confirmation != "approved":
                    if step.status == "ready":
                        self.store.ask_step_confirmation(step.id)  # the task waits for the person's own answer
                    if step.id not in report.waiting_for:
                        report.waiting_for.append(step.id)
                    continue
                outcome = self._run_step(step, steps, report)
                if outcome in ("ran", "stop"):
                    break  # read the state again: what this step did may have made others ready
            if outcome != "ran":
                break
        self._finish(task_id)
        report.status = self.store.get_task(task_id).status
        return report

    def _run_step(self, step: Step, steps: dict[str, Step], report: RunReport) -> str:
        args = self._resolved(step, steps)
        try:
            claimed = self.store.start_step(step.id)
        except BudgetExhausted:
            report.stopped = "budget"
            self._halt(step.task_id, "budget_exhausted")
            return "stop"
        except TransitionError:
            return "skipped"  # another executor claimed it, or it can no longer start: the store decided
        report.ran.append(step.id)
        self.on_progress(step.id, "running")
        if args is None or not self._still_valid(step, args):
            self.store.fail_step(step.id, "malformed_arguments", "none", "revalidation_failed")
            self.store.give_up_step(step.id)
            self.on_progress(step.id, "failed")
            return "ran"
        if self._unsafe_reference(step, args):  # G2.10a: a phishing draft is never saved, whoever produced it
            self.store.fail_step(step.id, "tool_rejected", "none", "phishing_replaced")
            self.store.give_up_step(step.id)
            self.on_progress(step.id, "failed")
            return "ran"
        intent = intent_for(claimed, args, self.services.todos, self.services.notes)  # G2.6: before anything changes
        if intent is not None:
            self.store.record_intent(step.id, intent)
        services = dataclasses.replace(self.services, after_model_call=lambda n: self.store.add_usage(step.task_id, n),
                                       before_model_call=self._budget_gate(step))
        outcome = self.runner(step.capability, args, services, self.store.get_task(step.task_id).objective,
                              claimed.confirm == "step" and claimed.confirmation == "approved")
        if outcome.ok:
            self.store.succeed_step(step.id, outcome.result, outcome.effect, outcome.applied_ref)
            self.on_progress(step.id, "succeeded")
            return "ran"
        self.store.fail_step(step.id, outcome.error_class or "tool_rejected", outcome.effect, outcome.error_code,
                             outcome.result or None)
        self.on_progress(step.id, "failed")
        if outcome.error_class == "budget_exhausted":
            report.stopped = "budget"
            self.store.give_up_step(step.id)
            self._halt(step.task_id, "budget_exhausted")
            return "stop"
        if self._should_retry(outcome, claimed, report):
            self.sleep(self.policy.delay(claimed.attempts, outcome.retry_after_s))
            try:
                self.store.retry_step(step.id)
                report.retries += 1
                return "ran"
            except (TransitionError, BudgetExhausted):
                pass  # the store's floor refused it: given up below
        self.store.note_event(step.task_id, f"retry_refused:{outcome.error_class or 'tool_rejected'}", step.id)
        self.store.give_up_step(step.id)
        return "ran"

    def _budget_gate(self, step: Step):
        """G2.9: before each model call, the task's own ceiling: refused when the tokens already measured, plus this
        kind of call's estimate, would pass it (no call is made). Then the app's own admission (the hosted quota,
        daily budget and concurrency), whose release runs after the call."""
        def gate(kind: str):
            task = self.store.get_task(step.task_id)
            ceiling = task.limits.token_ceiling
            if ceiling is not None:
                estimate = MODEL_ESTIMATES.get(kind, DEFAULT_ESTIMATE)
                if task.tokens_used >= ceiling or task.tokens_used + estimate > ceiling:
                    self.store.note_event(step.task_id, "model_call_refused:task_token_ceiling", step.id)
                    raise BudgetRefused("task_token_ceiling")
            return self.services.before_model_call(kind)
        return gate

    @staticmethod
    def _unsafe_reference(step: Step, args: dict) -> bool:
        """G2.10a: text a step takes from another step's result is model-written; it is checked as a chat answer is
        before a tool may store it. Text the person typed (the step's own literal arguments) is left as they wrote it."""
        from personal_agent.answer_checks import looks_like_phishing

        return any(looks_like_phishing(str(args.get(name, ""))) for name, _ref in references(step.arguments))

    def _should_retry(self, outcome: StepOutcome, step: Step, report: RunReport) -> bool:
        return (outcome.error_class == "provider" and outcome.transient and outcome.effect == "none"
                and step.attempts <= self.policy.max_retries and step.attempts < step.max_attempts)

    def _halt(self, task_id: str, reason: str) -> None:
        """A limit was reached: nothing more starts. Failed steps are given up and steps not started are skipped,
        so the task settles with what it did, and says why it stopped."""
        for step in self.store.steps(task_id):
            if step.status == "failed":
                try:
                    self.store.give_up_step(step.id)
                except TransitionError:
                    pass
        self.store.stop_open_steps(task_id, reason)
        self._stop_reason = reason

    def _finish(self, task_id: str) -> None:
        """Settle, with the task-level verification once nothing more can run (G2.7)."""
        steps = self.store.steps(task_id)
        done = all(s.status in ("succeeded", "skipped", "cancelled") or
                   (s.status == "failed" and not (s.error_class == "interrupted" and s.effect == "unknown"))
                   for s in steps)
        result = verify(self.store, task_id, self.services.todos, self.services.notes) if done else None
        self.store.settle(task_id, getattr(self, "_stop_reason", None), result.state if result else None,
                          result.detail() if result else None)
        self._stop_reason = None


__all__ = ["Executor", "RetryPolicy", "RunReport"]
