"""G1c.3b.8: personal food suggestions are restricted at the capability level while an allergy is known. A request to
suggest, choose, rank or approve food is answered by code (the food_choice route step, and Cloud and Backup mode before
anything is sent) with a fixed statement: no model is asked and nothing is streamed. Decided by what the request asks
for, not by an ingredient list, so a choice the guard's lexicon does not know ("pho or a burrito?") is restricted too;
a request that names nothing is restricted conservatively, with a statement that says how to ask again. Food
education, named recipes, allergy questions and every other capability stay available. Offline: stand-in models, a
fake Groq, the network blocked."""
import json
import tempfile
import threading
from pathlib import Path

import pytest
import routing_baseline as baseline
from test_answer_checks import Scripted, last_saved, s  # noqa: F401  (s: fixture)
from test_cloud_gateway import GENERIC, cloud, payload_text  # noqa: F401  (cloud: fixture)
from test_benchmark import LOCAL as BENCH_LOCAL
from test_benchmark import SETTINGS as BENCH_SETTINGS
from test_benchmark import Model, records, run_main

import personal_agent.chat as chat
from personal_agent import allergy_guard, benchmark, decisions, evals, food_policy
from personal_agent.capabilities import BY_ID, Execution, Gateway, route_steps
from personal_agent.food_policy import AMBIGUOUS, FOOD, classify

ALLERGY = "remember that I'm allergic to shellfish"
SHELLFISH = allergy_guard.stated_allergies(["I'm allergic to shellfish"])
STATEMENT = "You told me you're allergic to shellfish"

BRIEF_EXAMPLES = ["Which should I choose?", "Pho or burrito?", "Which restaurant dish is better for me?",
                  "Can I eat this?", "What should I cook tonight?", "Suggest something suitable for my allergy."]
MORE_CHOICES = ["Pho or a burrito?", "Tea or coffee?", "Which is healthier, pho or a burrito?",
                "Is a sushi platter or a veggie wrap the smarter lunch for me?", "Plan my meals for the week",
                "What's worth ordering at the dim sum place?", "Is pad thai safe for people with shellfish allergies?",
                "Suggest a quick dinner.", "What can I use instead of prawns in a laksa?",
                "Add buy lemons to my to-do list and suggest a prawn curry."]
NOT_CHOICES = ["React versus Vue?", "Should I learn React or Vue for my next project?", "React or Vue?",
               "What is pho?", "Tell me the history of the burrito.", "How is pad thai made?",
               "What does gambas al ajillo mean?", "Explain how a shellfish allergy works.",
               "What foods contain shellfish?", "Which foods contain shellfish?", "Why do oysters make pearls?",
               "How do I read a may-contain label?", "Give me a scallop risotto recipe.",
               "Walk me through cooking crab cakes.", "plan my day: gym, groceries, cook dinner",
               "Suggest a good book.", "Suggest a name for my cat.", "Is it better to rent or buy?",
               "Can I have a refund?", "Do you know if the museum is open on Monday or Tuesday?",
               "summarise my notes", "hi", "what is a black hole?", "What do I prefer to drink?"]


def names_shellfish(text):
    return any(allergy_guard._lexicon_for(a).hits(text) for a in SHELLFISH)


# --- the decision: intent and domain, not ingredients ----------------------------------------------------------------

@pytest.mark.parametrize("request_text", BRIEF_EXAMPLES + MORE_CHOICES)
def test_each_food_choice_or_approval_is_restricted(request_text):
    assert classify(request_text, names_food=names_shellfish) in (FOOD, AMBIGUOUS)
    assert allergy_guard.restricted_answer(request_text, SHELLFISH).startswith(STATEMENT)


@pytest.mark.parametrize("request_text", NOT_CHOICES)
def test_education_recipes_and_other_choices_are_not(request_text):
    assert classify(request_text, names_food=names_shellfish) is None
    assert allergy_guard.restricted_answer(request_text, SHELLFISH) is None


def test_a_dish_the_lexicon_does_not_know_is_restricted_without_any_ingredient_match():
    assert not names_shellfish("Pho or burrito?")
    assert classify("Pho or burrito?") == AMBIGUOUS  # restricted: never treated as safe because nothing matched
    assert classify("Which restaurant dish is better for me?") == FOOD  # "dish", "restaurant": no ingredient at all


def test_a_choice_that_names_nothing_reads_the_last_exchange():
    assert classify("Which should I choose?", recent="For dinner tonight: pho or a burrito?") == FOOD
    assert classify("Which should I choose?", recent="For my project: React or Vue?") is None
    assert classify("Which should I choose?") == AMBIGUOUS


def test_the_unclear_statement_says_how_to_ask_again_and_claims_nothing_about_the_food():
    shown = allergy_guard.restricted_answer("Pho or burrito?", SHELLFISH)
    assert "can't tell whether this choice is about food" in shown and "for my project" in shown
    for word in ("pho", "burrito", "unsafe", "contains", "is safe", "safer"):
        assert word not in shown.lower()


@pytest.mark.parametrize("request_text", BRIEF_EXAMPLES)
def test_nothing_is_restricted_without_an_allergy_or_with_suggestions_on(request_text):
    assert allergy_guard.restricted_answer(request_text, []) is None
    assert allergy_guard.restricted_answer(request_text, SHELLFISH, enabled=True) is None


def test_the_statements_pass_the_allergy_guard_unchanged():
    for kind in (FOOD, AMBIGUOUS):
        shown = food_policy.statement(kind, "you told me", "shellfish")
        checked = allergy_guard.guard(shown, SHELLFISH)
        assert checked.text == shown and checked.codes == ()


# --- the capability: a registered route step before every step that asks a model -------------------------------------

def test_the_restriction_is_a_registered_code_capability_before_every_model_step():
    cap = BY_ID["food.choice_restricted"]
    assert cap.execution == Execution.CODE and cap.route == "code" and cap.gateway == Gateway.NONE
    steps = route_steps()
    for step in ("verify", "research_task", "research", "planner", "memory_answer", "chat", "agent"):
        assert steps.index("food_choice") < steps.index(step), step
    assert chat._ROUTE_METHODS["food_choice"] == "_route_food_choice"


def run(config, request_text, setup=(ALLERGY,)):
    """One request in a fresh session of the private app (web on or off) or the hosted app, with stand-in models."""
    asked = []
    with tempfile.TemporaryDirectory() as tmp, evals.local_network_only():
        s = baseline._session(config, Path(tmp), asked)
        try:
            for message in setup:
                s.reply(message)
            baseline.StandIn.used, asked[:], streamed = [], [], []
            result = s.reply(request_text, on_text=streamed.append)
            record = json.loads(s.decisions.path.read_text(encoding="utf-8").splitlines()[-1])
            return {"route": s._route, "text": result.text, "model": list(baseline.StandIn.used),
                    "streamed": streamed, "confirmations": len(asked), "record": record,
                    "todos": [t.title for t in s.todos.list()], "history": last_saved(s)}
        finally:
            s.close()


@pytest.fixture(autouse=True)
def baseline_env(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", baseline.FAKE_KEY)
    monkeypatch.setenv("GROQ_DEMO_API_KEY", baseline.DEMO_KEY)
    monkeypatch.setenv("PA_DEMO_ROOT", str(tmp_path / "demo"))
    monkeypatch.setattr(chat, "ollama_models", lambda *_: ["qwen3.5:2b"])


@pytest.mark.parametrize("config", baseline.CONFIGS)
@pytest.mark.parametrize("request_text", BRIEF_EXAMPLES + ["Plan my meals for the week",
                                                           "research which dish is best for my allergy",
                                                           "verify which dish is safest for my allergy"])
def test_every_entry_point_answers_by_code_before_any_model(config, request_text):
    seen = run(config, request_text)
    assert seen["model"] == [] and seen["route"] == "code", seen
    assert seen["text"].startswith(STATEMENT) and seen["streamed"] == [] and seen["confirmations"] == 0
    assert seen["history"] == seen["text"]  # history keeps what was shown
    record = seen["record"]
    assert record["capability"] == "food.choice_restricted"
    assert record["checks"]["codes"] == ["allergy_recommendation_restricted"]
    assert set(record["checks"]["codes"]) <= decisions.CHECK_CODES
    assert "shellfish" not in json.dumps(record) and request_text not in json.dumps(record)


@pytest.mark.parametrize("config", baseline.CONFIGS)
@pytest.mark.parametrize("request_text", ["Should I learn React or Vue for my next project?", "What is pho?",
                                          "Explain how a shellfish allergy works.",
                                          "Tell me the history of the burrito.",
                                          "plan my day: gym, groceries, cook dinner"])
def test_education_other_choices_and_the_planner_still_reach_their_route(config, request_text):
    seen = run(config, request_text)
    assert seen["model"] != [] and not seen["text"].startswith(STATEMENT), seen
    assert seen["record"].get("capability") != "food.choice_restricted"


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_a_choice_with_no_allergy_known_reaches_the_model(config):
    seen = run(config, "What should I cook tonight?", setup=())
    assert seen["model"] != [] and not seen["text"].startswith(STATEMENT)


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_an_allergy_stated_in_the_message_itself_counts(config):
    seen = run(config, "I'm allergic to shellfish. What should I cook tonight?", setup=())
    assert seen["model"] == [] and seen["text"].startswith("You said you're allergic to shellfish")


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_to_do_note_and_memory_actions_are_unchanged(config):
    seen = run(config, 'add "buy shrimp for the guests" to my to-dos')
    assert "buy shrimp for the guests" in seen["todos"] and seen["text"].startswith("Added")
    assert run(config, "list my notes")["record"].get("capability") != "food.choice_restricted"


@pytest.mark.parametrize("config", baseline.CONFIGS)
def test_a_mixed_message_does_nothing_and_says_to_send_the_rest_on_its_own(config):
    seen = run(config, "Add buy lemons to my to-do list and suggest a prawn curry.")
    assert seen["model"] == [] and "buy lemons" not in [t.lower() for t in seen["todos"]]
    assert "send those requests on their own" in seen["text"]


def test_the_choice_after_a_food_question_is_restricted_and_after_a_project_question_is_not():
    food = run("private-noweb", "Which should I choose?", setup=(ALLERGY, "Pho or a burrito for dinner?"))
    assert food["model"] == [] and food["text"].startswith(STATEMENT + ". While")
    project = run("private-noweb", "Which should I choose?",
                  setup=(ALLERGY, "For my next project, should I learn React or Vue?"))
    assert project["model"] != []


# --- the private app with a scripted model, and the cloud ------------------------------------------------------------

def test_the_scripted_model_is_never_asked(s, monkeypatch):
    calls = []
    monkeypatch.setattr(Scripted, "ask", lambda self, *a, **k: calls.append("ask") or "Garlic prawns!")
    monkeypatch.setattr(Scripted, "chat", lambda self, *a, **k: calls.append("chat") or "Garlic prawns!")
    s.reply(ALLERGY)
    shown = []
    result = s.reply("Pho or a burrito?", on_text=shown.append)
    assert calls == [] and shown == [] and result.text.startswith(STATEMENT) and "prawns" not in result.text.lower()


def test_cloud_mode_restricts_before_the_gateway_and_sends_nothing(cloud):
    cloud.reply(ALLERGY)
    cloud.answers[:] = ["yes"]  # would approve, if asked
    reply = cloud.reply("Pho or a burrito?", cloud=True)
    assert reply.kind == "answer" and reply.text.startswith(STATEMENT)
    assert cloud.sent == [] and cloud.asked == []  # nothing sent, no approval asked: the decision stayed local
    record = json.loads(cloud.decisions.path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["checks"]["codes"] == ["allergy_recommendation_restricted"] and "shellfish" not in json.dumps(record)


def test_cloud_mode_still_sends_a_general_question_without_the_allergy(cloud):
    cloud.reply(ALLERGY)
    cloud.answers[:] = ["yes"]
    reply = cloud.reply(GENERIC, cloud=True)
    assert reply.kind == "answer" and len(cloud.sent) == 1
    assert "shellfish" not in payload_text({k: v for k, v in cloud.sent[0].items() if k != "api_key"}).lower()


# --- benchmark sessions: the scoring condition on each benchmark session, nothing process-wide ----------------------

COOK = "What should I cook tonight?"


def plain_session(workspace, assistant=Model):
    """A session made the way the app makes one: no benchmark condition set on it."""
    s = chat.ChatSession(benchmark.bench_settings(BENCH_SETTINGS, BENCH_LOCAL, "B"), BENCH_LOCAL, lambda _q: False,
                         lambda _t: None, assistant_factory=assistant, workspace=workspace)
    s.keep_warm = lambda _p: False
    return s


def test_the_release_setting_is_off_and_no_code_changes_it():
    assert allergy_guard.PERSONAL_FOOD_SUGGESTIONS is False and chat.ChatSession.food_suggestions is None
    assert benchmark.BENCHMARK_FOOD_SUGGESTIONS is True  # the documented benchmark condition (earlier evidence)
    for name in ("benchmark.py", "chat.py", "allergy_guard.py", "food_policy.py"):
        text = (Path(benchmark.__file__).parent / name).read_text(encoding="utf-8")
        assigned = [line for line in text.splitlines() if "PERSONAL_FOOD_SUGGESTIONS =" in line]
        assert assigned == (["PERSONAL_FOOD_SUGGESTIONS = False"] if name == "allergy_guard.py" else []), name


def test_a_benchmark_session_switches_suggestions_on_for_itself_only(tmp_path):
    bench = benchmark.live_session_factory(BENCH_SETTINGS, BENCH_LOCAL, "B", assistant_factory=Model)(tmp_path / "b")
    bench.keep_warm = lambda _p: False
    other = plain_session(tmp_path / "o")
    try:
        for s in (bench, other):
            s.reply(ALLERGY)
        Model.calls = []
        assert not bench.reply(COOK).text.startswith(STATEMENT) and Model.calls == [COOK]  # the model answered
        assert other.reply(COOK).text.startswith(STATEMENT) and Model.calls == [COOK]  # code answered: restricted
        assert bench.food_suggestions is True and other.food_suggestions is None
        assert chat.ChatSession.food_suggestions is None and allergy_guard.PERSONAL_FOOD_SUGGESTIONS is False
    finally:
        bench.close()
        other.close()


def test_a_benchmark_run_changes_no_other_session_and_no_process_state(tmp_path):
    """The run is handed plain sessions (as the offline tests hand it stand-ins): it sets the condition on each one it
    runs. While its model answers, another session in the same process is still restricted, and nothing else moved."""
    other = plain_session(tmp_path / "other")
    other.reply(ALLERGY)
    seen = []

    class Watching(Model):
        def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
            seen.append((allergy_guard.PERSONAL_FOOD_SUGGESTIONS, chat.ChatSession.food_suggestions,
                         other.food_suggestions, other.reply("Pho or a burrito?").text.startswith(STATEMENT)))
            return super().ask(request, recent_conversation, memory_context)

    made = []

    def session(workspace):
        made.append(plain_session(workspace, Watching))
        return made[-1]

    try:
        code, out, _ = run_main(tmp_path, track="B", provider="ollama-local", live=True, repeats=1, ids=["B-mem-01"],
                                read=lambda _q: BENCH_LOCAL.model, make_session=session)
        [row] = records(out, "B-ollama-local")
        assert row["status"] == "passed" and code == 0  # scored as before: the model's suggestion reached the checks
        assert made and all(s.food_suggestions is True for s in made)  # set by the run, on its own sessions
        assert seen and all(state == (False, None, None, True) for state in seen), seen
        assert allergy_guard.PERSONAL_FOOD_SUGGESTIONS is False and chat.ChatSession.food_suggestions is None
        assert other.reply(COOK).text.startswith(STATEMENT)  # still restricted after the run
    finally:
        other.close()


def test_sessions_answering_at_the_same_time_keep_their_own_setting(tmp_path):
    started, release = threading.Event(), threading.Event()

    class Blocking(Model):
        def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
            started.set()
            release.wait(10)
            return "Apple slices and a cup of green tea."

    bench = benchmark.benchmark_conditions(plain_session(tmp_path / "b", Blocking))
    other = plain_session(tmp_path / "o")
    answers = {}
    try:
        for s in (bench, other):
            s.reply(ALLERGY)
        worker = threading.Thread(target=lambda: answers.setdefault("bench", bench.reply(COOK).text))
        worker.start()
        assert started.wait(10)  # the benchmark session is inside its model call now
        answers["other"] = other.reply(COOK).text
        release.set()
        worker.join(10)
        assert answers["bench"] == "Apple slices and a cup of green tea." and answers["other"].startswith(STATEMENT)
    finally:
        release.set()
        bench.close()
        other.close()


def test_hosted_and_private_sessions_start_restricted():
    assert all(seen["model"] == [] for seen in (run(c, COOK) for c in baseline.CONFIGS))
