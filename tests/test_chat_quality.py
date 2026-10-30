"""Offline evaluation set for the fast chat route (Phase I.3): where each kind of message goes, what the
compact prompt asks for, and a style check on mock answers. No model, no network.

Routes: "chat" (fast route, compact prompt, no tools), "agent" (full agent with tools), "research"
(2-tool research agent), or None (handled by code: fixed answers, to-dos, notes, "remember that").
"""

import pytest
from chatquality import quality_issues
from memfakes import FakeIndex

import personal_agent.agent as agent
import personal_agent.chat as chat
from personal_agent.config import DEFAULT_CONFIG_PATH, load_settings
from personal_agent.routing import (
    follow_requested_format,
    is_bare_greeting,
    is_chat_request,
    is_feeling_statement,
    requested_sentences,
)

SETTINGS = load_settings(DEFAULT_CONFIG_PATH, env={})
LOCAL = SETTINGS.providers["ollama-local"]


class Recorder:
    """Records the route each request used and answers with the mock answer for it."""

    calls: list = []
    answers: dict = {}

    def __init__(self, provider, tools_factory):
        pass

    def _answer(self, route, request):
        Recorder.calls.append((route, request))
        return Recorder.answers.get(request, f"{route} answer")

    def ask(self, request, recent_conversation="(none)", memory_context="(none)"):
        return self._answer("agent", request)

    def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
        return self._answer("chat", request)

    def research(self, request, tools):
        return self._answer("research", request)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    Recorder.calls, Recorder.answers = [], {}
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [LOCAL.model])


def session(tmp_path):
    return chat.ChatSession(SETTINGS, LOCAL, lambda q: False, lambda _t: None, assistant_factory=Recorder,
                            workspace=tmp_path, index_factory=lambda *_: FakeIndex())


# --- the evaluation set: (message, expected route, mock answer for the chat route or None) -------------

CASES = [
    # greetings and identity
    ("hi", "chat", "Hi! What can I help you with?"),
    ("Good morning!", "chat", "Good morning. What's on your mind?"),
    ("Who are you?", None, None),
    ("What's your name?", None, None),
    # casual first-person statements (Phase I.3: these now take the fast route)
    ("I'm tired", "chat", "That sounds draining. A short break or an early night might help."),
    ("I had a long day", "chat", "Long days wear you out. I hope you get some time to rest this evening."),
    ("I'm excited about learning Python", "chat",
     "That's a good choice: Python reads almost like English, so you can build useful things early."),
    ("ugh, I am so tired", "chat", "Sorry you're worn out. Rest if you can."),
    ("I'm tired after a long day at work.", "chat",  # 2026-10-28 UI test: the fast route, one model call
     "That sounds like a draining day. Try to give yourself a real break this evening."),
    # general questions
    ("What is a black hole?", "chat",
     "A black hole is a region of space where gravity is so strong that nothing, not even light, can escape. "
     "It forms when a very massive star collapses. Its boundary is called the event horizon."),
    ("explain recursion simply", "chat",
     "Recursion is when a function solves a problem by calling itself on a smaller part of it. As an analogy, "
     "think of opening nested boxes until you reach the last one. Every recursion needs a stopping case."),
    # questions where the model should admit uncertainty
    ("How many grains of sand are on Earth?", "chat",
     "Nobody knows exactly. Rough estimates put it around 10^18 to 10^19 grains, but they depend heavily "
     "on assumptions."),
    ("Who first invented pasta?", "chat",
     "It isn't known for sure. Noodle-like foods appear in several ancient cultures, and the story that "
     "Marco Polo brought pasta to Italy is considered a myth."),
    # capability questions: fixed answers from code, or the chat route saying what it cannot do
    ("What can you do?", None, None),
    ("Can you send an email for me?", "chat",
     "No, I can't send email. I can keep to-dos, notes and memories, chat, and do read-only web research."),
    ("can you play chess?", "chat", "I can't play games, but I'm happy to explain chess rules or strategy."),
    # memory, notes, to-dos and research keep their routes
    ("remember that I like green tea", None, None),
    ("what do you know about me?", None, None),  # answered from saved facts by code (memory_answers.py)
    ("what is my favourite colour?", "agent", None),  # nothing saved about it: the agent, told not to guess
    ("forget memory #1", "agent", None),
    ("I like tea, remember that", "agent", None),
    ("Save a note called ideas: try tea", None, None),
    ("read note ideas", None, None),
    ("summarise my notes", "agent", None),
    ("add a to-do called buy milk", None, None),
    ("show my to-dos", None, None),
    ("I need to buy milk", "agent", None),
    ("research black holes", "research", None),
    ("search the web for llamas", "research", None),
    ("what's the latest news?", "agent", None),
    ("what time is it?", "agent", None),
    ("see https://example.org", "agent", None),
    # first-person lines that are not plain statements: the safe fallback
    ("I wonder what the weather is", "agent", None),
    ("I want you to remind me at 5", "agent", None),
    ("I'm tired?", "agent", None),
    ("I had a long day at work, my boss was rude", "agent", None),
    ("I had a long day yesterday", "agent", None),
    ("I want to learn Python", "agent", None),
    # messages that only mention the keywords: not handled by code, and the safe fallback
    ("what is a to-do list?", "agent", None),
    ("how do people take good notes?", "agent", None),
    ("tell me about computer memory", "agent", None),
]


@pytest.mark.parametrize("text,route,answer", CASES, ids=[c[0] for c in CASES])
def test_every_case_takes_its_route(tmp_path, text, route, answer):
    if answer is not None:
        Recorder.answers[text] = answer
    s = session(tmp_path)
    reply = s.reply(text).text
    assert [c[0] for c in Recorder.calls] == ([] if route is None else [route])
    if route == "chat" and answer is not None:
        assert reply == answer  # the chat route returns the model's answer as written
    s.close()


@pytest.mark.parametrize("text,answer", [(c[0], c[2]) for c in CASES if c[2] is not None],
                         ids=[c[0] for c in CASES if c[2] is not None])
def test_the_mock_answers_pass_the_style_check(text, answer):
    assert quality_issues(answer, question_ok=is_bare_greeting(text)) == []  # a greeting may ask how to help


@pytest.mark.parametrize("text", ["What can you do?", "Who are you?"])
def test_fixed_answers_never_advertise_unsupported_features(tmp_path, text):
    s = session(tmp_path)
    reply = s.reply(text).text
    for line in reply.splitlines():
        if any(word in line.lower() for word in ("recipe", "game", "email", "calendar")):
            assert line.startswith("I can't")
    assert "claims an unsupported ability" not in quality_issues(reply, max_sentences=50)
    s.close()


# --- a requested number of sentences (2026-10-28 UI test) ----------------------------------------------

THREE = "What is a black hole? Explain it simply in three sentences."
# The model's actual answer: three sentences, then a heading and two bullets (one of them wrong).
BLACK_HOLE = (
    "A **black hole** is a region in space where gravity is so strong that nothing, not even light, can escape "
    "from it once it crosses the event horizon. They form when massive stars collapse under their own weight at "
    "the end of their life cycles. These cosmic traps are invisible because they don't emit any light or heat, "
    "though they often distort nearby stars and detectable gravitational waves.\n\n**What is a black hole?**\n"
    "- Gravity exceeds the speed of light in the vicinity.\n- Event horizon acts as a one-way boundary where "
    "nothing escapes."
)
PROSE = BLACK_HOLE.split("\n\n")[0]


def test_headings_and_lists_after_the_requested_sentences_are_dropped(tmp_path):
    Recorder.answers[THREE] = BLACK_HOLE
    s = session(tmp_path)
    reply = s.reply(THREE).text
    assert [c[0] for c in Recorder.calls] == ["chat"]
    assert reply == PROSE
    assert quality_issues(reply, requested=3) == []
    assert s.service.recent_turns(1)[-1].content == PROSE  # history keeps what was shown
    s.close()


def test_the_style_check_flags_the_original_answer():
    assert "heading or list after the requested sentences" in quality_issues(BLACK_HOLE, requested=3)
    assert "longer than asked" in quality_issues("One. Two. Three. Four.", requested=3)
    assert quality_issues("One. Two. Three.", requested=3) == []


EIGHT = "Explain how a black hole forms in detail in eight sentences."
EIGHT_SENTENCES = " ".join(f"Step {n} of the collapse happens here." for n in range(1, 9))


def test_a_longer_requested_answer_takes_the_fast_route_and_is_kept_whole(tmp_path):
    Recorder.answers[EIGHT] = EIGHT_SENTENCES
    s = session(tmp_path)
    reply = s.reply(EIGHT).text
    assert [c[0] for c in Recorder.calls] == ["chat"] and requested_sentences(EIGHT) == 8
    assert reply == EIGHT_SENTENCES  # prose is never cut
    assert quality_issues(reply, requested=8) == []  # the requested length replaces the 3-sentence default
    assert "too long" in quality_issues(reply)  # without the request, 8 sentences would be too long
    assert "longer than asked" in quality_issues(EIGHT_SENTENCES + " One more.", requested=8)
    seven = EIGHT_SENTENCES.rsplit(" Step", 1)[0]
    assert "shorter than asked" in quality_issues(seven, requested=8)  # one short is not what was asked
    s.close()


# --- the Phase I.7 live run (2026-10-28, qwen3.5:2b): what the style check must catch ---------------------

LIVE_GREETING = ("Hello! How can I help you today? If something important is on your mind or if you just need to "
                 "chat for a break, feel free to share.")
LIVE_SKY = ("The sky looks blue because the way sun light scatters through Earth's atmosphere is known as Rayleigh "
            "scattering; it filters out shorter colors like violet and red, making them reach our eyes more strongly "
            "than other wavelengths.")
LIVE_EIGHT = (  # seven sentences for "in eight sentences"
    "A black hole forms when a massive star runs out of gas to fuse or collapses under its own gravity after a "
    "supernova explosion, stretching and thinning a remnant into a tiny point where nothing escapes. Gravity becomes "
    "so intense that space-time curves around it, creating a region called the event horizon from which light cannot "
    "escape. The core usually consists of incredibly dense matter like neutron stars, but if the original star was "
    "even heavier than 20 times the Sun, nothing can hold it together against the pull. Eventually, gravity wins over "
    "all other forces and swallows everything in its path, leaving behind a singularity of infinite density or "
    "surrounded by an accretion disk of glowing plasma. These monsters have existed for billions of years since they "
    "were born from the death of huge ancient stars. When a person dies like every time, your body turns to dust, "
    "which drifts into space until it rains over you later in Earth's history. Scientists think black holes might be "
    "related to early galaxies and dark matter particles that are still unknown to us today."
)


def test_the_live_greetings_closing_offer_is_flagged():
    assert "closing offer" in quality_issues(LIVE_GREETING, question_ok=True)


def test_the_live_eight_sentence_answer_is_flagged_as_short():
    assert quality_issues(LIVE_EIGHT, requested=8) == ["shorter than asked"]


def test_the_live_general_answer_passes_the_style_check_though_it_is_wrong():
    assert quality_issues(LIVE_SKY) == []  # one sentence, no question or offer; its error ("red") is not a style issue


@pytest.mark.parametrize("answer", [
    "Happy to explain more. Feel free to share what you want next.",
    "That is the gist. Feel free to tell me if you want an example.",
    "Hope that helps! Feel free to come back any time.",
])
def test_other_feel_free_closings_are_flagged(answer):
    assert "closing offer" in quality_issues(answer)


# --- concise by default: length, follow-up questions and closing offers ---------------------------------

@pytest.mark.parametrize("text,answer", [
    ("hi", "Hi! What can I help you with?"),
    ("Good evening!", "Good evening. What's on your mind?"),
    ("hello", "Hello! Nice to hear from you."),
])
def test_a_concise_greeting_may_ask_one_question(text, answer):
    assert is_bare_greeting(text) and quality_issues(answer, question_ok=True) == []


@pytest.mark.parametrize("answer", [
    "Hi! What can I help you with? Or would you like a joke?",       # two questions
    "Hi! Let me know if you need anything.",                           # a closing offer
    "Hello! It is good to hear from you. I hope your day is going well. I am here and ready.",  # four sentences
])
def test_a_greeting_still_gets_flagged_for_padding(answer):
    assert quality_issues(answer, question_ok=True) != []


def test_a_short_general_answer_passes():
    answer = ("The sky looks blue because air scatters blue sunlight more than red. "
              "That scattered blue light reaches your eyes from every direction.")
    assert quality_issues(answer) == []


@pytest.mark.parametrize("answer,issue", [
    ("The sky looks blue because air scatters blue light. Would you like to know why sunsets are red?",
     "follow-up question"),
    ("The sky looks blue because air scatters blue light. Let me know if you need anything else.",
     "closing offer"),
    ("The sky looks blue because air scatters blue light. Feel free to ask more!", "closing offer"),
    ("Air scatters light. Blue scatters most. So the sky is blue. Sunsets look red. Clouds look white.",
     "too long"),
])
def test_a_general_answer_with_padding_is_flagged(answer, issue):
    assert issue in quality_issues(answer)


def test_an_unclear_request_may_get_one_question_back():
    assert quality_issues("Do you mean the band or the planet?", question_ok=True) == []
    assert "follow-up question" in quality_issues("Do you mean the band or the planet?")


@pytest.mark.parametrize("request_text,expected", [
    (THREE, 3), ("explain gravity in 2 short sentences", 2), ("in one sentence, what is DNA?", 1),
    ("what is a sentence?", None), ("explain gravity", None), ("write a sentence about cats", None),
])
def test_requested_sentence_counts(request_text, expected):
    assert requested_sentences(request_text) == expected


@pytest.mark.parametrize("request_text,answer", [
    ("What is a black hole?", BLACK_HOLE),                 # no count asked: the answer is left alone
    (THREE, "- one\n- two\n- three"),                       # the answer itself is a list
    (THREE, "First paragraph.\n\nA second paragraph of prose."),  # prose after prose is kept
    (THREE, PROSE),                                         # already one block
    (THREE, ""),
])
def test_other_answers_are_never_changed(request_text, answer):
    assert follow_requested_format(request_text, answer) == answer


def test_the_trim_only_applies_to_the_chat_route(tmp_path):
    Recorder.answers["summarise our plan in three sentences"] = BLACK_HOLE
    s = session(tmp_path)
    assert s.reply("summarise our plan in three sentences").text == BLACK_HOLE  # the full agent: unchanged
    assert [c[0] for c in Recorder.calls] == ["agent"]
    s.close()


# --- the style check flags what the smoke tests saw -----------------------------------------------------

@pytest.mark.parametrize("answer,issue", [
    ("Hello back! Is there anything fresh on your mind today, like a quick note, a story idea, or we just "
     "catching up? \U0001F60A", "emoji"),
    ("Hello back! How are things going?", "stock opener"),
    ("Great question! A black hole is a region of space.", "stock opener"),
    ("I searched the web and found that Python is popular.", "claims a search"),
    ("Sure! I can also manage your recipes and play games with you.", "claims an unsupported ability"),
    ("I'll send that email right away.", "claims an unsupported ability"),
    # 2026-10-28 UI test, "I'm tired after a long day at work.": presumes, advises, then a filler offer
    ("I hear how tired you must be; rest and taking a little break from work will help calm your mind down "
     "soon. Let me know if you need anything else to stay refreshed during those quiet hours.", "closing offer"),
    ("Feel free to ask if you have more questions!", "closing offer"),
    ("What do you mean? Do you want a list? Or a summary?", "more than one question"),
    ("One. Two. Three. Four. Five. Six.", "too long"),
])
def test_the_style_check_flags_bad_answers(answer, issue):
    assert issue in quality_issues(answer)


# --- the compact prompt asks for these behaviours -------------------------------------------------------

def test_the_compact_prompt_asks_for_direct_short_plain_answers():
    flat = " ".join(agent.CHAT_SYSTEM_PROMPT.split())
    for rule in (
        "answer in the first sentence; usually 2 or 3 sentences",
        "For small talk or feelings, write one or two warm, plain sentences, as a friend would: no advice lists "
        "and no guessing how the user feels",
        "If the user asks for a length or format (such as three sentences), give exactly that and add nothing after it",
        "Otherwise no headings or lists, no stock openers, filler, emojis or closing offers such as \"let me know if "
        "you need anything\", and no follow-up question unless the request is unclear",
        "Label an analogy as one; never pass a simplification off as the full truth",
        "If you are not sure, say so instead of guessing",
        "never claim otherwise",
        "You have no tools here and did not search the web: answer from general knowledge",
    ):
        assert rule in flat, rule
    assert "usually 2 to 5 sentences" not in flat and "at most one follow-up question" not in flat


def test_the_compact_prompt_stays_compact():
    assert len(agent.CHAT_SYSTEM_PROMPT) < 1600  # 1,435 characters, ~325 tokens with the chat template


# --- the first-person rule on its own ---------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "I'm tired", "I am tired", "I\u2019m tired", "I had a long day", "I'm excited about learning Python",
    "I feel great today", "I love jazz", "hey, I just finished my run",
])
def test_plain_statements_about_the_user(text):
    assert is_chat_request(text) is (text != "hey, I just finished my run")  # "my" is the safe fallback
    assert is_feeling_statement(text) is (text != "hey, I just finished my run")


@pytest.mark.parametrize("text", [
    "I'm tired, add tea to my to-dos", "I'm tired and I need to finish my report", "I am tired, can you help",
    "I feel like checking the news", "I just read https://example.org", "I was born in 1990",
    "I have a meeting at 5", "I'd like a summary", "I'll be late", "I like tea, remember that",
    "I forgot my keys", "I'm looking it up online", "I'm going to the shop", "I should sleep",
    "I wonder why the sky is blue", "Do I like tea?", "what should I eat", "I am tired\nadd milk",
])
def test_first_person_lines_that_ask_plan_or_share_data_keep_the_safe_route(text):
    assert not is_chat_request(text)


# --- exact sentence counts (2026-10-29 live evaluation, instr-03: two sentences for "in one sentence") ------

from personal_agent.routing import trim_to_requested_sentences  # noqa: E402
from personal_agent.style import sentence_count  # noqa: E402

LIVE_DNA = ("DNA, or deoxyribonucleic acid, acts as the unique set of instructions that tells your body how to build "
            "and maintain every single cell. This genetic code is stored in a twisted ladder-shaped structure made of "
            "four types of chemical building blocks known as nucleotides.")
LIVE_DNA_FIRST = LIVE_DNA.split(" This genetic")[0]


@pytest.mark.parametrize("text,count", [
    ("One. Two! Three?", 3), (LIVE_DNA, 2), (LIVE_DNA_FIRST, 1),
    ("Dr. Smith went home. He slept.", 2), ("The U.S. Army and e.g. the navy.", 1), ("J. K. Rowling wrote it.", 1),
    ("Pi is about 3.14159.", 1), ("It works... and then it stops.", 1), ('Is it? Yes. "Quoted." Done.', 4),
    ("A final sentence without a stop", 1), ("One.\n\nTwo.", 2), ("**DNA** is a *molecule*. It is long.", 2), ("", 0),
])
def test_sentence_count(text, count):
    assert sentence_count(text) == count


@pytest.mark.parametrize("text,count", [
    ("I met Gen. Smith today.", 2),  # an unlisted abbreviation before a capital is counted as an end
    ("He lives in the U.S. Then he moved.", 1),  # a sentence ending on a dotted acronym is not split
    ("it ends here. and this starts in lower case.", 1),  # a lower-case start is not taken as a new sentence
])
def test_the_stated_limits_of_sentence_detection(text, count):
    assert sentence_count(text) == count


def test_the_live_two_sentence_answer_is_trimmed_to_one():
    assert trim_to_requested_sentences("In one sentence, what is DNA?", LIVE_DNA) == LIVE_DNA_FIRST
    assert quality_issues(LIVE_DNA, requested=1) == ["longer than asked"]
    assert quality_issues(LIVE_DNA_FIRST, requested=1) == []


def test_trimming_keeps_the_first_n_sentences_as_written():
    assert trim_to_requested_sentences("Explain it in three sentences.", "A one. B two. C three. D four.") == \
        "A one. B two. C three."
    assert trim_to_requested_sentences("In one sentence?", "**DNA** is a *molecule*. It is long.") == \
        "**DNA** is a *molecule*."
    assert trim_to_requested_sentences("In 2 sentences, why?", "Dr. Who flies. He lands. He leaves.") == \
        "Dr. Who flies. He lands."


@pytest.mark.parametrize("request_text,answer", [
    ("In one sentence, what is DNA?", LIVE_DNA_FIRST),  # already right
    ("Explain how a black hole forms in eight sentences.", "One. Two."),  # too short: nothing is added
    ("Why is the sky blue?", "One. Two. Three. Four."),  # no count asked: the default length is not trimmed
    ("In one sentence, then list three examples.", "One. Two."),  # another format asked as well
    ("Explain it in at least two sentences.", "One. Two. Three."),  # a range, not an exact count
    ("Explain it in three sentences or fewer.", "One. Two. Three. Four."),
    ("Answer in two sentences.", "Intro one. Intro two.\n\n- point one\n- point two"),  # a list: left alone
    ("Answer in one sentence.", "Run this:\n```\nprint(1)\n```\nIt prints. Done."),  # code: left alone
])
def test_answers_that_are_not_trimmed(request_text, answer):
    assert trim_to_requested_sentences(request_text, answer) == answer


def test_the_fast_route_trims_and_records_the_correction(tmp_path, monkeypatch):
    class OneTooMany:
        def __init__(self, provider, tools_factory):
            pass

        def chat(self, request, recent_conversation="(none)", memory_context="(none)", on_text=None):
            return LIVE_DNA

    settings = load_settings(DEFAULT_CONFIG_PATH, env={})
    local = settings.providers["ollama-local"]
    monkeypatch.setattr(chat, "ollama_models", lambda *_: [local.model])
    s = chat.ChatSession(settings, local, lambda q: False, lambda _t: None, assistant_factory=OneTooMany,
                         workspace=tmp_path, index_factory=lambda *_: FakeIndex())
    s.keep_warm = lambda provider: False
    assert s.reply("In one sentence, what is DNA?").text == LIVE_DNA_FIRST
    assert s._corrections == ["kept the first 1 of 2 sentences"]
    assert s.reply("Why is the sky blue?").text == LIVE_DNA and s._corrections == []  # reset per request
    s.close()
