"""Regressions from the live research run (2026-10-22): correct links with parentheses were
marked unverified, and Wikipedia's language menu filled the page-text budget. Offline only."""

import pytest

from personal_agent.research import UNVERIFIED, RequestLog, finalize_answer, normalise_url, split_url
from personal_agent.web import Page, Response, extract_page

PYTHON = "https://en.wikipedia.org/wiki/Python_(programming_language)"

# The answer qwen3.5:4b actually wrote in the live run.
LIVE_ANSWER = (
    "Based on the fetched Wikipedia page:\n"
    "1.  Python is used as an introductory programming language that is widely taught to beginners due to its "
    f"emphasis on code readability and simplicity [{PYTHON}].\n"
    "2.  It is a high-level, general-purpose programming language commonly used in diverse fields such as web "
    "development (e.g., Django, Flask), data science and machine learning (e.g., NumPy, Pandas, PyTorch), and "
    f"automation scripting due to its extensive standard library and support for multiple programming paradigms [{PYTHON}]."
)


def log_with(*urls, title="Python (programming language) - Wikipedia"):
    log = RequestLog(searches=1, search_results=5, fetches=1)
    for url in urls:
        log.allow(url)
    log.pages.append(Page(url=urls[0], title=title))
    return log


# --- citations with parentheses ---

def test_live_answer_citations_are_recognised_as_retrieved():
    out = finalize_answer(LIVE_ANSWER, log_with(PYTHON))
    assert UNVERIFIED not in out and "Note:" not in out
    assert out.startswith(LIVE_ANSWER)  # the answer itself is untouched
    assert out.endswith(f"Sources checked:\n- Python (programming language) - Wikipedia: {PYTHON}")


@pytest.mark.parametrize("raw, url, tail", [
    (f"{PYTHON}].", PYTHON, "]."),
    (f"{PYTHON}).", PYTHON, ")."),                    # inside (…) with a full stop
    (f"{PYTHON})", PYTHON, ")"),                      # markdown [text](url)
    (f"{PYTHON})).", PYTHON, "))."),                  # ((url)).
    ("https://example.com/a)", "https://example.com/a", ")"),
    ("https://example.com/a],", "https://example.com/a", "],"),
    ("https://example.com/a?b=1.", "https://example.com/a?b=1", "."),
    ("https://example.com/x_(y)_(z)", "https://example.com/x_(y)_(z)", ""),
    ("https://example.com/a**", "https://example.com/a", "**"),  # markdown bold
    ("https://example.com/", "https://example.com/", ""),
])
def test_split_url(raw, url, tail):
    assert split_url(raw) == (url, tail)


@pytest.mark.parametrize("text", [
    f"See [Wikipedia]({PYTHON}).",
    f"Python is popular (see {PYTHON}).",
    f"Source: {PYTHON}",
    f"Source: <{PYTHON}>",
    f"`{PYTHON}`",
])
def test_retrieved_link_is_accepted_in_common_formats(text):
    out = finalize_answer(text, log_with(PYTHON))
    assert UNVERIFIED not in out and out.startswith(text)


def test_encoded_and_plain_parentheses_match():
    encoded = "https://en.wikipedia.org/wiki/Python_%28programming_language%29"
    assert normalise_url(encoded) == normalise_url(PYTHON)
    assert UNVERIFIED not in finalize_answer(f"See {encoded}.", log_with(PYTHON))


def test_invented_links_with_parentheses_are_still_flagged_whole():
    java = "https://en.wikipedia.org/wiki/Java_(programming_language)"
    out = finalize_answer(f"Like Java [{java}].", log_with(PYTHON))
    assert f"[{java} {UNVERIFIED}]." in out  # marker after the whole URL, bracket kept
    assert "Note: 1 link(s)" in out


# --- page extraction: menus must not fill the text budget ---

LANGUAGES = ["Afrikaans", "Alemannisch", "Aragonés", "العربية", "অসমীয়া", "Asturianu", "Azərbaycanca", "Basa Bali",
             "Беларуская", "Български", "বাংলা", "Brezhoneg", "Bosanski", "Català", "Cebuano", "Čeština", "Cymraeg",
             "Dansk", "Deutsch", "Ελληνικά", "Esperanto", "Español", "Eesti", "Euskara", "فارسی", "Suomi", "Français",
             "Galego", "עברית", "हिन्दी", "Hrvatski", "Magyar", "Bahasa Indonesia", "Italiano", "日本語", "한국어", "Latina",
             "Nederlands", "Norsk bokmål", "Polski", "Português", "Русский", "Svenska", "தமிழ்", "ไทย", "Türkçe",
             "Українська", "Tiếng Việt", "中文"]
LEAD = ("Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code "
        "readability with the use of significant indentation.")


def language_list(with_classes=True):
    items = "".join(
        (f'<li class="interlanguage-link interwiki-{i}"><a href="https://x{i}.wikipedia.org/wiki/Python" lang="x{i}">'
         f"{name}</a></li>") if with_classes else f'<li><a href="https://x{i}.wikipedia.org/wiki/Python">{name}</a></li>'
        for i, name in enumerate(LANGUAGES))
    if with_classes:
        return (f'<div id="p-lang-btn" class="vector-dropdown mw-portlet mw-portlet-lang">'
                f'<ul class="vector-menu-content-list">{items}</ul>'
                '<div class="after-portlet"><a href="#edit">Edit links</a></div></div>')
    return f"<ul>{items}</ul>"


def wikipedia_like(lang_menu):
    return f"""<html><head><title>Python (programming language) - Wikipedia</title></head><body>
<a class="mw-jump-link" href="#bodyContent">Jump to content</a>
<div role="search"><input name="search"><span>Search</span></div>
<h1>Python (programming language)</h1>
{lang_menu}
<div class="mw-content-ltr mw-parser-output">
<table class="infobox"><tr><th>Paradigm</th><td>Multi-paradigm: object-oriented, procedural</td></tr>
<tr><th>Designed by</th><td>Guido van Rossum</td></tr></table>
<p>{LEAD}</p>
<h2>Uses</h2><p>Python is used for web development with frameworks such as Django and Flask.</p>
</div></body></html>"""


def extract(html, max_chars=6000):
    return extract_page(Response(PYTHON, 200, "text/html", html.encode("utf-8"), "utf-8"), max_chars)


@pytest.mark.parametrize("with_classes", [True, False], ids=["wikipedia-markup", "no-class-names"])
def test_language_menu_is_dropped(with_classes):
    text = extract(wikipedia_like(language_list(with_classes))).text
    for name in ("Afrikaans", "Alemannisch", "Deutsch", "日本語", "中文"):
        assert name not in text
    assert LEAD in text and "Django and Flask" in text


def test_lead_paragraph_fits_a_small_budget_now():
    # Live run: ~1,500 of the 6,000 characters were language names before the article began.
    page = extract(wikipedia_like(language_list()), max_chars=600)
    assert LEAD in page.text
    assert "Jump to content" not in page.text and "Edit links" not in page.text


def test_content_lists_with_some_links_are_kept():
    items = "".join(f"<li>Python is used for <a href='/w{i}'>topic {i}</a> in many real projects today.</li>"
                    for i in range(10))
    text = extract(f"<html><body><ul>{items}</ul></body></html>").text
    assert text.count("in many real projects today.") == 10


def test_short_link_lists_are_kept():
    items = "".join(f"<li><a href='/s{i}'>See also {i}</a></li>" for i in range(3))
    text = extract(f"<html><body><p>Intro.</p><ul>{items}</ul></body></html>").text
    assert "See also 0" in text and "See also 2" in text


def test_menu_inside_a_content_list_is_dropped_but_content_kept():
    menu = "".join(f"<li><a href='/m{i}'>Menu entry {i}</a></li>" for i in range(12))
    html = f"<html><body><ul><li>Real point one.</li><li>Nested: <ul>{menu}</ul></li><li>Real point two.</li></ul></body></html>"
    text = extract(html).text
    assert "Real point one." in text and "Real point two." in text and "Menu entry" not in text


@pytest.mark.parametrize("attrs", ['role="navigation"', 'role="banner"', 'class="sidebar"', 'class="site-menu"',
                                  'id="toc"', 'class="navbox"', 'class="cookie-banner"', 'class="noprint"'])
def test_marked_boilerplate_is_dropped(attrs):
    text = extract(f"<html><body><div {attrs}>BOILERPLATE TEXT</div><p>Body text.</p></body></html>").text
    assert "BOILERPLATE TEXT" not in text and "Body text." in text


@pytest.mark.parametrize("attrs", ['class="stock-chart"', 'class="menuetto-history"', 'id="tocantins"',
                                  'class="article-body"'])
def test_similar_names_are_not_mistaken_for_boilerplate(attrs):
    text = extract(f"<html><body><div {attrs}>KEEP THIS TEXT</div></body></html>").text
    assert "KEEP THIS TEXT" in text


# --- live run 2026-10-23 (Phase C.4): the real page gave 0 characters, because Wikipedia's
# page-wide settings classes on <html> and <body> contain "menu" and "toc" ---

# Modelled on Wikipedia's current (Vector 2022) skin.
VECTOR_HTML_CLASSES = ("client-js vector-feature-language-in-header-enabled vector-feature-page-tools-pinned-disabled "
                       "vector-feature-toc-pinned-clientpref-1 vector-feature-main-menu-pinned-disabled "
                       "vector-feature-limited-width-clientpref-1 skin-theme-clientpref-day vector-sticky-header-enabled "
                       "vector-toc-available")
VECTOR_BODY_CLASSES = ("skin--responsive skin-vector skin-vector-search-vue mediawiki ltr sitedir-ltr mw-hide-empty-elt "
                       "ns-0 ns-subject mw-editable page-Python_programming_language skin-vector-2022 action-view "
                       "vector-main-menu-pinned-disabled")


def vector_2022_page():
    return f"""<!DOCTYPE html><html class="{VECTOR_HTML_CLASSES}" lang="en" dir="ltr">
<head><title>Python (programming language) - Wikipedia</title></head>
<body class="{VECTOR_BODY_CLASSES}">
<a class="mw-jump-link" href="#bodyContent">Jump to content</a>
<div class="vector-header-container"><header class="vector-header mw-header">
  <div id="vector-main-menu-dropdown" class="vector-dropdown vector-main-menu-dropdown">
    <div id="vector-main-menu" class="vector-main-menu vector-pinnable-element">MAIN MENU Contents Current events</div>
  </div>
  <div id="p-search" role="search" class="vector-search-box">Search Wikipedia</div>
</header></div>
<div class="mw-page-container"><div class="mw-page-container-inner">
<div class="vector-sidebar-container"><div id="mw-navigation">SIDEBAR Help Learn to edit</div></div>
<div class="mw-content-container">
<main id="content" class="mw-body">
  <div class="vector-column-start"><nav id="mw-panel-toc" class="vector-toc-landmark">TOC History Design</nav></div>
  <header class="mw-body-header vector-page-titlebar"><h1 id="firstHeading">Python (programming language)</h1>
    {language_list()}
  </header>
  <div id="bodyContent" class="vector-body">
    <div id="mw-content-text" class="mw-body-content"><div class="mw-content-ltr mw-parser-output" lang="en" dir="ltr">
      <div role="note" class="hatnote navigation-not-searchable">For other uses, see Python.</div>
      <table class="infobox vevent"><tr><th>Designed by</th><td>Guido van Rossum</td></tr></table>
      <p>{LEAD}</p>
      <div class="mw-heading mw-heading2"><h2 id="Uses">Uses</h2></div>
      <p>Python is used for web development with frameworks such as Django and Flask.</p>
      <div role="navigation" class="navbox">NAVBOX Python implementations</div>
    </div></div>
  </div>
</main>
</div></div></div>
<footer id="footer" class="mw-footer">FOOTER Privacy policy</footer>
</body></html>"""


def test_wikipedia_page_wide_classes_do_not_hide_the_article():
    page = extract(vector_2022_page())
    assert LEAD in page.text and "Django and Flask" in page.text and "Guido van Rossum" in page.text
    assert "For other uses, see Python." in page.text  # a hatnote is content, not navigation
    assert page.title == "Python (programming language) - Wikipedia"


def test_wikipedia_furniture_is_still_dropped():
    text = extract(vector_2022_page()).text
    for furniture in ("Jump to content", "MAIN MENU", "Search Wikipedia", "SIDEBAR", "TOC History", "Afrikaans",
                      "Edit links", "NAVBOX", "FOOTER"):
        assert furniture not in text, furniture


def test_wikipedia_lead_fits_a_small_budget():
    page = extract(vector_2022_page(), max_chars=600)
    assert LEAD in page.text


@pytest.mark.parametrize("tag", ["html", "body", "main", "article"])
@pytest.mark.parametrize("attrs", ['class="site-menu toc sidebar"', 'id="toc"', 'role="navigation"',
                                  'class="cookie-consent-pending"'])
def test_page_level_elements_are_never_treated_as_boilerplate(tag, attrs):
    inner = "<p>KEEP THIS TEXT</p>"
    if tag == "html":
        html = f"<html {attrs}><body>{inner}</body></html>"
    elif tag == "body":
        html = f"<html><body {attrs}>{inner}</body></html>"
    else:
        html = f"<html><body><{tag} {attrs}>{inner}</{tag}></body></html>"
    assert "KEEP THIS TEXT" in extract(html).text


def test_boilerplate_inside_main_or_article_is_still_dropped():
    html = ("<html><body><main class='menu'><article class='toc'><div class='sidebar'>SIDEBAR TEXT</div>"
            "<p>Body text.</p></article></main></body></html>")
    text = extract(html).text
    assert "Body text." in text and "SIDEBAR TEXT" not in text
