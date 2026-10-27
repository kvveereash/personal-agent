"""The UI's look: "graphite", a neutral near-black theme with a single indigo accent.

Two layers. flags() sets Streamlit's own theme options when launch.py starts the app, so every widget
(alerts, code blocks, buttons, the chat input) is drawn in the same palette. apply() adds the finishing
CSS that Streamlit has no options for: a "PA" monogram mark (title, sidebar and assistant avatar), plain
assistant replies, the person's messages as right-aligned bubbles, a composer card, a centred welcome
while the conversation is empty, and a soft entrance animation. Fonts come from the operating system: the page loads
nothing from the internet.

Importing this module does not import Streamlit (launch.py imports it before Streamlit is running).
"""

from __future__ import annotations

ACCENT = "#8B7CF6"  # violet: focus rings, links, the primary colour Streamlit uses for widgets
BACKGROUND = "#0B0B0D"
SURFACE = "#151518"
RAISED = "#1D1D22"  # the person's message bubbles
SIDEBAR = "#0F0F12"
BORDER = "#26262C"
TEXT = "#EDEDF0"
MUTED = "#8D8D97"
# The brand mark: one indigo hue in three shades, with a white "PA" monogram.
MARK = "linear-gradient(145deg, #A398FA 0%, #7B6AF4 55%, #5F4DE8 100%)"

OPTIONS = {
    "theme.base": "dark",
    "theme.primaryColor": ACCENT,
    "theme.backgroundColor": BACKGROUND,
    "theme.secondaryBackgroundColor": SURFACE,
    "theme.textColor": TEXT,
    "theme.borderColor": BORDER,
    "theme.showWidgetBorder": "true",
    "theme.baseRadius": "large",
    "theme.buttonRadius": "medium",
    "theme.linkColor": "#B4A9FF",
    "theme.codeBackgroundColor": "#121215",
    "theme.sidebar.backgroundColor": SIDEBAR,
    "theme.sidebar.secondaryBackgroundColor": "#17171B",
    "theme.showSidebarBorder": "true",
    "client.toolbarMode": "minimal",  # no developer menu or deploy button
}

FONT = '"Segoe UI Variable Text", "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif'
MONO = '"Cascadia Code", "JetBrains Mono", Consolas, "SF Mono", Menlo, monospace'

CSS = f"""
<style>
:root {{
  --pa-accent: {ACCENT};
  --pa-bg: {BACKGROUND};
  --pa-surface: {SURFACE};
  --pa-raised: {RAISED};
  --pa-border: {BORDER};
  --pa-text: {TEXT};
  --pa-muted: {MUTED};
  --pa-mark: {MARK};
}}

/* The "PA" mark: a rounded indigo square, sized in ems of its own font size */
[data-testid="stMainBlockContainer"] h1::before,
[data-testid="stSidebar"] h2::before,
[data-testid="stChatMessageAvatarAssistant"]::before {{
  content: "PA";
  flex: none;
  display: grid;
  place-items: center;
  width: 2.5em;
  height: 2.5em;
  border-radius: 30%;
  background: var(--pa-mark);
  color: #FFFFFF;
  font-family: {FONT};
  font-weight: 700;
  letter-spacing: 0.02em;
  line-height: 1;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 4px 14px rgba(95, 77, 232, 0.32);
}}

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], textarea, button {{
  font-family: {FONT};
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}}
code, pre {{ font-family: {MONO}; }}

/* Page: flat graphite with one faint light source at the top */
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(900px 380px at 50% -160px, rgba(139, 124, 246, 0.09), transparent 70%), {BACKGROUND};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ max-width: 780px; padding-top: 3rem; padding-bottom: 2rem; }}

/* Title with the mark in front */
[data-testid="stMainBlockContainer"] h1 {{
  display: flex;
  align-items: center;
  gap: 0.7rem;
  font-size: 1.55rem;
  font-weight: 650;
  letter-spacing: -0.03em;
  color: var(--pa-text);
  padding-bottom: 0.15rem;
}}
[data-testid="stMainBlockContainer"] h1::before {{ font-size: 0.7rem; }}
[data-testid="stMainBlockContainer"] [data-testid="stHeaderActionElements"] {{ display: none; }}
[data-testid="stCaptionContainer"] {{ color: var(--pa-muted); }}

/* Empty conversation: a centred welcome instead of a title in the corner */
[data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) {{ padding-top: 20vh; }}
[data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) h1 {{
  flex-direction: column;
  gap: 1.1rem;
  font-size: 2.35rem;
  letter-spacing: -0.04em;
  text-align: center;
}}
[data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) h1::before {{
  font-size: 1.35rem;
  letter-spacing: 0;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.3), 0 18px 50px rgba(95, 77, 232, 0.38);
}}
[data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) [data-testid="stCaptionContainer"] {{
  text-align: center;
  max-width: 30rem;
  margin: 0 auto;
  font-size: 0.95rem;
}}

/* Sidebar: quiet panel, compact status */
[data-testid="stSidebar"] {{ border-right: 1px solid var(--pa-border); }}
[data-testid="stSidebar"] h2 {{
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 1.05rem;
  font-weight: 650;
  letter-spacing: -0.02em;
}}
[data-testid="stSidebar"] h2::before {{ font-size: 0.56rem; box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28); }}
[data-testid="stSidebar"] [data-testid="stHeaderActionElements"] {{ display: none; }}
[data-testid="stSidebar"] [data-testid="stAlert"] {{ font-size: 0.86rem; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: 0.8rem; line-height: 1.55; }}
[data-testid="stSidebar"] hr {{ border-color: var(--pa-border); }}

/* Messages: the assistant writes on the page, the person's words sit in a bubble on the right */
[data-testid="stChatMessage"] {{
  background: transparent;
  border: none;
  padding: 0.2rem 0;
  gap: 0.85rem;
  margin-bottom: 1.25rem;
  animation: pa-rise 0.28s ease-out both;
}}
[data-testid="stChatMessageAvatarAssistant"] {{
  width: auto;
  height: auto;
  background: transparent;
  border: none;
}}
[data-testid="stChatMessageAvatarAssistant"]::before {{ font-size: 0.72rem; }}
[data-testid="stChatMessageAvatarAssistant"] > * {{ display: none; }}  /* the mark replaces the robot icon */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse; }}
[data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  flex: 0 1 auto;
  width: auto;
  max-width: 78%;
  margin: 0 0 0 auto;  /* Streamlit centres it with auto margins on both sides */
  background: var(--pa-raised);
  border: 1px solid rgba(255, 255, 255, 0.06);
  border-radius: 20px 20px 6px 20px;
  padding: 0.65rem 1rem;
}}
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {{ line-height: 1.7; }}
[data-testid="stChatMessageContent"] strong {{ font-weight: 620; color: #FFFFFF; }}
[data-testid="stChatMessageContent"] li::marker {{ color: var(--pa-muted); }}
[data-testid="stChatMessageContent"] a {{ text-decoration-color: rgba(180, 169, 255, 0.4); text-underline-offset: 3px; }}
[data-testid="stMarkdownContainer"] :not(pre) > code,
[data-testid="stCaptionContainer"] code {{
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid var(--pa-border);
  border-radius: 6px;
  padding: 0.08em 0.38em;
  color: #DCD6FF;
  font-size: 0.86em;
}}
[data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] {{
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.01em;
}}

/* Composer: a card with a hairline border that turns indigo on focus */
[data-testid="stBottom"] > div {{ background: linear-gradient(to top, {BACKGROUND} 70%, rgba(11, 11, 13, 0)); }}
[data-testid="stChatInput"] {{
  border-radius: 22px;
  border: 1px solid #2E2E35;
  background: {SURFACE};
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
[data-testid="stChatInput"]:focus-within {{
  border-color: rgba(139, 124, 246, 0.7);
  box-shadow: 0 0 0 4px rgba(139, 124, 246, 0.12), 0 12px 40px rgba(0, 0, 0, 0.45);
}}
[data-testid="stChatInput"] > div {{ border: none; background: transparent; }}
[data-testid="stChatInput"] textarea {{ font-size: 0.98rem; }}
[data-testid="stChatInput"] textarea::placeholder {{ color: var(--pa-muted); }}
[data-testid="stChatInputSubmitButton"] {{
  background: #FFFFFF;
  color: {BACKGROUND};
  border-radius: 12px;
  transition: transform 0.15s ease, background 0.15s ease;
}}
[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {{ background: #E6E6EB; transform: translateY(-1px); }}
[data-testid="stChatInputSubmitButton"]:disabled {{ background: rgba(255, 255, 255, 0.08); color: var(--pa-muted); }}

/* Buttons: solid white primary, hairline secondary */
button[data-testid="stBaseButton-primary"] {{
  background: #FFFFFF;
  border: 1px solid #FFFFFF;
  color: {BACKGROUND};
  font-weight: 600;
}}
button[data-testid="stBaseButton-primary"]:hover {{ background: #E6E6EB; border-color: #E6E6EB; color: {BACKGROUND}; }}
button[data-testid="stBaseButton-secondary"] {{
  background: transparent;
  border-color: var(--pa-border);
  color: var(--pa-text);
}}
button[data-testid="stBaseButton-secondary"]:hover {{
  background: rgba(255, 255, 255, 0.04);
  border-color: #3A3A42;
  color: #FFFFFF;
}}

/* Alerts: tinted hairline callouts instead of solid colour blocks */
[data-testid="stAlertContainer"] {{ border-radius: 14px; border: 1px solid var(--pa-border); }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
  background-color: rgba(139, 124, 246, 0.07);
  border-color: rgba(139, 124, 246, 0.24);
  color: #D3CCFF;
  background-image: linear-gradient(100deg, transparent 30%, rgba(255, 255, 255, 0.045) 50%, transparent 70%);
  background-size: 220% 100%;
  animation: pa-sheen 2.4s linear infinite;  /* info boxes mean "working on it" */
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
  background-color: rgba(246, 178, 107, 0.07);
  border-color: rgba(246, 178, 107, 0.22);
  color: #F4CF9C;
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
  background-color: rgba(248, 113, 113, 0.07);
  border-color: rgba(248, 113, 113, 0.24);
  color: #F8B4B4;
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
  background-color: rgba(52, 211, 153, 0.07);
  border-color: rgba(52, 211, 153, 0.22);
  color: #8FE6C3;
}}
[data-testid="stAlertContainer"] a {{ color: inherit; }}

/* Expanders: hairline, softly rounded */
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: var(--pa-border); background: transparent; }}
[data-testid="stExpander"] summary:hover {{ color: #FFFFFF; }}

/* Thin scrollbars, quiet selection */
* {{ scrollbar-width: thin; scrollbar-color: #2C2C33 transparent; }}
::selection {{ background: rgba(139, 124, 246, 0.35); }}

@keyframes pa-rise {{
  from {{ opacity: 0; transform: translateY(6px); }}
  to {{ opacity: 1; transform: none; }}
}}
@keyframes pa-sheen {{
  from {{ background-position: 120% 0; }}
  to {{ background-position: -120% 0; }}
}}
@media (prefers-reduced-motion: reduce) {{
  [data-testid="stChatMessage"], [data-testid="stAlertContainer"] {{ animation: none; }}
}}
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding-top: 4.2rem; }}  /* clear of the sidebar button */
  [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) {{ padding-top: 14vh; }}
  [data-testid="stMainBlockContainer"]:not(:has([data-testid="stChatMessage"])) h1 {{ font-size: 1.9rem; }}
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
    max-width: 88%;
  }}
}}
</style>
"""


def flags() -> list[str]:
    """Streamlit command-line options for the theme, for `streamlit run`."""
    return [part for name, value in OPTIONS.items() for part in (f"--{name}", value)]


def apply() -> None:
    """Add the finishing CSS to the current page. Call it once, right after st.set_page_config."""
    import streamlit as st

    st.html(CSS)
