"""The UI's look: a light workspace with a soft sidebar, a top bar, a centred welcome with task cards,
a composer with a blue-violet edge, and a panel listing this chat's questions on the right.

Two layers. flags() sets Streamlit's own theme options when launch.py starts the app, so every widget
(alerts, buttons, the chat input) is drawn in the same palette. apply() adds the finishing CSS that
Streamlit has no options for. The page's parts are found by their Streamlit test ids and by the keys
app.py gives its containers and buttons (Streamlit adds a `st-key-<key>` class for each). Fonts come
from the operating system: the page loads nothing from the internet.

Importing this module does not import Streamlit (launch.py imports it before Streamlit is running).
"""

from __future__ import annotations

ACCENT = "#2F6BFF"  # blue: the active item, focus, links, the primary colour Streamlit uses for widgets
VIOLET = "#8B5CF6"  # the second stop of the composer's edge and the mark
BACKGROUND = "#FFFFFF"
SURFACE = "#F7F8FA"  # sidebar and quiet panels
RAISED = "#F1F3F6"  # the person's message bubbles
BORDER = "#E6E8EC"
TEXT = "#0E1116"
MUTED = "#6B7280"
INK = "#0E1116"  # solid dark buttons
MARK = f"linear-gradient(145deg, #5B8CFF 0%, {ACCENT} 50%, {VIOLET} 100%)"

# Pastel tiles for the welcome cards: (tile background, icon colour)
TILES = {
    "todo": ("#FDEBB3", "#A16207"),
    "research": ("#DCEBFF", "#2563EB"),
    "note": ("#DDF3C9", "#4D7C0F"),
    "remember": ("#FCE1EC", "#DB2777"),
}

OPTIONS = {
    "theme.base": "light",
    "theme.primaryColor": ACCENT,
    "theme.backgroundColor": BACKGROUND,
    "theme.secondaryBackgroundColor": SURFACE,
    "theme.textColor": TEXT,
    "theme.borderColor": BORDER,
    "theme.showWidgetBorder": "true",
    "theme.baseRadius": "large",
    "theme.buttonRadius": "medium",
    "theme.linkColor": ACCENT,
    "theme.codeBackgroundColor": SURFACE,
    "theme.sidebar.backgroundColor": SURFACE,
    "theme.sidebar.secondaryBackgroundColor": "#EEF0F3",
    "theme.showSidebarBorder": "true",
    "client.toolbarMode": "minimal",  # no developer menu or deploy button
}

FONT = '"Segoe UI Variable Text", "Segoe UI", "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif'
MONO = '"Cascadia Code", "JetBrains Mono", Consolas, "SF Mono", Menlo, monospace'

_ICON_BOX = 'button span:has(> [data-testid="stIconMaterial"])'  # Streamlit's 16 px box around a button icon
_TILE_CSS = "\n".join(
    f'.st-key-card_{name} {_ICON_BOX} {{ background: {tile}; color: {icon}; }}'
    for name, (tile, icon) in TILES.items()
)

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
  --pa-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
  --pa-lift: 0 6px 18px rgba(16, 24, 40, 0.07);
}}

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], textarea, button {{
  font-family: {FONT};
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}}
code, pre {{ font-family: {MONO}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stHeaderActionElements"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1320px; padding: 1rem 2rem 1.25rem; }}
[data-testid="stCaptionContainer"] {{ color: var(--pa-muted); }}

/* The "PA" mark: a rounded square, sized in ems of its own font size */
.st-key-brand h2::before,
[data-testid="stChatMessageAvatarAssistant"]::before {{
  content: "PA";
  flex: none;
  display: grid;
  place-items: center;
  width: 2.3em;
  height: 2.3em;
  border-radius: 30%;
  background: var(--pa-mark);
  color: #FFFFFF;
  font-family: {FONT};
  font-weight: 700;
  letter-spacing: 0.02em;
  line-height: 1;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.3), 0 4px 12px rgba(47, 107, 255, 0.25);
}}

/* Top bar: the page name on the left, status and help on the right */
.st-key-topbar {{
  border-bottom: 1px solid var(--pa-border);
  padding: 0.35rem 0 0.9rem;
  margin-bottom: 0.25rem;
}}
.st-key-topbar h3 {{ font-size: 1.4rem; font-weight: 650; letter-spacing: -0.025em; padding: 0; }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ align-items: center; }}
.st-key-help button {{
  width: 2.25rem;
  height: 2.25rem;
  min-height: 0;
  padding: 0;
  border-radius: 50%;
  border: 1.5px solid {TEXT};
  background: transparent;
  color: {TEXT};
}}

/* The conversation column fills the window, so the composer sits at the bottom */
.st-key-chat {{ min-height: calc(100vh - 7.5rem); }}
[data-testid="stLayoutWrapper"]:has(> .st-key-composer_box) {{
  margin-top: auto;
  position: sticky;
  bottom: 0;
  z-index: 5;
}}
.st-key-composer_box {{
  padding: 0.75rem 0 0.25rem;
  background: linear-gradient(to top, {BACKGROUND} 82%, rgba(255, 255, 255, 0));
}}
.st-key-composer_box [data-testid="stCaptionContainer"] {{ text-align: center; font-size: 0.8rem; }}

/* Welcome: a large centred heading, a muted line and four task cards */
.st-key-welcome {{ padding-top: 13vh; }}
.st-key-welcome h1, .st-key-welcome p {{ text-align: center; }}
.st-key-welcome h1 {{
  font-size: 2.85rem;
  font-weight: 700;
  letter-spacing: -0.045em;
  color: var(--pa-text);
  padding-bottom: 0.4rem;
}}
.st-key-welcome [data-testid="stMarkdownContainer"] p {{ color: #4B5563; font-size: 1.05rem; }}
.st-key-cards {{ max-width: 600px; margin: 1.6rem auto 0; }}
[class*="st-key-card_"] button {{
  height: 4.1rem;
  justify-content: flex-start;
  gap: 0.9rem;
  padding: 0 0.85rem 0 0.6rem;
  background: {BACKGROUND};
  border: 1px solid var(--pa-border);
  border-radius: 16px;
  box-shadow: var(--pa-shadow);
  color: var(--pa-text);
  transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
}}
[class*="st-key-card_"] button:hover {{
  transform: translateY(-1px);
  border-color: #D5D9E0;
  box-shadow: var(--pa-lift);
  color: var(--pa-text);
  background: {BACKGROUND};
}}
[class*="st-key-card_"] button > div {{ gap: 0.85rem; flex: 1; justify-content: flex-start; }}
[class*="st-key-card_"] button p {{ font-size: 0.98rem; font-weight: 600; }}
[class*="st-key-card_"] {_ICON_BOX} {{
  flex: none;
  display: grid;
  place-items: center;
  width: 2.65rem;
  height: 2.65rem;
  border-radius: 12px;
}}
[class*="st-key-card_"] button [data-testid="stIconMaterial"] {{ font-size: 1.35rem; }}
[class*="st-key-card_"] button::after {{
  content: "+";
  margin-left: auto;
  flex: none;
  display: grid;
  place-items: center;
  width: 1.65rem;
  height: 1.65rem;
  border: 1px solid #D1D5DB;
  border-radius: 50%;
  color: var(--pa-text);
  font-size: 1.05rem;
  line-height: 1;
}}
{_TILE_CSS}

/* Messages: the assistant writes on the page, the person's words sit in a bubble on the right */
[data-testid="stChatMessage"] {{
  background: transparent;
  border: none;
  padding: 0.2rem 0;
  gap: 0.85rem;
  margin-bottom: 1.1rem;
  animation: pa-rise 0.28s ease-out both;
}}
.st-key-chat [data-testid="stChatMessage"]:first-of-type {{ margin-top: 1.25rem; }}
[data-testid="stChatMessageAvatarAssistant"] {{ width: auto; height: auto; background: transparent; border: none; }}
[data-testid="stChatMessageAvatarAssistant"]::before {{ font-size: 0.68rem; }}
[data-testid="stChatMessageAvatarAssistant"] > * {{ display: none; }}  /* the mark replaces the robot icon */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse; }}
[data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  flex: 0 1 auto;
  width: auto;
  max-width: 78%;
  margin: 0 0 0 auto;  /* Streamlit centres it with auto margins on both sides */
  background: var(--pa-raised);
  border: 1px solid var(--pa-border);
  border-radius: 18px 18px 6px 18px;
  padding: 0.6rem 1rem;
}}
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {{ line-height: 1.7; }}
[data-testid="stChatMessageContent"] strong {{ font-weight: 650; }}
[data-testid="stChatMessageContent"] li::marker {{ color: var(--pa-muted); }}
[data-testid="stMarkdownContainer"] :not(pre) > code {{
  background: var(--pa-raised);
  border: 1px solid var(--pa-border);
  border-radius: 6px;
  padding: 0.08em 0.38em;
  color: #1F2A44;
  font-size: 0.86em;
}}
[data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] {{
  font-size: 0.75rem;
  font-variant-numeric: tabular-nums;
}}

/* Composer: white, with a blue-to-violet edge */
[data-testid="stChatInput"] {{
  border: 1.5px solid transparent;
  border-radius: 16px;
  background: linear-gradient({BACKGROUND}, {BACKGROUND}) padding-box,
              linear-gradient(90deg, #5B8CFF, {VIOLET}) border-box;
  box-shadow: 0 10px 30px rgba(47, 107, 255, 0.08);
}}
[data-testid="stChatInput"]:focus-within {{ box-shadow: 0 0 0 4px rgba(47, 107, 255, 0.10), 0 10px 30px rgba(47, 107, 255, 0.08); }}
[data-testid="stChatInput"] > div {{ border: none; background: transparent; }}
[data-testid="stChatInput"] textarea {{
  font-size: 0.98rem;
  color: var(--pa-text);
  field-sizing: content;  /* inline, Streamlit opens it at its full 195 px; grow with the text instead */
  height: auto !important;
  min-height: 1.5rem;
}}
[data-testid="stChatInput"] textarea::placeholder {{ color: #9CA3AF; }}
[data-testid="stChatInputSubmitButton"] {{ background: transparent; color: var(--pa-text); border-radius: 10px; }}
[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {{ background: var(--pa-raised); }}
[data-testid="stChatInputSubmitButton"]:disabled {{ color: #C3C7CF; }}

/* "This chat": the questions asked in this browser tab, newest first */
.st-key-recent {{
  border-left: 1px solid var(--pa-border);
  padding-left: 1.25rem;
  min-height: calc(100vh - 7.5rem);
}}
.st-key-recent h5 {{ font-size: 0.95rem; font-weight: 650; padding: 0.9rem 0 0.4rem; }}
.st-key-recent h5 span.pa-count {{ color: var(--pa-muted); font-weight: 450; }}
[class*="st-key-recent_"] {{
  border: 1px solid var(--pa-border);
  border-radius: 14px;
  padding: 0.7rem 0.9rem;
  gap: 0.15rem;
  background: {BACKGROUND};
  box-shadow: var(--pa-shadow);
}}
[class*="st-key-recent_"] p {{
  margin: 0;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}}
[class*="st-key-recent_"] [data-testid="stMarkdownContainer"] p {{ font-size: 0.88rem; font-weight: 600; }}
[class*="st-key-recent_"] [data-testid="stCaptionContainer"] p {{ font-size: 0.8rem; }}

/* Sidebar: brand, the active page, shortcuts, status, and how to stop */
[data-testid="stSidebar"] {{ border-right: 1px solid var(--pa-border); }}
.st-key-brand h2 {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-size: 1.2rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  padding: 0.2rem 0 0.6rem;
}}
.st-key-brand h2::before {{ font-size: 0.55rem; }}
.st-key-nav_chat {{
  background: {BACKGROUND};
  border-radius: 12px;
  padding: 0.5rem 0.7rem;
  box-shadow: var(--pa-shadow), 0 0 0 1px rgba(16, 24, 40, 0.03);
}}
.st-key-nav_chat p {{ font-weight: 600; font-size: 0.93rem; }}
.st-key-nav_chat [data-testid="stIconMaterial"] {{
  color: #FFFFFF;
  background: {ACCENT};
  border-radius: 6px;
  padding: 2px;
  font-size: 1rem;
  margin-right: 0.35rem;
}}
[class*="st-key-nav_"] button {{
  justify-content: flex-start;
  color: #374151;
  font-size: 0.93rem;
  padding: 0.45rem 0.7rem;
  border-radius: 12px;
}}
[class*="st-key-nav_"] button > div {{ justify-content: flex-start; gap: 0.6rem; }}
[class*="st-key-nav_"] button:hover {{ background: {BACKGROUND}; color: var(--pa-text); }}
[class*="st-key-nav_"] button [data-testid="stIconMaterial"] {{ color: #4B5563; font-size: 1.2rem; }}
.st-key-section_label p, .st-key-section_label2 p {{ color: var(--pa-muted); font-size: 0.82rem; font-weight: 500; }}
[data-testid="stSidebar"] [data-testid="stAlert"] {{ font-size: 0.85rem; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: 0.8rem; line-height: 1.55; }}
[data-testid="stSidebar"] hr {{ border-color: var(--pa-border); }}

/* Buttons: solid dark primary, hairline secondary */
button[data-testid="stBaseButton-primary"] {{ background: {INK}; border: 1px solid {INK}; color: #FFFFFF; font-weight: 600; }}
button[data-testid="stBaseButton-primary"]:hover {{ background: #262A33; border-color: #262A33; color: #FFFFFF; }}
button[data-testid="stBaseButton-secondary"] {{ background: {BACKGROUND}; border-color: var(--pa-border); color: var(--pa-text); }}
button[data-testid="stBaseButton-secondary"]:hover {{ border-color: #CDD2DA; color: var(--pa-text); }}

/* Alerts: tinted hairline callouts */
[data-testid="stAlertContainer"] {{ border-radius: 14px; border: 1px solid var(--pa-border); }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
  background-color: #F2F6FF;
  border-color: #D6E2FF;
  color: #1E3A8A;
  background-image: linear-gradient(100deg, transparent 30%, rgba(255, 255, 255, 0.7) 50%, transparent 70%);
  background-size: 220% 100%;
  animation: pa-sheen 2.4s linear infinite;  /* info boxes mean "working on it" */
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{
  background-color: #FFF8EB; border-color: #FBE3B6; color: #8A4B08;
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{
  background-color: #FEF2F2; border-color: #FBD5D5; color: #9B1C1C;
}}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
  background-color: #EFFAF4; border-color: #C9EEDB; color: #11643F;
}}
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: var(--pa-border); background: transparent; }}

* {{ scrollbar-width: thin; scrollbar-color: #D5D9E0 transparent; }}
::selection {{ background: rgba(47, 107, 255, 0.18); }}

@keyframes pa-rise {{
  from {{ opacity: 0; transform: translateY(6px); }}
  to {{ opacity: 1; transform: none; }}
}}
@keyframes pa-sheen {{
  from {{ background-position: 120% 0; }}
  to {{ background-position: -120% 0; }}
}}
@media (prefers-reduced-motion: reduce) {{
  [data-testid="stChatMessage"], [data-testid="stAlertContainer"], [class*="st-key-card_"] button {{
    animation: none; transition: none;
  }}
}}
@media (max-width: 900px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 3.6rem 1rem 1rem; }}  /* clear of the sidebar button */
  .st-key-recent {{ border-left: none; padding-left: 0; min-height: 0; border-top: 1px solid var(--pa-border); }}
  .st-key-chat {{ min-height: calc(100vh - 10rem); }}
  .st-key-welcome {{ padding-top: 6vh; }}
  .st-key-welcome h1 {{ font-size: 2.1rem; }}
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
