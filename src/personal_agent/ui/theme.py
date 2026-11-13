"""The UI's look: the Astryx design language (`astryx docs tokens`), carried into Streamlit, with the
product's own deep-teal accent.

Two layers. flags() sets Streamlit's own theme options when launch.py starts the app, so every widget
(alerts, buttons, the chat input) is drawn in the same palette. apply() adds the finishing CSS that
Streamlit has no options for. The page's parts are found by their Streamlit test ids and by the keys
app.py gives its containers and buttons (Streamlit adds a `st-key-<key>` class for each).

Astryx's moves, as tokens: a cool grey body (--color-background-body) under white surfaces and cards with
hairline borders; text in two inks (primary, secondary); a 4dp radius scale (8px controls, 12px cards, 28px
for the chat composer and bubbles; pills only for chips); three elevations (low at rest, medium on hover and
focus, high for what floats); one easing curve (cubic-bezier(0.24, 1, 0.4, 1)) at 175ms for small changes;
a 2px accent focus ring 3px off the element. Primary actions and the person's own messages are filled in the
accent; the agent writes on the page after its sparkle.

Type is Astryx's system stack (the app loads nothing from the internet), semibold headings on Astryx's type
scale. Icons are Material Symbols Rounded, which Streamlit serves from this computer.

Importing this module does not import Streamlit (launch.py imports it before Streamlit is running).
"""

from __future__ import annotations

# Astryx's light tokens (astryx docs tokens/tokens-color), with the product's teal as --color-accent. Greys
# checked at 4.5:1 or more on the body and on white.
GROUND = "#F1F4F7"  # --color-background-body: the page under everything
SURFACE = "#E9EEF2"  # a tonal step: hover, the selected row, chips, inline code (--color-overlay-hover on the body)
RAISED = "#FFFFFF"  # --color-background-surface / -card: cards, the sidebar, the composer, inputs
ACTIVE = "#E2E8ED"  # the selected nav item, the open chat
BORDER = "#E1E6EB"  # --color-border, as an opaque hairline
RULE = "#E9EDF1"
CONTROL = "#CCD3DB"  # --color-border-emphasized: control outlines
TEXT = "#0A1317"  # --color-text-primary
MUTED = "#4E606F"  # --color-text-secondary: 5.9:1 on the body, 6.6:1 on white
ACCENT = "#1B6E66"  # the product's deep teal, in Astryx's --color-accent role
ACCENT_HOVER = "#155852"
ACCENT_SOFT = "#DCEDEA"  # --color-accent-muted
PRIMARY = ACCENT  # Astryx fills primary actions with the accent

OPTIONS = {
    "theme.base": "light",
    "theme.primaryColor": ACCENT,
    "theme.backgroundColor": GROUND,
    "theme.secondaryBackgroundColor": RAISED,
    "theme.textColor": TEXT,
    "theme.borderColor": BORDER,
    "theme.showWidgetBorder": "true",
    "theme.baseRadius": "medium",
    "theme.buttonRadius": "medium",
    "theme.linkColor": TEXT,
    "theme.codeBackgroundColor": SURFACE,
    "theme.sidebar.backgroundColor": RAISED,
    "theme.sidebar.secondaryBackgroundColor": GROUND,
    "theme.showSidebarBorder": "true",
    "client.toolbarMode": "minimal",  # no developer menu or deploy button
}

# Astryx --font-family-body / -heading, with Windows 11's optical-size Segoe first; --font-family-code
FONT = '"Segoe UI Variable Text", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
MONO = '"SF Mono", Monaco, Consolas, monospace'  # real code only
EASE = "cubic-bezier(0.24, 1, 0.4, 1)"  # --ease-standard
# --shadow-low / -med / -high (light side)
SHADOW_LOW = "0 1px 1px rgba(0, 0, 0, 0.06), 0 2px 8px rgba(10, 19, 23, 0.06)"
SHADOW_MED = "0 1px 2px rgba(0, 0, 0, 0.08), 0 2px 12px rgba(10, 19, 23, 0.09)"
SHADOW_HIGH = "0 2px 2px rgba(0, 0, 0, 0.08), 0 8px 24px rgba(10, 19, 23, 0.14)"

_ICON_BOX = 'button span:has(> [data-testid="stIconMaterial"])'  # Streamlit's box around a button icon

# One rule per row of this chat's questions in the sidebar: the gliding shape moves behind the row under the
# pointer (rows of 32px with a 1px gap; the page shows at most 8, app.RECENT_MAX).
GLIDE = "\n".join(f".st-key-chats:has(.st-key-chatrow_{i}:hover)::before {{ transform: translateY({i * 33}px); }}"
                  for i in range(8))

CSS = f"""
<style>
:root {{
  --ground: {GROUND}; --surface: {SURFACE}; --raised: {RAISED}; --active: {ACTIVE};
  --border: {BORDER}; --rule: {RULE}; --control: {CONTROL};
  --text: {TEXT}; --muted: {MUTED}; --accent: {ACCENT}; --accent-hover: {ACCENT_HOVER}; --accent-soft: {ACCENT_SOFT};
  --primary: {PRIMARY};
  --radius-element: 8px; --radius-card: 12px; --radius-row: 12px; --radius-chat: 28px; --radius-control: 999px;
  --gap: 16px; --pad: 24px; --control-height: 36px; --nav-row: 32px;
  --fs-title: 24px; --fs-section: 14px; --fs-body: 14px; --fs-small: 12px;
  --shadow-low: {SHADOW_LOW}; --shadow-med: {SHADOW_MED}; --shadow-high: {SHADOW_HIGH};
  --ease: {EASE}; --fast: 175ms; --medium: 410ms;
}}

/* One face everywhere. Streamlit sets its own face on inner elements, so this reaches them too,
   leaving the icon glyphs and real code alone. */
body, body *:not([translate="no"]):not(code):not(pre):not(code *):not(pre *) {{  /* icon glyphs carry translate="no" */
  font-family: {FONT};
}}
html, body {{ -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }}
code, pre {{ font-family: {MONO}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stHeaderActionElements"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding: 32px var(--pad) var(--pad); }}
[data-testid="stMain"], [data-testid="stAppViewContainer"] {{ background: var(--ground); }}
[data-testid="stCaptionContainer"] {{ color: var(--muted); font-size: var(--fs-small); }}
[data-testid="stIconMaterial"] {{ font-variation-settings: "FILL" 0, "wght" 400; }}

/* The product's mark: a white AI sparkle on the accent, at the top of the sidebar. The sparkle is the
   "auto_awesome" glyph of Material Symbols, the icon font Streamlit itself serves from this computer
   (nothing is loaded from the internet). In the conversation the agent's replies carry the sparkle
   alone, in the accent, with no box (a boxed icon repeated down a list is a template's tell). */
.st-key-brand h2::before,
[data-testid="stChatMessageAvatarAssistant"]::before {{
  content: "auto_awesome";
  flex: none;
  display: grid;
  place-items: center;
  overflow: hidden;  /* a box, never the word, if the icon font is missing */
  font-family: "Material Symbols Rounded";
  font-weight: 400;
  font-style: normal;
  font-feature-settings: "liga";
  font-variation-settings: "FILL" 1, "wght" 400;
  letter-spacing: normal;
  text-transform: none;
  white-space: nowrap;
  line-height: 1;
}}
.st-key-brand h2::before {{
  width: 28px;
  height: 28px;
  border-radius: 9px;
  background: var(--accent);
  color: #FFFFFF;
  font-size: 17px;
}}
[data-testid="stChatMessageAvatarAssistant"]::before {{
  width: 28px;
  height: 28px;
  color: var(--accent);
  font-size: 20px;
}}

/* The header row: the screen's name on the left (an h1 once a conversation runs), status and help on
   the right. Open plane: no bar, no rule; it sits on the ground. */
.st-key-topbar {{ padding: 0 0 var(--gap); }}
.st-key-topbar h1 {{ font-size: var(--fs-title); font-weight: 600; letter-spacing: -0.01em; line-height: 1.25; padding: 0; color: var(--text); }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ align-items: center; min-height: var(--control-height); }}
.st-key-help button {{
  width: var(--control-height);
  height: var(--control-height);
  min-height: 0;
  padding: 0;
  border-radius: var(--radius-element);
  border: 1px solid var(--border);
  background: var(--raised);
  color: var(--text);
  box-shadow: var(--shadow-low);
  transition: background var(--fast) var(--ease), border-color var(--fast) var(--ease), transform var(--fast) var(--ease),
    box-shadow var(--fast) var(--ease);
}}
.st-key-help button p {{ font-size: 0; line-height: 0; }}  /* the "?" stays as the accessible name */
.st-key-help button::before {{
  content: "help";
  font-family: "Material Symbols Rounded";
  font-feature-settings: "liga";
  font-size: 18px;
  line-height: 1;
}}
.st-key-help button:hover:not(:disabled) {{ background: var(--raised); border-color: var(--control); color: var(--text); box-shadow: var(--shadow-med); }}
.st-key-help button:active:not(:disabled) {{ transform: scale(0.96); }}
.st-key-help button:disabled {{ background: var(--ground); border-color: var(--border); color: var(--muted); box-shadow: none; }}

/* The conversation column fills the window, so the composer sits at the bottom */
.st-key-chat {{ min-height: calc(100dvh - 7rem); }}
[data-testid="stLayoutWrapper"]:has(> .st-key-composer_box) {{
  margin-top: auto;
  position: sticky;
  bottom: 0;
  z-index: 5;
}}
.st-key-composer_box {{ gap: 8px; padding: 12px 0 4px; background: linear-gradient(to bottom, transparent, var(--ground) 18px); }}
.st-key-composer_box [data-testid="stCaptionContainer"] {{ text-align: center; font-size: 13px; }}

/* Welcome: the greeting as the h1, set in the style's one serif (installed with the operating system),
   a plain line under it with the one fact (where the model runs), then four tonal tiles of things the
   agent really does, each with what it does. */
.st-key-welcome {{ padding-top: 48px; gap: 8px; }}
.st-key-welcome h1 {{
  font-size: 29px;  /* Astryx --font-size-3xl (1.8125rem), semibold */
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 1.2;
  color: var(--text);
  padding: 0 0 6px;
}}
.st-key-welcome [data-testid="stMarkdownContainer"] p {{ color: var(--muted); font-size: 15px; line-height: 1.6; max-width: 72ch; }}
/* The notice (hosted app) is a quiet line under the greeting, not a banner: muted text on no panel */
.st-key-welcome [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{
  background-color: transparent; padding: 0; margin-top: 2px;
}}
.st-key-welcome [data-testid="stAlertContainer"] p {{ color: var(--muted); font-size: 13px; line-height: 1.5; max-width: 72ch; }}
.st-key-welcome [data-testid="stAlertDynamicIcon"] {{ font-size: 15px; color: var(--muted); }}
.st-key-cards {{ margin-top: 36px; gap: 12px; }}  /* clear air below the greeting; tiles closer to each other */
.st-key-cards [data-testid="stHorizontalBlock"] {{ gap: 12px; }}
/* One tile: the tonal panel is the container; its button's hit area is stretched over the whole tile */
[class*="st-key-tile_"] {{
  position: relative;
  gap: 2px;
  min-height: 0;
  padding: 16px 18px;
  background: var(--raised);
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  box-shadow: var(--shadow-low);
  transition: box-shadow var(--fast) var(--ease), border-color var(--fast) var(--ease), transform var(--fast) var(--ease);
}}
[class*="st-key-tile_"]:hover {{ box-shadow: var(--shadow-med); border-color: var(--control); transform: translateY(-1px); }}
[class*="st-key-tile_"]:active {{ transform: translateY(0) scale(0.99); }}
[class*="st-key-tile_"] [data-testid="stElementContainer"],
[class*="st-key-tile_"] [data-testid="stButton"],
[class*="st-key-tile_"] button {{ position: static; }}
[class*="st-key-card_"] button[data-testid^="stBaseButton"] {{  /* beats Streamlit's own button rule */
  min-height: 0;
  height: auto;
  justify-content: flex-start;
  padding: 0;
  background: transparent;
  border: none;
  color: var(--text);
}}
[class*="st-key-card_"] button[data-testid^="stBaseButton"]::after {{ content: ""; position: absolute; inset: 0; border-radius: var(--radius-card); }}
[class*="st-key-card_"] button[data-testid^="stBaseButton"]:hover {{ background: transparent; color: var(--text); }}
[class*="st-key-card_"] button[data-testid^="stBaseButton"]:focus-visible {{ outline: none; }}
[class*="st-key-tile_"]:has(button:focus-visible) {{ outline: 2px solid var(--accent); outline-offset: 3px; }}
[class*="st-key-card_"] button > div {{ justify-content: flex-start; gap: 10px; width: 100%; }}
[class*="st-key-card_"] button p {{ font-size: 15px; font-weight: 600; text-align: left; white-space: normal; line-height: 1.35; }}
[class*="st-key-card_"] {_ICON_BOX} {{ color: var(--accent); }}
[class*="st-key-card_"] button [data-testid="stIconMaterial"] {{ font-size: 18px; }}
[class*="st-key-tile_"] [data-testid="stCaptionContainer"] {{ padding-left: 28px; }}
[class*="st-key-tile_"] [data-testid="stCaptionContainer"] p {{ font-size: 13px; line-height: 1.45; color: var(--muted); }}

/* Messages: the agent writes on the page after its sparkle; the person's words sit in a tonal bubble */
[data-testid="stChatMessage"] {{
  background: transparent;
  border: none;
  padding: 4px 0;
  gap: 12px;
  margin-bottom: 4px;  /* with Streamlit's 16px gap between elements: one rhythm */
}}
.st-key-chat [data-testid="stChatMessage"]:first-of-type {{ margin-top: 8px; }}
[data-testid="stChatMessageAvatarAssistant"] {{ width: auto; height: auto; background: transparent; border: none; }}
[data-testid="stChatMessageAvatarAssistant"] > * {{ display: none; }}  /* the sparkle replaces the robot icon */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse; }}
[data-testid="stChatMessageAvatarUser"] {{ display: none; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  flex: 0 1 auto;
  width: auto;
  max-width: max(72%, 280px);
  margin: 0 0 0 auto;  /* Streamlit centres it with auto margins on both sides */
  background: var(--primary);
  border-radius: 20px 20px 6px 20px;
  padding: 10px 18px;
  box-shadow: var(--shadow-low);
}}
/* The person's words in ink, reversed out: the conversation reads as two voices at a glance */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] :is(p, li, strong, a, span) {{
  color: #FFFFFF;
}}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] code {{
  background: rgba(255, 255, 255, 0.14); border: none; color: #FFFFFF;
}}
[data-testid="stChatMessageContent"] {{ color: var(--text); font-size: 15.5px; }}
[data-testid="stChatMessageContent"] p,
[data-testid="stChatMessageContent"] li {{ line-height: 1.6; }}
[data-testid="stChatMessageContent"] strong {{ font-weight: 600; }}
[data-testid="stChatMessageContent"] li::marker {{ color: var(--muted); }}
[data-testid="stChatMessageContent"] a {{ color: var(--text); text-decoration-color: var(--control); text-underline-offset: 3px; }}
[data-testid="stChatMessageContent"] a:hover {{ text-decoration-color: var(--accent); }}
[data-testid="stMarkdownContainer"] :not(pre) > code,
[data-testid="stCaptionContainer"] code {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 1px 5px;
  color: var(--text);
  font-size: 0.88em;
}}
[data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] {{ font-variant-numeric: tabular-nums; }}

/* The agent at work: what it is doing with a live dot and a timer, then the research steps it has
   finished (the screen's own element: the trail of searches and pages behind a checked answer). */
[data-testid="stChatMessage"]:has(.st-key-activity) [data-testid="stChatMessageAvatarAssistant"]::before {{
  animation: pa-breathe 1.6s ease-in-out infinite;
}}
.st-key-activity {{ gap: 8px; }}
.st-key-activity [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}  /* see the "This chat" rows */
.pa-activity-head {{ display: flex; align-items: center; gap: 10px; min-height: 28px; }}
.pa-shimmer {{ font-size: var(--fs-body); font-weight: 500; color: var(--text); }}  /* its sweep: the loading state below */
.pa-timer {{
  flex: none;
  font-size: var(--fs-small);
  font-variant-numeric: tabular-nums;
  color: var(--muted);
  background: var(--surface);
  border-radius: var(--radius-control);
  padding: 1px 8px;
}}
/* Task rows (after beautifului.dev's task rows): each research step as a capsule with a status mark, what
   was done, its detail and a "Done" pill; the current step spins. */
.pa-steps {{ list-style: none; margin: 6px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px; max-width: 560px; }}
.pa-steps li {{
  position: relative;
  display: flex;
  align-items: center;
  gap: 10px;
  min-height: 40px;
  margin: 0;
  padding: 6px 8px 6px 40px;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  background: var(--raised);
  font-size: var(--fs-body);
  line-height: 1.4;
  color: var(--text);
}}
.pa-steps li::before {{
  content: "";
  position: absolute;
  left: 10px;
  top: 50%;
  width: 20px;
  height: 20px;
  margin-top: -10px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  box-sizing: border-box;
}}
.pa-steps .pa-step-done::before {{ content: "\\2713"; background: #0D8626; color: #FFFFFF; font-size: 11px; font-weight: 700; }}
.pa-steps .pa-step-now::before {{ border: 2px solid var(--control); border-top-color: var(--accent); animation: pa-spin 0.9s linear infinite; }}
.pa-step-title {{ font-weight: 600; white-space: nowrap; }}
.pa-step-now .pa-step-title {{ font-weight: 500; color: var(--muted); white-space: normal; }}
.pa-step-meta {{ min-width: 0; margin-left: auto; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.pa-step-pill {{ flex: none; margin-left: 6px; padding: 2px 10px; border-radius: var(--radius-control); background: #D3ECD8;
  color: #0A6B1D; font-size: var(--fs-small); font-weight: 600; }}
.pa-step-done:not(:has(.pa-step-meta)) .pa-step-pill {{ margin-left: auto; }}

/* Smooth streaming (after beautifului.dev's streaming text): new words resolve out of a blur one after
   another; a thin caret marks where the reply is being written. */
.pa-stream {{ font-size: 15.5px; line-height: 1.6; color: var(--text); overflow-wrap: anywhere; }}
.pa-word {{ animation: pa-word-in 0.42s cubic-bezier(0.23, 1, 0.32, 1) both; }}
.pa-caret {{ display: inline-block; width: 2px; height: 1em; margin-left: 2px; vertical-align: -0.15em; border-radius: 1px;
  background: var(--text); animation: pa-caret 1s steps(1) infinite; }}


/* The loading state (after beautifului.dev's loader): a light sweep across the status words, and three
   dots while a model has not written its first word. The timer stays. */
.pa-shimmer {{
  background: linear-gradient(90deg, var(--text) 0%, var(--text) 40%, #9AA3A0 50%, var(--text) 60%, var(--text) 100%);
  background-size: 250% 100%;
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: pa-sweep 2.2s linear infinite;
}}
.pa-dots {{ display: inline-flex; gap: 4px; align-items: center; }}
.pa-dots i {{ width: 5px; height: 5px; border-radius: 50%; background: var(--accent); opacity: 0.35; animation: pa-dot 1.2s ease-in-out infinite; }}
.pa-dots i:nth-child(2) {{ animation-delay: 0.15s; }}
.pa-dots i:nth-child(3) {{ animation-delay: 0.3s; }}

/* Reply chips (after beautifului.dev's tool chips and per-reply durations): how a reply was made,
   whether code corrected the model, and how long it took. Quiet: muted text on the tonal surface. */
.pa-icon {{
  font-family: "Material Symbols Rounded";
  font-feature-settings: "liga";
  font-variation-settings: "FILL" 0, "wght" 400;
  font-size: 15px;
  line-height: 1;
  font-style: normal;
  letter-spacing: normal;
  text-transform: none;
  white-space: nowrap;
  overflow: hidden;
  width: 1em;
}}
.pa-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px; }}
.pa-chip {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 24px;
  padding: 0 10px;
  border-radius: var(--radius-control);
  background: var(--raised);
  border: 1px solid var(--border);
  color: var(--muted);
  font-size: var(--fs-small);
  font-weight: 500;
  line-height: 1;
}}
.pa-chip .pa-icon {{ color: var(--muted); }}
.pa-chip-checked {{ background: var(--accent-soft); border-color: transparent; color: var(--accent); cursor: help; }}
.pa-chip-checked .pa-icon {{ color: var(--accent); }}
.pa-chip-time {{ font-variant-numeric: tabular-nums; }}

/* Context cards (after beautifului.dev's context cards): each page the research read, as a card with
   its title on top and, under a hairline, a chip for the site with its letter badge, linking to the page. */
.pa-sources-block {{ margin-top: 4px; max-width: 560px; }}
.pa-sources-head {{ display: flex; align-items: center; gap: 6px; font-size: var(--fs-body); font-weight: 600; color: var(--text); margin-bottom: 8px; }}
.pa-sources-head .pa-icon {{ color: var(--accent); }}
.pa-count {{ border: 1px solid var(--border); border-radius: 7px; padding: 0 7px; font-size: var(--fs-small); color: var(--muted);
  font-variant-numeric: tabular-nums; }}
.pa-sources {{ display: flex; flex-direction: column; gap: 8px; }}
.pa-ctx {{ border: 1px solid var(--border); border-radius: var(--radius-card); background: var(--raised); overflow: hidden;
  box-shadow: var(--shadow-low); }}
.pa-ctx-head {{ display: flex; align-items: center; gap: 8px; padding: 10px 14px; border-bottom: 1px solid var(--rule); }}
.pa-ctx-head .pa-icon {{ color: var(--muted); font-size: 16px; }}
.pa-ctx-title {{ min-width: 0; font-size: var(--fs-body); font-weight: 600; color: var(--text); overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }}
.pa-ctx-title {{ flex: 1; }}
.pa-ctx-size {{ flex: none; margin-left: 8px; font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }}
.pa-ctx-body {{ padding: 10px 14px 12px; }}
[data-testid="stChatMessageContent"] p.pa-ctx-excerpt {{ margin: 0 0 10px; font-size: 14px; line-height: 1.55;
  color: var(--muted); }}
.pa-tone-memory {{ background: var(--accent); }}
span.pa-ctx-chip {{ display: inline-flex; align-items: center; gap: 7px; max-width: 100%; height: 28px;
  padding: 0 10px 0 4px; border: 1px solid var(--border); border-radius: var(--radius-control); font-size: 13px;
  color: var(--text); }}
[data-testid="stChatMessageContent"] a.pa-ctx-chip {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  max-width: 100%;
  height: 28px;
  padding: 0 10px 0 4px;
  border: 1px solid var(--border);
  border-radius: var(--radius-control);
  color: var(--text);
  font-size: 13px;
  text-decoration: none;
  transition: border-color var(--fast) var(--ease), background var(--fast) var(--ease);
}}
[data-testid="stChatMessageContent"] a.pa-ctx-chip:hover {{ border-color: var(--control); background: var(--surface); }}
.pa-ctx-chip .pa-icon {{ font-size: 14px; color: var(--muted); }}
.pa-source-site {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.pa-ctx-badge {{ flex: none; display: grid; place-items: center; width: 20px; height: 20px; border-radius: 6px;
  color: #FFFFFF; font-size: 11px; font-weight: 700; }}
.pa-tone-0 {{ background: #1F7A5F; }}
.pa-tone-1 {{ background: #2F6FEC; }}
.pa-tone-2 {{ background: #E56D24; }}

/* The approval card (after beautifului.dev's approval card): the agent stops and asks; one bordered card
   with the question, the two answers side by side, and what no answer means. */
.st-key-approval {{
  gap: 10px;
  padding: 14px 16px;
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius-card);
  background: var(--raised);
  box-shadow: var(--shadow-med);
}}
.pa-approval-head {{ display: flex; align-items: center; gap: 8px; font-size: var(--fs-small); font-weight: 600;
  color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }}
.pa-approval-head .pa-icon {{ font-size: 17px; }}
.pa-approval-question {{ margin-top: 6px; font-size: 15.5px; font-weight: 600; line-height: 1.45; color: var(--text); }}
.st-key-approval_actions {{ gap: 8px; }}

/* Code (after beautifului.dev's code block): a framed panel on the tonal surface, with the copy button */
[data-testid="stCode"] pre, [data-testid="stCodeBlock"] pre {{
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  background: var(--raised);
}}

/* Composer (Astryx ChatComposer): low elevation at rest, medium on hover and focus, the chat radius */
[data-testid="stChatInput"] {{
  border: 1px solid var(--border);
  border-radius: var(--radius-chat);
  background: var(--raised);
  padding: 6px 6px 6px 10px;
  box-shadow: var(--shadow-low);
  transition: border-color var(--fast) var(--ease), box-shadow var(--fast) var(--ease);
}}
[data-testid="stChatInput"]:hover {{ box-shadow: var(--shadow-med); }}
[data-testid="stChatInput"]:focus-within {{ border-color: var(--accent); box-shadow: var(--shadow-med), 0 0 0 3px var(--accent-soft); }}
[data-testid="stChatInput"] > div {{ border: none; background: transparent; }}
[data-testid="stChatInput"] textarea {{
  font-size: 15px;
  color: var(--text);
  field-sizing: content;  /* inline, Streamlit opens it at its full 195 px; grow with the text instead */
  height: auto !important;
  min-height: 1.5rem;
}}
[data-testid="stChatInput"] textarea::placeholder {{ color: var(--muted); }}
[data-testid="stChatInputSubmitButton"] {{
  background: var(--primary);
  color: #FFFFFF;
  border-radius: var(--radius-control);
  transition: transform var(--fast) var(--ease), background var(--fast) var(--ease);
}}
[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {{ background: var(--accent-hover); }}
[data-testid="stChatInputSubmitButton"]:active:not(:disabled) {{ transform: scale(0.94); }}
[data-testid="stChatInputSubmitButton"]:disabled {{ background: var(--surface); color: var(--muted); }}

/* The conversation, alone in the main area since this chat's questions moved to the sidebar: a reading
   column, centred. */
.st-key-chat {{ max-width: 880px; width: 100%; margin: 0 auto; }}

/* This chat's questions in the sidebar (after beautifului.dev's sidebar nav): a small section head with
   a fold and a search, then one plain 32px row per question. One shape glides behind the row under the
   pointer: CSS alone, one rule per row (the GLIDE rules below), since Streamlit runs no page script. */
.st-key-chats_head {{ margin-top: 22px; padding: 0 0 2px; gap: 0; justify-content: space-between; }}
.st-key-chats_head button {{
  min-height: 28px;
  height: 28px;
  padding: 0 6px;
  border-radius: var(--radius-element);
  color: var(--muted);
  background: transparent;
  transition: background var(--fast) var(--ease), color var(--fast) var(--ease);
}}
.st-key-chats_head button p {{ font-size: 13px; font-weight: 500; }}
.st-key-chats_head button [data-testid="stIconMaterial"] {{ font-size: 16px; color: var(--muted); }}
.st-key-chats_head button:hover:not(:disabled) {{ background: var(--surface); color: var(--text); }}
.st-key-chats_search button {{ width: 28px; padding: 0; justify-content: center; }}
.st-key-chats_search button p {{ font-size: 0; line-height: 0; }}  /* "Search" stays as the accessible name */
.st-key-chats_filter input {{ height: 32px; font-size: 13px; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"].st-key-chats {{ position: relative; gap: 1px; }}  /* beats the sidebar's 2px */
.st-key-chats::before {{  /* the gliding shape */
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  top: 0;
  height: var(--nav-row);
  border-radius: 8px;
  background: var(--surface);
  opacity: 0;
  pointer-events: none;
  transition: transform 0.24s var(--ease), opacity 0.18s var(--ease);
}}
.st-key-chats:has([class*="st-key-chatrow_"]:hover)::before {{ opacity: 1; }}
{GLIDE}
[class*="st-key-chatrow_"] {{ position: relative; z-index: 1; height: var(--nav-row); }}
[class*="st-key-chatrow_"] button[data-testid^="stBaseButton"] {{
  justify-content: flex-start;
  width: 100%;
  min-height: var(--nav-row);
  height: var(--nav-row);
  padding: 0 8px;
  border-radius: 8px;
  background: transparent;
  color: var(--text);
}}
[class*="st-key-chatrow_"] button[data-testid^="stBaseButton"]:hover {{ background: transparent; color: var(--text); }}
/* The open chat: the selected fill, never greyed (its button is disabled only because it is already open) */
[class*="st-key-chatrow_"] button[data-testid="stBaseButton-secondary"],
[class*="st-key-chatrow_"] button[data-testid="stBaseButton-secondary"]:disabled {{
  background: var(--active);
  border: none;
  color: var(--text);
  cursor: default;
  opacity: 1;
}}
[class*="st-key-chatrow_"] button[data-testid="stBaseButton-secondary"] p {{ font-weight: 500; }}
[class*="st-key-chatrow_"] button[data-testid="stBaseButton-tertiary"]:disabled {{ color: var(--muted); }}
[class*="st-key-chatrow_"] button > div {{ justify-content: flex-start; min-width: 0; width: 100%; }}
[class*="st-key-chatrow_"] button p {{
  font-size: var(--fs-body);
  font-weight: 400;
  text-align: left;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}}
.st-key-chats [data-testid="stCaptionContainer"] {{ padding: 2px 8px; }}

/* Sidebar: open plane on the page ground. The product and where it runs at the top, the nav on a 34px
   pitch with a neutral grey pill for the current page, then a sentence-case group, status and how to stop. */
[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); background: var(--raised); }}
[data-testid="stSidebarHeader"] {{ height: 40px; min-height: 0; margin-bottom: 0; }}  /* room for the collapse button */
.st-key-brand {{ margin-bottom: 20px; }}  /* the product's name, then the nav, with room to breathe */
[data-testid="stSidebarUserContent"] {{ padding-top: 0; }}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 4px; }}  /* a 36px pitch for the nav */
.st-key-brand h2 {{
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 16px;
  font-weight: 600;
  letter-spacing: -0.01em;
  padding: 0 4px;
  color: var(--text);
}}
.st-key-nav_chat {{ background: var(--accent-soft); border-radius: var(--radius-element); min-height: var(--nav-row); justify-content: center; padding: 0 12px; }}
.st-key-nav_chat p {{ display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: var(--fs-body); color: var(--accent); }}
.st-key-nav_chat span[role="img"] {{ color: var(--accent); font-size: 16px !important; }}  /* a Markdown icon: inline size */
/* The open view is the highlighted one: Chat when no other view is open, else that view's button */
.st-key-nav_chat_idle {{ border-radius: var(--radius-element); min-height: var(--nav-row); justify-content: center; padding: 0 12px; }}
.st-key-nav_chat_idle p {{ display: flex; align-items: center; gap: 10px; font-size: var(--fs-body); color: var(--muted); }}
.st-key-nav_chat_idle span[role="img"] {{ color: var(--muted); font-size: 16px !important; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-secondary"] {{
  background: var(--accent-soft); border: none; color: var(--accent); font-weight: 600;
}}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"] {{ color: var(--accent); }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-secondary"]:hover {{ background: var(--accent-soft); color: var(--accent); }}
[class*="st-key-nav_"] button {{
  justify-content: flex-start;
  min-height: var(--nav-row);
  height: var(--nav-row);
  color: var(--muted);
  font-size: var(--fs-body);
  padding: 0 12px;
  border-radius: var(--radius-element);
  transition: background var(--fast) var(--ease), color var(--fast) var(--ease);
}}
[class*="st-key-nav_"] button > div {{ justify-content: flex-start; gap: 10px; }}
[class*="st-key-nav_"] button:hover {{ background: var(--surface); color: var(--text); }}
[class*="st-key-nav_"] button:active {{ transform: scale(0.98); }}
[class*="st-key-nav_"] button [data-testid="stIconMaterial"] {{ color: var(--muted); font-size: 16px; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: 13px; line-height: 1.5; padding: 0 4px; }}
[data-testid="stSidebar"] [data-testid="stAlert"] {{ font-size: 13px; }}
/* The foot: a quiet status line and one fold for the rest (model, re-check, session notes, how to stop),
   set apart by a hairline and space instead of a heading and boxes. */
.st-key-sidebar_foot {{ margin-top: 32px; padding-top: 14px; border-top: 1px solid var(--rule); gap: 4px; }}
.st-key-sidebar_foot [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{
  background: transparent;
  padding: 4px 8px;
}}
.st-key-sidebar_foot [data-testid="stAlertContentSuccess"] p {{ color: var(--muted); font-size: 13px; }}
.st-key-sidebar_foot [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) [data-testid="stAlertDynamicIcon"] {{
  color: var(--accent);
}}
.st-key-sidebar_foot [data-testid="stExpander"] details {{ border: none; background: transparent; }}
.st-key-sidebar_foot [data-testid="stExpander"] summary {{
  padding: 6px 8px;
  border-radius: 8px;
  color: var(--muted);
  transition: background var(--fast) var(--ease), color var(--fast) var(--ease);
}}
.st-key-sidebar_foot [data-testid="stExpander"] summary:hover {{ background: var(--surface); color: var(--text); }}
.st-key-sidebar_foot [data-testid="stExpander"] summary p {{ font-size: 13px; font-weight: 500; }}
.st-key-sidebar_foot [data-testid="stExpanderDetails"] {{ padding: 4px 8px 8px; gap: 8px; }}
.st-key-health_refresh {{ margin: 8px 0 4px; }}
.st-key-health_refresh button {{ min-height: 32px; height: 32px; padding: 0 14px; font-size: 13px; }}
.st-key-health_refresh button [data-testid="stIconMaterial"] {{ font-size: 16px; }}
/* Status in the sidebar: a compact pale note, not a block */
[data-testid="stSidebar"] [data-testid="stAlertContainer"] {{ padding: 8px 12px; border-radius: var(--radius-element); }}
[data-testid="stSidebar"] [data-testid="stAlertContainer"] p {{ font-size: 13px; line-height: 1.45; }}
[data-testid="stSidebar"] [data-testid="stAlertDynamicIcon"] {{ font-size: 16px; }}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {{ padding: 6px 12px; font-size: 13px; }}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] code {{  /* a command named in a note: the text face in a chip */
  white-space: nowrap;  /* the command never splits */
  font-family: {FONT};
  font-size: 0.95em;
}}

/* Buttons: near-black primary, white secondary with a control border, pills; a small press on click */
button[data-testid="stBaseButton-primary"] {{ background: var(--primary); border: 1px solid var(--primary); color: #FFFFFF; font-weight: 600;
  box-shadow: var(--shadow-low); }}
button[data-testid="stBaseButton-primary"]:hover {{ background: var(--accent-hover); border-color: var(--accent-hover); color: #FFFFFF; }}
button[data-testid="stBaseButton-secondary"] {{ background: var(--raised); border-color: var(--border); color: var(--text); font-weight: 500;
  box-shadow: var(--shadow-low); }}
button[data-testid="stBaseButton-secondary"]:hover {{ border-color: var(--control); background: var(--raised); color: var(--text); box-shadow: var(--shadow-med); }}
button[data-testid^="stBaseButton"] {{ transition: background var(--fast) var(--ease), border-color var(--fast) var(--ease),
  box-shadow var(--fast) var(--ease), transform var(--fast) var(--ease); }}
button[data-testid^="stBaseButton"]:active:not(:disabled) {{ transform: scale(0.98); }}

/* Flat controls (Astryx tertiary): no elevation inside cards, the sidebar or the chat rows */
[data-testid="stSidebar"] button[data-testid^="stBaseButton"],
[class*="st-key-card_"] button[data-testid^="stBaseButton"],
[class*="st-key-chatrow_"] button[data-testid^="stBaseButton"],
button[data-testid="stBaseButton-tertiary"] {{ box-shadow: none; }}
[class*="st-key-card_"] button[data-testid^="stBaseButton"] {{ border: none; }}

/* Alerts: the pale status pairs */
[data-testid="stAlertContainer"] {{ border-radius: var(--radius-row); border: none; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {{ background-color: var(--accent-soft); color: #0E3F3A; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {{ background-color: #FBEFCC; color: #5C4300; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {{ background-color: #FAD7DC; color: #8A0A1F; }}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {{ background-color: #D3ECD8; color: #08561A; }}
[data-testid="stExpander"] details {{ border-radius: var(--radius-card); border-color: var(--border); background: var(--raised); }}
/* Inputs (Astryx fields): white, hairline, the accent ring on focus */
[data-testid="stTextInput"] [data-baseweb="input"], [data-testid="stTextArea"] [data-baseweb="textarea"] {{
  border-radius: var(--radius-element); border-color: var(--border); background: var(--raised);
  transition: border-color var(--fast) var(--ease), box-shadow var(--fast) var(--ease);
}}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within, [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within {{
  border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft);
}}
/* Bordered containers (the Memory view's fact cards): Astryx cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ border-radius: var(--radius-card); }}
[data-testid="stMain"] [data-testid="stVerticalBlock"][class*="st-key-memory_fact_"] {{
  background: var(--raised); border: 1px solid var(--border); border-radius: var(--radius-card); padding: 14px 16px;
  box-shadow: var(--shadow-low);
}}
/* Metrics (the Usage view): white tiles */
[data-testid="stMetric"] {{ background: var(--raised); border: 1px solid var(--border); border-radius: var(--radius-card);
  padding: 14px 16px; box-shadow: var(--shadow-low); }}
[data-testid="stMetricValue"] {{ font-weight: 600; letter-spacing: -0.01em; font-variant-numeric: tabular-nums; }}
[data-testid="stMetricLabel"] p {{ color: var(--muted); font-weight: 500; }}
[data-testid="stMetricDelta"] svg {{ display: none; }}  /* "left of" is not a change: no arrow */

* {{ scrollbar-width: thin; scrollbar-color: {CONTROL} transparent; }}
::selection {{ background: rgba(27, 110, 102, 0.18); }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 3px; }}  /* --focus-outline-* */

@keyframes pa-pulse {{
  0%, 100% {{ transform: scale(0.85); opacity: 0.75; }}
  50% {{ transform: scale(1.1); opacity: 1; }}
}}
@keyframes pa-sweep {{
  0% {{ background-position: 100% 0; }}
  100% {{ background-position: -150% 0; }}
}}
@keyframes pa-spin {{
  to {{ transform: rotate(360deg); }}
}}
@keyframes pa-word-in {{
  from {{ opacity: 0; filter: blur(4px); }}
  to {{ opacity: 1; filter: blur(0); }}
}}
@keyframes pa-caret {{
  50% {{ opacity: 0; }}
}}
@keyframes pa-dot {{
  0%, 80%, 100% {{ opacity: 0.35; transform: translateY(0); }}
  40% {{ opacity: 1; transform: translateY(-2px); }}
}}
@keyframes pa-breathe {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.45; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .pa-step-now::before, [data-testid="stChatMessageAvatarAssistant"]::before, button, .pa-dots i, a.pa-ctx-chip, .st-key-chats::before, .pa-word, .pa-caret, .pa-steps .pa-step-now::before,
  [class*="st-key-tile_"], [data-testid="stChatInput"] {{
    animation: none; transition: none;
  }}
  .pa-shimmer {{ animation: none; -webkit-text-fill-color: currentColor; background: none; }}
}}
@media (max-width: 900px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 56px 16px 16px; }}  /* clear of the sidebar button */
  .st-key-chat {{ min-height: calc(100dvh - 9rem); }}
  .st-key-welcome {{ padding-top: 2vh; }}
  .st-key-welcome h1 {{ font-size: 24px; }}  /* Astryx --font-size-2xl on a phone */
  [class*="st-key-tile_"] {{ min-height: 0; padding: 14px 16px; }}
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
