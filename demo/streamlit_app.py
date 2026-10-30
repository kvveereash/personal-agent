"""Streamlit Community Cloud entrypoint for the public demo (Phase 2.3): set "Main file path" to
demo/streamlit_app.py. It runs only the demo page (src/personal_agent/demo/app.py): made-up data per visitor, Groq
through the GROQ_DEMO_API_KEY secret, and no access to the private app's workspace, .env, memory or web research.
Local check: PA_DEMO_ROOT=<a temp folder> GROQ_DEMO_API_KEY=<demo key> streamlit run demo/streamlit_app.py"""

import runpy
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

runpy.run_module("personal_agent.demo.app", run_name="__main__")  # every rerun runs the page script again
