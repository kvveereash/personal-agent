"""The public demo (Phase 2.3): Personal Agent on Groq with made-up data, one isolated copy per visitor.

It is a separate entry point (demo/streamlit_app.py) and shares only the chat code with the private app. Its
boundaries, all enforced in code here:
- Data: each browser session gets a fresh temporary workspace seeded from seed.json, under one demo root that may
  not be, contain or sit inside the project (so never the real workspace/). Reset makes a new copy; old copies
  are swept after a time limit.
- Capabilities: to-dos (add, list, complete; delete asks first) and notes (create, read, list) on that copy only.
  No memory (no file, history, facts, tools or commands), no web research, no local model, no cloud gateway.
- Model: Groq qwen/qwen3.8-27b through GROQ_DEMO_API_KEY only (Streamlit Community Cloud secrets). The private
  .env is never loaded and GROQ_API_KEY is never read.
- Limits, checked before anything is processed: input length and obvious personal data, messages per session,
  one request at a time per session, an app-wide concurrency limit, and a daily message budget that refuses
  everything when it cannot be read or written (fail closed). The budget is kept in a file on the server:
  it is not durable across restarts or shared between instances (see docs/phase-2.3-public-demo.md).
"""
