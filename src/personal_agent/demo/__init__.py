"""The demo engine the web API builds on (api/chat.py runs each person's chat on it): its configuration (config.py),
limits (limits.py), per-visitor folders (sandbox.py), chat session (session.py), data export (export.py) and the
made-up starting data (seed.json). The private .env is never loaded: the hosted model is reached through
GROQ_DEMO_API_KEY only, and the daily budget refuses everything when it cannot be read or written.
"""
