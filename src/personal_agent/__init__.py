"""Personal AI agent."""

import os

# CrewAI sends anonymous telemetry and can upload first-run traces by default.
# Turn both off before crewai is imported anywhere in this package.
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"
# LiteLLM (used for the hosted providers and `ping`) downloads its model price list from
# GitHub when it is first imported. Use the copy bundled with LiteLLM instead.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
