"""The rule-based style check for chat answers, for the tests. The one copy lives in personal_agent/style.py
(the live evaluation uses it too); this module keeps the tests' existing import path."""

from personal_agent.style import (  # noqa: F401
    _CLOSING_OFFER,
    MAX_SENTENCES,
    STOCK_OPENERS,
    quality_issues,
)
