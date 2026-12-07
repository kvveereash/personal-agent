"""Reasoning markers must never reach a visitor (the hosted app's remote model path: llm.py).

Thinking is turned off for the hosted models (reasoning_effort "none"), but a Qwen model served by Ollama sometimes
writes a draft anyway and closes it with a bare "</think>" (its template opened the block), which then appears in the
answer text followed by the real answer (seen 2026-11-27: the answer shown twice with the tag between). So:

- a "<think>...</think>" block is removed, with everything in it;
- a "</think>" that nothing opened removes everything before it (that was the draft);
- a "<think>" that nothing closed removes everything after it (reasoning cut off by the length limit);
- a marker inside inline code or a fenced code block is text about the tag, and is kept;
- text without a marker is returned exactly as it was.

While an answer streams, a marker split across two chunks is held back until it is whole (visible_so_far)."""

from __future__ import annotations

import re

# a fenced block, an inline code span, or a marker; only markers outside code count. While streaming, a fence not yet
# closed is code; in a finished answer it is not, so an unclosed fence can never shield a leaked marker.
_MARKER = r"|(?P<tag><\s*(?P<close>/?)\s*think(?:ing)?\s*>)"
_FINISHED = re.compile(r"(?P<code>```.*?```|`[^`\n]*`)" + _MARKER, re.IGNORECASE | re.DOTALL)
_STREAMING = re.compile(r"(?P<code>```.*?(?:```|\Z)|`[^`\n]*`)" + _MARKER, re.IGNORECASE | re.DOTALL)
_HALF_MARKER = re.compile(r"<\s*/?\s*(?:t(?:h(?:i(?:n(?:k(?:i(?:n(?:g)?)?)?)?)?)?)?)?\s*\Z", re.IGNORECASE)
# a finished answer cut off inside a marker: "</", "</thin", "<think" ... at its very end
_CUT_MARKER = re.compile(r"<\s*(?:/\s*(?:t(?:h(?:i(?:n(?:k(?:i(?:n(?:g)?)?)?)?)?)?)?)?|th(?:i(?:n(?:k(?:i(?:n(?:g)?)?)?)?)?)?)"
                         r"\s*\Z", re.IGNORECASE)


def _without_blocks(text: str, tokens: re.Pattern) -> tuple[str, bool]:
    """(the text outside reasoning, whether any marker was found)."""
    kept: list[str] = []
    depth, last, found = 0, 0, False
    for match in tokens.finditer(text):
        if match.group("tag") is None:
            continue  # code: part of whatever surrounds it
        found = True
        if depth == 0:
            kept.append(text[last:match.start()])
        if not match.group("close"):
            depth += 1
        elif depth:
            depth -= 1
        else:
            kept = []  # closed, never opened: all before it was the draft
        last = match.end()
    if depth == 0:
        kept.append(text[last:])
    return "".join(kept), found


def strip_reasoning(text: str) -> str:
    """A finished answer without reasoning. Unchanged when it has no marker; "" when nothing but reasoning is left."""
    if not text or "<" not in text:
        return text
    kept, found = _without_blocks(text, _FINISHED)
    cut = _CUT_MARKER.search(kept)
    if cut:
        kept, found = kept[:cut.start()], True
    return kept.strip() if found else text


def visible_so_far(text: str) -> str:
    """What may be shown of an answer still streaming: the same rules, and a marker not yet complete is held back."""
    if not text or "<" not in text:
        return text
    kept, found = _without_blocks(text, _STREAMING)
    half = _HALF_MARKER.search(kept)
    if half:
        kept = kept[:half.start()]
    return kept.lstrip() if found else kept


__all__ = ["strip_reasoning", "visible_so_far"]
