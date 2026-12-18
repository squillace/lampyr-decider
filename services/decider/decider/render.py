"""Render JSON state, instructions and criteria as labelled text (the way Kev and Jev accept objects)."""

from typing import Any

MAX_DEPTH = 32


class RenderError(ValueError):
    """Input that cannot be rendered (too deep or an unsupported type)."""


def render(value: Any, depth: int = 0) -> str:
    if depth > MAX_DEPTH:
        raise RenderError(f"input is nested more than {MAX_DEPTH} levels deep")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            text = render(item, depth + 1)
            if "\n" in text:
                lines.append(f"{key}:")
                lines.extend("  " + line for line in text.splitlines())
            else:
                lines.append(f"{key}: {text}")
        return "\n".join(lines)
    if isinstance(value, list):
        lines = []
        for item in value:
            text_lines = render(item, depth + 1).splitlines() or [""]
            lines.append("- " + text_lines[0])
            lines.extend("  " + line for line in text_lines[1:])
        return "\n".join(lines)
    raise RenderError(f"unsupported value type: {type(value).__name__}")
