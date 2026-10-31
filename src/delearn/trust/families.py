"""Model identity to model family; the one table the independence rule reads."""

from __future__ import annotations

# Identity prefix -> family. An identity outside the table has no family.
FAMILIES = (
    ("gpt-", "openai"),
    ("deepseek-", "deepseek"),
    ("claude-", "anthropic"),
)


def family_of(identity: str | None) -> str | None:
    """The family of a model identity, or None when it is unknown; a `provider/` prefix is ignored."""
    if not identity:
        return None
    name = identity.rsplit("/", 1)[-1].casefold()
    for prefix, family in FAMILIES:
        if name.startswith(prefix):
            return family
    return None
