"""Removes contact details from text before it is sent to the LLM provider."""

import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Phone numbers: optional +country code, then 10+ digits with optional spaces/dashes.
# Needs at least 10 digits, so IDs, dates and counts are left alone.
PHONE = re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s-]?)?(?:\d[\s-]?){9,13}\d(?![\w-])")


def redact(text: str) -> str:
    text = EMAIL.sub("[email]", text)
    return PHONE.sub("[phone]", text)
