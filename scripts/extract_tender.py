"""Try the tender extraction on local files and print the result with its cost.

    uv run python scripts/extract_tender.py tender.pdf [annexure.pdf ...]

Uses your .env (ANTHROPIC_API_KEY). Scanned pages are read by the vision model first.
"""

import asyncio
import sys
from pathlib import Path

from task_portal_ai.core.config import settings
from task_portal_ai.services import llm
from task_portal_ai.services.file_indexing import extract_pages
from task_portal_ai.services.file_utils import FileError
from task_portal_ai.services.pricing import calculate_cost
from task_portal_ai.services.tender_extract import extract_tender


async def main(paths: list[str]) -> None:
    files = []
    for path in paths:
        print(f"Reading {path} ...", file=sys.stderr)
        try:
            pages = await extract_pages(path, Path(path).read_bytes())
        except FileError as exc:
            print(f"Skipped {path}: {exc}", file=sys.stderr)
            continue
        if not pages:
            print(
                f"Skipped {path}: no readable text (images and Excel are not read yet)",
                file=sys.stderr,
            )
            continue
        files.append((Path(path).name, pages))
    usage = llm.Usage()
    details = await extract_tender(files, usage)
    print(details.model_dump_json(indent=2, exclude_none=True))
    cost = calculate_cost(settings.chat_model, usage.input_tokens, usage.output_tokens)
    print(
        f"\n{usage.input_tokens} in / {usage.output_tokens} out tokens, about ${cost} (extraction)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
