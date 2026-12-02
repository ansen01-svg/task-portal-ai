"""Search index for portal tasks (RAG).

Node tells us a task changed (POST /index/task/{id}); we fetch it from Node's
/internal API, turn it into text, chunk, embed with Voyage and store in pgvector.
Contact details are removed before anything is sent to Voyage.
"""

import hashlib
import logging
import re
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from task_portal_ai.models import DocChunk, TaskChunk
from task_portal_ai.services import embeddings, portal
from task_portal_ai.services.redact import redact

logger = logging.getLogger(__name__)

CHUNK_CHARS = 1500
OVERLAP_CHARS = 200
CATEGORY = {1: "todo", 2: "in progress", 3: "done"}


def task_to_text(task: dict[str, Any]) -> str:
    """Everything worth searching, in plain text. Contact details removed."""
    category = CATEGORY.get(task.get("status_category") or 0, "")
    meta = [
        f"Project: {task.get('project_name') or 'none'}",
        f"Status: {task.get('status_name') or ''} ({category})",
        f"Type: {task.get('type_name') or ''}",
        f"Assignee: {task.get('assignee_name') or 'unassigned'}",
        f"Created by: {task.get('creator_name') or ''}",
        f"Due: {task.get('due_date') or 'none'}",
    ]
    parts = [" | ".join(meta)]
    if description := (task.get("description") or "").strip():
        parts.append(f"Description:\n{description}")
    comments = task.get("comments") or []
    if comments:
        lines = [
            f"- {c.get('user_name') or 'Someone'} ({str(c.get('created_at') or '')[:10]}): "
            f"{c.get('comment') or ''}"
            for c in comments
        ]
        parts.append("Comments:\n" + "\n".join(lines))
    if files := [a.get("file_name") for a in task.get("attachments") or [] if a.get("file_name")]:
        parts.append("Attachments: " + ", ".join(files))
    return redact("\n\n".join(parts))


def chunk_text(text: str) -> list[str]:
    """~1500-char chunks with overlap, cut at paragraph/sentence/word boundaries."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_CHARS, len(text))
        if end < len(text):
            for sep in ("\n\n", ". ", "\n", " "):
                cut = text.rfind(sep, start + CHUNK_CHARS // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        if chunk := text[start:end].strip():
            chunks.append(chunk)
        if end >= len(text):
            break
        back = end - OVERLAP_CHARS
        space = text.find(" ", back, end)
        start = space + 1 if space != -1 else end
    return chunks


async def index_task(db: AsyncSession, task_id: int) -> str:
    """Re-index one task. Returns 'indexed', 'unchanged' or 'deleted'."""
    try:
        task = (await portal.internal_request("GET", f"/internal/tasks/{task_id}/full"))["data"]
    except portal.PortalError as exc:
        if exc.status != 404:
            raise
        await db.execute(delete(TaskChunk).where(TaskChunk.task_id == task_id))
        await db.commit()
        return "deleted"

    code, title = task["task_code"], redact(task["title"])
    header = f"{code}: {title}"
    body = task_to_text(task)
    content_hash = hashlib.sha256(f"{task['team_id']}\n{header}\n{body}".encode()).hexdigest()

    old_hash = await db.scalar(
        select(TaskChunk.content_hash).where(TaskChunk.task_id == task_id).limit(1)
    )
    if old_hash == content_hash:
        return "unchanged"

    # The header goes into every chunk so each one says which task it is
    contents = [f"{header}\n{chunk}" for chunk in chunk_text(body)] or [header]
    vectors = await embeddings.embed_documents(contents)

    await db.execute(delete(TaskChunk).where(TaskChunk.task_id == task_id))
    db.add_all(
        TaskChunk(
            task_id=task_id,
            team_id=task["team_id"],
            task_code=code,
            title=title[:500],
            chunk_index=i,
            content=content,
            content_hash=content_hash,
            embedding=vector,
        )
        for i, (content, vector) in enumerate(zip(contents, vectors, strict=True))
    )
    await db.commit()
    return "indexed"


async def index_doc(db: AsyncSession, doc_id: int) -> str:
    """Re-index one project doc. Returns 'indexed', 'unchanged' or 'deleted'."""
    try:
        doc = (await portal.internal_request("GET", f"/internal/docs/{doc_id}/full"))["data"]
    except portal.PortalError as exc:
        if exc.status != 404:
            raise
        await db.execute(delete(DocChunk).where(DocChunk.doc_id == doc_id))
        await db.commit()
        return "deleted"

    code, title = doc["project_code"], redact(doc["title"])
    header = f"{title} (doc in project {code} {redact(doc['project_name'])})"
    body = redact((doc.get("content") or "").strip())
    content_hash = hashlib.sha256(
        f"{doc['team_id']}\n{doc['project_id']}\n{header}\n{body}".encode()
    ).hexdigest()

    old_hash = await db.scalar(
        select(DocChunk.content_hash).where(DocChunk.doc_id == doc_id).limit(1)
    )
    if old_hash == content_hash:
        return "unchanged"

    contents = [f"{header}\n{chunk}" for chunk in chunk_text(body)] or [header]
    vectors = await embeddings.embed_documents(contents)

    await db.execute(delete(DocChunk).where(DocChunk.doc_id == doc_id))
    db.add_all(
        DocChunk(
            doc_id=doc_id,
            project_id=doc["project_id"],
            team_id=doc["team_id"],
            project_code=code,
            title=title[:500],
            chunk_index=i,
            content=content,
            content_hash=content_hash,
            embedding=vector,
        )
        for i, (content, vector) in enumerate(zip(contents, vectors, strict=True))
    )
    await db.commit()
    return "indexed"


async def index_all(db: AsyncSession) -> dict[str, int]:
    """Index every task and doc Node has and drop chunks of ones that no longer exist."""
    ids: list[int] = (await portal.internal_request("GET", "/internal/tasks/ids"))["data"]
    counts = {"indexed": 0, "unchanged": 0, "deleted": 0, "failed": 0}
    for task_id in ids:
        try:
            counts[await index_task(db, task_id)] += 1
        except portal.PortalError, embeddings.EmbeddingError:
            logger.exception("Indexing task %s failed", task_id)
            await db.rollback()
            counts["failed"] += 1

    result = await db.execute(delete(TaskChunk).where(TaskChunk.task_id.not_in(ids)))
    counts["deleted"] += getattr(result, "rowcount", 0) or 0
    await db.commit()

    doc_ids: list[int] = (await portal.internal_request("GET", "/internal/docs/ids"))["data"]
    counts.update(docs_indexed=0, docs_unchanged=0, docs_deleted=0)
    for doc_id in doc_ids:
        try:
            counts[f"docs_{await index_doc(db, doc_id)}"] += 1
        except portal.PortalError, embeddings.EmbeddingError:
            logger.exception("Indexing doc %s failed", doc_id)
            await db.rollback()
            counts["failed"] += 1
    result = await db.execute(delete(DocChunk).where(DocChunk.doc_id.not_in(doc_ids)))
    counts["docs_deleted"] += getattr(result, "rowcount", 0) or 0
    await db.commit()
    return counts


SEARCH_CANDIDATES = 40
SNIPPET_CHARS = 600


async def search(
    db: AsyncSession, team_ids: list[int], query: str, limit: int
) -> list[dict[str, Any]]:
    """Meaning-based search inside the given teams: vector search, then rerank.

    Returns one hit per task, best first.
    """
    if not team_ids:
        return []
    vector = await embeddings.embed_query(query)
    distance = TaskChunk.embedding.cosine_distance(vector)  # pyright: ignore[reportAttributeAccessIssue]
    chunks = (
        await db.scalars(
            select(TaskChunk)
            .where(TaskChunk.team_id.in_(team_ids))
            .order_by(distance)
            .limit(SEARCH_CANDIDATES)
        )
    ).all()

    ranked = await embeddings.rerank(query, [c.content for c in chunks], top_k=len(chunks))
    hits: dict[int, dict[str, Any]] = {}
    for index, score in ranked:
        chunk = chunks[index]
        if chunk.task_id in hits:
            continue  # keep only the best chunk of each task
        snippet = chunk.content.split("\n", 1)[-1]
        hits[chunk.task_id] = {
            "task_id": chunk.task_id,
            "task_code": chunk.task_code,
            "title": chunk.title,
            "snippet": snippet[:SNIPPET_CHARS],
            "relevance": round(score, 3),
        }
        if len(hits) == limit:
            break
    return list(hits.values())


async def search_docs(
    db: AsyncSession,
    team_ids: list[int],
    query: str,
    limit: int,
    project_id: int | None = None,
) -> list[dict[str, Any]]:
    """Meaning-based search in project docs of the given teams (or one project).

    Returns one hit per doc, best first."""
    if not team_ids:
        return []
    vector = await embeddings.embed_query(query)
    distance = DocChunk.embedding.cosine_distance(vector)  # pyright: ignore[reportAttributeAccessIssue]
    stmt = select(DocChunk).where(DocChunk.team_id.in_(team_ids))
    if project_id is not None:
        stmt = stmt.where(DocChunk.project_id == project_id)
    chunks = (await db.scalars(stmt.order_by(distance).limit(SEARCH_CANDIDATES))).all()
    if not chunks:
        return []

    ranked = await embeddings.rerank(query, [c.content for c in chunks], top_k=len(chunks))
    hits: dict[int, dict[str, Any]] = {}
    for index, score in ranked:
        chunk = chunks[index]
        if chunk.doc_id in hits:
            continue
        hits[chunk.doc_id] = {
            "doc_id": chunk.doc_id,
            "project_id": chunk.project_id,
            "project_code": chunk.project_code,
            "title": chunk.title,
            "snippet": chunk.content.split("\n", 1)[-1][:SNIPPET_CHARS],
            "relevance": round(score, 3),
        }
        if len(hits) == limit:
            break
    return list(hits.values())
