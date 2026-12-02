"""Called by Node (BullMQ worker) to keep the search index in sync. Not for browsers."""

from secrets import compare_digest
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, status

from task_portal_ai.api.dependencies import DbSession
from task_portal_ai.core.config import settings
from task_portal_ai.services import embeddings, file_indexing, indexing, portal


def verify_internal_key(x_internal_key: Annotated[str, Header()] = "") -> None:
    if settings.internal_api_key is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not Found")
    if not compare_digest(x_internal_key, settings.internal_api_key.get_secret_value()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid internal key")


router = APIRouter(prefix="/index", tags=["index"], dependencies=[Depends(verify_internal_key)])


@router.post("/task/{task_id}")
async def index_task(task_id: int, db: DbSession) -> dict[str, str]:
    try:
        return {"result": await indexing.index_task(db, task_id)}
    except (portal.PortalError, embeddings.EmbeddingError) as exc:
        # 503 makes the BullMQ job retry later
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


@router.post("/doc/{doc_id}")
async def index_doc(doc_id: int, db: DbSession) -> dict[str, str]:
    try:
        return {"result": await indexing.index_doc(db, doc_id)}
    except (portal.PortalError, embeddings.EmbeddingError) as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


@router.post("/file/{file_id}")
async def index_file(file_id: int, db: DbSession) -> dict[str, str]:
    try:
        return {"result": await file_indexing.index_file(db, file_id)}
    except (portal.PortalError, embeddings.EmbeddingError) as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc


@router.post("/all")
async def index_all(db: DbSession) -> dict[str, int]:
    try:
        return await indexing.index_all(db) | await file_indexing.index_all_files(db)
    except portal.PortalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
