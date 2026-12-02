from pydantic import BaseModel


class SuggestedLabel(BaseModel):
    id: int
    name: str
    color: str | None


class LabelSuggestions(BaseModel):
    labels: list[SuggestedLabel]


class DuplicateTask(BaseModel):
    task_id: int
    task_code: str | None
    title: str
    snippet: str
    relevance: float


class DuplicateResults(BaseModel):
    tasks: list[DuplicateTask]


class SuggestedEpic(BaseModel):
    id: int
    name: str
    color: str | None


class EpicSuggestion(BaseModel):
    epic: SuggestedEpic | None
