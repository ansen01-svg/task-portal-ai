import os

# Point the whole app at the test DB before anything imports settings.
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5434/task_portal_ai_test",
)
os.environ["ACCESS_TOKEN_SECRET"] = "test-secret-at-least-32-bytes-long!!"
os.environ["CORS_ORIGINS"] = '["http://localhost:3000"]'
os.environ["ANTHROPIC_API_KEY"] = "test-key"
os.environ["INTERNAL_API_KEY"] = "test-internal-key"
os.environ["VOYAGE_API_KEY"] = "test-voyage-key"

from collections.abc import AsyncIterator, Callable  # noqa: E402
from datetime import UTC, datetime, timedelta  # noqa: E402

import jwt  # noqa: E402
import pytest  # noqa: E402
from httpx import ASGITransport, AsyncClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from task_portal_ai import models  # noqa: E402, F401  (registers all tables)
from task_portal_ai.db.base import Base  # noqa: E402
from task_portal_ai.db.database import engine  # noqa: E402
from task_portal_ai.main import app  # noqa: E402

ORIGIN = "http://localhost:3000"

MakeToken = Callable[..., str]


@pytest.fixture(scope="session", autouse=True)
async def database() -> AsyncIterator[None]:
    assert engine.url.database == "task_portal_ai_test", "Refusing to run tests on a non-test DB"
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


@pytest.fixture(autouse=True)
async def clean_tables() -> AsyncIterator[None]:
    yield
    if not Base.metadata.sorted_tables:
        return
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    async with engine.begin() as conn:
        await conn.execute(text(f"TRUNCATE {tables} CASCADE"))


@pytest.fixture
def make_token() -> MakeToken:
    """Signs a token exactly like task-portal-api's signAccessToken."""

    def _make(
        user_id: int = 1,
        role: int = 1,
        secret: str = "test-secret-at-least-32-bytes-long!!",
        issuer: str = "task-portal",
        audience: str = "user",
        expires_in: timedelta = timedelta(days=1),
    ) -> str:
        now = datetime.now(UTC)
        payload = {
            "id": user_id,
            "role": role,
            "iat": now,
            "exp": now + expires_in,
            "iss": issuer,
            "aud": audience,
        }
        return jwt.encode(payload, secret, algorithm="HS256")

    return _make


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test", headers={"Origin": ORIGIN}
    ) as c:
        yield c


MakeClient = Callable[[int], AsyncClient]


@pytest.fixture
async def make_client(make_token: MakeToken) -> AsyncIterator[MakeClient]:
    """A client logged in as the given portal user id (own cookie jar per client)."""
    clients: list[AsyncClient] = []

    def _make(user_id: int) -> AsyncClient:
        c = AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", headers={"Origin": ORIGIN}
        )
        c.cookies.set("access_token", make_token(user_id=user_id))
        clients.append(c)
        return c

    yield _make
    for c in clients:
        await c.aclose()


@pytest.fixture
def user_client(make_client: MakeClient) -> AsyncClient:
    return make_client(1)
