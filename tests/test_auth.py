from datetime import timedelta

import pytest
from httpx import AsyncClient

from tests.conftest import MakeToken


async def test_me_with_portal_cookie(client: AsyncClient, make_token: MakeToken) -> None:
    client.cookies.set("access_token", make_token(user_id=42, role=2))
    r = await client.get("/api/v1/me")
    assert r.status_code == 200
    assert r.json() == {"id": 42, "role": 2}


async def test_me_with_bearer_header(client: AsyncClient, make_token: MakeToken) -> None:
    r = await client.get("/api/v1/me", headers={"Authorization": f"Bearer {make_token(user_id=7)}"})
    assert r.status_code == 200
    assert r.json()["id"] == 7


async def test_me_without_token(client: AsyncClient) -> None:
    r = await client.get("/api/v1/me")
    assert r.status_code == 401


@pytest.mark.parametrize(
    "kwargs",
    [
        {"secret": "wrong-secret-at-least-32-bytes-long!"},
        {"issuer": "someone-else"},
        {"audience": "otp"},  # the short-lived OTP token must not work here
        {"expires_in": timedelta(seconds=-1)},
    ],
)
async def test_me_rejects_bad_tokens(
    client: AsyncClient, make_token: MakeToken, kwargs: dict
) -> None:
    client.cookies.set("access_token", make_token(**kwargs))
    r = await client.get("/api/v1/me")
    assert r.status_code == 401


async def test_me_rejects_garbage(client: AsyncClient) -> None:
    client.cookies.set("access_token", "not-a-jwt")
    r = await client.get("/api/v1/me")
    assert r.status_code == 401
