"""Shared pytest fixtures: isolated in-memory async SQLite database per test."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from backend.app.config import Settings
from backend.app.db.session import build_engine, build_sessionmaker, create_all_tables
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        database_url="sqlite+aiosqlite:///:memory:",
        local_mock_mode=True,
    )


@pytest.fixture
async def db_engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = build_engine(test_settings)
    await create_all_tables(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with build_sessionmaker(db_engine)() as session:
        yield session
