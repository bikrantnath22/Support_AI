import pytest


@pytest.fixture(autouse=True)
def clean_tables():
    """Overrides the database cleanup from tests/conftest.py: unit tests never touch Postgres."""
    yield