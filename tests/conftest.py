import pytest

import server


@pytest.fixture(autouse=True)
def _acting_unavailable_by_default(monkeypatch):
    monkeypatch.setattr(server, "acting_available", lambda: False)
