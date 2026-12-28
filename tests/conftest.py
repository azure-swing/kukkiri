import pytest

from kukkiri import weights


@pytest.fixture(autouse=True)
def shipped_detector(monkeypatch):
    monkeypatch.delenv("KUKKIRI_DETECTOR", raising=False)
    weights.select_detector(weights.OWN_DETECTOR)
    yield
    weights.select_detector(weights.DEFAULT_DETECTOR)
