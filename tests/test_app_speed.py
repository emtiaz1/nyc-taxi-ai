"""The page must not repeat its queries on every click, and Compare can ask the LLM."""
import os
import pytest
from streamlit.testing.v1 import AppTest
from llm import pipeline as L

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")

@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("USE_SAMPLE_DATA", "1")
    return AppTest.from_file(APP, default_timeout=120)

def test_same_filters_reuse_results_and_new_filters_do_not(app, monkeypatch):
    calls, real = [], L.preset_insights
    monkeypatch.setattr(L, "preset_insights", lambda *a: (calls.append(a[1:]), real(*a))[1])
    app.run(); assert not app.exception
    first, n = app.metric[0].value, len(calls)
    app.run(); assert not app.exception and len(calls) == n and app.metric[0].value == first
    hours = next(s for s in app.sidebar.slider if s.label == "Pickup hour")
    hours.set_value((8, 10)).run()
    assert not app.exception and len(calls) == n + 1 and app.metric[0].value != first

def test_compare_tab_explains_with_ai(app, monkeypatch):
    seen = []
    monkeypatch.setattr(L, "has_key", lambda: True)
    monkeypatch.setattr(L, "narrate", lambda task, data, lang="en": (seen.append((task, data)), ("**Group A is busier.**", "Gemini"))[1])
    app.session_state["explore_en"] = "Compare"
    app.run(); assert not app.exception
    app.button(key="b_compare").click().run(); assert not app.exception
    assert len(seen) == 1 and "Average fare" in seen[0][1] and "A: " in seen[0][1]
    assert any("Group A is busier" in m.value for m in app.markdown)
