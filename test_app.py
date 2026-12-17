from types import SimpleNamespace
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

def test_paperpulse():
    app = AppTest.from_file("app.py", default_timeout=90).run()
    assert not app.exception
    from storage import paths
    import json
    rows = json.loads(paths()[1].read_text(encoding="utf-8"))
    query = next(r["title"] for r in rows if r.get("type") == "research" and "recent" not in r["title"].lower())
    response = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Test answer"))])]
    with patch("groq.Groq") as provider:
        provider.return_value.chat.completions.create.return_value = response
        app.radio(key="search_mode").set_value("A specific paper").run()
        app.chat_input[0].set_value(query).run()
        assert not app.exception
        msg = app.session_state["messages"][-1]
        prompt = provider.return_value.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
        assert msg["sources"] and all(doc["text"] in prompt for doc in msg["sources"])
    next(b for b in app.button if b.label == "Compare papers").click().run()
    app.multiselect[0].set_value([0, 1]).run()
    assert not app.exception and len(app.dataframe[0].value) == 2
    next(b for b in app.button if "Digest" in b.label).click().run()
    assert not app.exception

if __name__ == "__main__":
    test_paperpulse()
    print("App smoke test passed")
