import os

import pytest

from leduc.agents.factory import load_study_key


def test_only_selected_study_key_is_loaded(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('OPENAI_API_KEY=other\nexport GROQ_API_KEY="value-1" # study account\n')
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "existing")
    load_study_key("groq", path)
    assert os.environ["GROQ_API_KEY"] == "value-1"
    assert os.environ["OPENAI_API_KEY"] == "existing"
    path.write_text("GROQ_API_KEY=value-2")
    load_study_key("groq", path)
    assert os.environ["GROQ_API_KEY"] == "value-1"


def test_invalid_credential_error_excludes_the_value(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text('GROQ_API_KEY="broken-value')
    with pytest.raises(ValueError, match="Invalid GROQ_API_KEY") as exc:
        load_study_key("groq", path)
    assert "broken-value" not in str(exc.value)


def test_study_refuses_a_missing_or_rejected_key(monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError
    from leduc.agents.factory import check_study_key

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Set GROQ_API_KEY"):
        check_study_key("groq", opener=lambda *a, **k: None)
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    seen = []

    def rejected(request, timeout):
        seen.append(request.full_url)
        raise HTTPError(request.full_url, 401, "Unauthorized", {}, BytesIO())
    with pytest.raises(ValueError, match="rejected GROQ_API_KEY") as exc:
        check_study_key("groq", opener=rejected)
    assert "secret-value" not in str(exc.value)
    assert seen == ["https://api.groq.com/openai/v1/models"]

    class Accepted:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    check_study_key("groq", opener=lambda request, timeout: Accepted())
