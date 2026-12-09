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
