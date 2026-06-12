import pytest

from deepseek4free.config import DeepSeekConfig
from deepseek4free.errors import AuthenticationError


def test_requires_token():
    with pytest.raises(AuthenticationError):
        DeepSeekConfig.resolve(None)


def test_env_fallback(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_AUTH_TOKEN", "from-env")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.test/api")
    cfg = DeepSeekConfig.resolve()
    assert cfg.auth_token == "from-env"
    assert cfg.base_url == "https://example.test/api"


def test_explicit_args_win(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_AUTH_TOKEN", "from-env")
    cfg = DeepSeekConfig.resolve("explicit", impersonate="chrome131")
    assert cfg.auth_token == "explicit"
    assert cfg.impersonate == "chrome131"


def test_headers_include_auth_and_pow():
    cfg = DeepSeekConfig(auth_token="tok")
    h = cfg.headers("POWVALUE")
    assert h["authorization"] == "Bearer tok"
    assert h["x-ds-pow-response"] == "POWVALUE"
    # No PoW header when not provided.
    assert "x-ds-pow-response" not in cfg.headers()
