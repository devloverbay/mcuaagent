import os

from mcuaagent.config import Config, load_config


def _clear_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("MCUAAGENT_"):
            monkeypatch.delenv(k, raising=False)


def test_expand_env_and_defaults(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    p = tmp_path / "c.yaml"
    p.write_text(
        "decision:\n  url: \"${MY_URL:-http://127.0.0.1:8000/v1/systemone}\"\n  api_key: \"${MY_KEY:-}\"\n"
        "llm:\n  base_url: \"${MY_LLM:-}\"\n  model: m\nthresholds:\n  done: 0.7\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("MY_KEY", "secret-123")
    cfg = load_config(p, env_dir=tmp_path)
    assert cfg.get("decision.url") == "http://127.0.0.1:8000/v1/systemone"
    assert cfg.get("decision.api_key") == "secret-123"
    assert cfg.get("llm.base_url") == ""
    assert cfg.thresholds["done"] == 0.7
    assert cfg.thresholds["abstain"] == 0.5  # default
    monkeypatch.setenv("MY_URL", "http://gpu-box:9000/v1/systemone")
    cfg2 = load_config(p, env_dir=tmp_path)
    assert cfg2.get("decision.url") == "http://gpu-box:9000/v1/systemone"


def test_env_overrides_and_public_dict_masks_secrets(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    p = tmp_path / "c.yaml"
    p.write_text("decision:\n  url: http://x\n  api_key: abc\nllm:\n  api_key: xyz\nsafety:\n  allowed_contacts: []\n", encoding="utf-8")
    monkeypatch.setenv("MCUAAGENT_DECISION_URL", "http://override/v1/systemone")
    monkeypatch.setenv("MCUAAGENT_DECISION_MOCK", "true")
    monkeypatch.setenv("MCUAAGENT_ALLOWED_CONTACTS", "张三, 李四")
    monkeypatch.setenv("MCUAAGENT_CONFIRM_MODE", "ask")
    cfg = load_config(p, env_dir=tmp_path)
    assert cfg.get("decision.url") == "http://override/v1/systemone"
    assert cfg.get("decision.mock") is True
    assert cfg.section("safety")["allowed_contacts"] == ["张三", "李四"]
    assert cfg.get("safety.confirm_mode") == "ask"
    public = cfg.public_dict()
    assert public["decision"]["api_key"] == "***"
    assert public["llm"]["api_key"] == "***"
    assert cfg.get("decision.api_key") == "abc"  # original untouched


def test_dotenv_loading_does_not_override_real_env(tmp_path, monkeypatch):
    _clear_env(monkeypatch)
    (tmp_path / ".env").write_text("MY_A=from-dotenv\nMY_B=\"quoted value\"\n# comment\nexport MY_C=3\n", encoding="utf-8")
    monkeypatch.setenv("MY_A", "from-env")
    p = tmp_path / "c.yaml"
    p.write_text("a: \"${MY_A:-}\"\nb: \"${MY_B:-}\"\nc: \"${MY_C:-}\"\n", encoding="utf-8")
    cfg = load_config(p, env_dir=tmp_path)
    assert cfg.get("a") == "from-env"
    assert cfg.get("b") == "quoted value"
    assert cfg.get("c") == "3"


def test_config_helpers():
    cfg = Config({"a": {"b": {"c": 1}}})
    assert cfg.get("a.b.c") == 1
    assert cfg.get("a.b.missing", 5) == 5
    cfg.set("a.b.d", 2)
    assert cfg.get("a.b.d") == 2
    c2 = cfg.with_overrides(a__b__c=9)
    assert c2.get("a.b.c") == 9 and cfg.get("a.b.c") == 1
