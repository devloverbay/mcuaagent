import json
import random

import httpx
import pytest

from helpers import make_candidate, make_cfg

from mcuaagent.decision.client_2b import (
    DecisionClient, build_choice_payload, build_noul_payload, parse_decision, parse_noul_score,
)

IDS = ["ax_1", "ax_2", "ax_3"]


def _d(data, ids=IDS, **kw):
    return parse_decision(data, ids, **kw)


def test_parse_flat_response():
    d = _d({"choice": "ax_2", "p_none": 0.05, "confidence": 0.81, "done": 0.12})
    assert d.ok and d.choice == "ax_2"
    assert d.p_none == 0.05 and abs(d.confidence - 0.81) < 1e-9 and abs(d.done - 0.12) < 1e-9


def test_parse_openai_style_wrapped_json_content():
    inner = json.dumps({"choice": "ax_1", "confidence": 0.9, "p_none": 0.03, "done": 0.0})
    data = {"choices": [{"message": {"role": "assistant", "content": "```json\n" + inner + "\n```"}}]}
    d = _d(data)
    assert d.choice == "ax_1" and abs(d.confidence - 0.9) < 1e-9


def test_parse_probabilities_dict():
    data = {"probabilities": {"ax_1": 0.1, "ax_2": 0.7, "ax_3": 0.0, "none": 0.2}, "done": 0.0}
    d = _d(data)
    assert d.choice == "ax_2"
    assert abs(d.confidence - 0.7) < 1e-6
    assert abs(d.p_none - 0.2) < 1e-6


def test_parse_probabilities_list_with_none_and_without_none():
    d = _d({"probs": [0.1, 0.6, 0.1, 0.2]})
    assert d.choice == "ax_2" and abs(d.p_none - 0.2) < 1e-6
    d2 = _d({"probs": [0.2, 0.7, 0.1]})
    assert d2.choice == "ax_2" and d2.p_none == 0.0


def test_parse_logits_softmax():
    d = _d({"scores": {"ax_1": -2.0, "ax_2": 3.0, "ax_3": 0.0, "none": -1.0}})
    assert d.choice == "ax_2"
    assert 0.8 < d.confidence < 1.0
    assert 0.0 <= d.p_none < 0.05


def test_parse_per_question_nested():
    data = {"next_control": {"choice": "ax_3", "confidence": 0.66}, "done": {"answer": "yes", "probability": 0.88}}
    d = _d(data)
    assert d.choice == "ax_3" and abs(d.confidence - 0.66) < 1e-9 and abs(d.done - 0.88) < 1e-9


def test_parse_plain_text_choice():
    d = _d({"choices": [{"message": {"content": "ax_2"}}]})
    assert d.choice == "ax_2"
    assert d.confidence == 1.0 and d.p_none == 0.0
    assert d.raw_excerpt.startswith("(no probabilities in response)")


def test_parse_none_variants():
    assert _d({"choice": "none", "done": 0.1}).choice == "none"
    assert _d({"choice": "以上都不是"}).choice == "none"
    d = _d({"choice": "none", "done": 0.1})
    assert d.p_none == 1.0 and d.confidence == 0.0


def test_parse_done_variants():
    assert abs(_d({"choice": "ax_1", "done": True}).done - 1.0) < 1e-9
    assert _d({"choice": "ax_1", "done": False}).done == 0.0
    assert abs(_d({"choice": "ax_1", "done": "是"}).done - 1.0) < 1e-9
    assert _d({"choice": "ax_1", "done": "否"}).done == 0.0
    assert abs(_d({"choice": "ax_1", "done": "85"}).done - 0.85) < 1e-9
    assert abs(_d({"choice": "ax_1", "noul": {"yes": 0.6, "no": 0.2}}).done - 0.75) < 1e-9
    assert _d({"choice": "ax_1", "done": "unsure"}).done == 0.5
    assert _d({"choice": "ax_1"}).done == 0.0


def test_parse_invalid_or_missing_choice_is_error():
    d = _d({"foo": "bar"})
    assert not d.ok and "choice" in d.error
    # a random string that is not a candidate id is not accepted
    d2 = _d({"choices": [{"message": {"content": "I think it is the blue button"}}]})
    assert not d2.ok


def test_parse_confidence_float_string_and_clamp():
    d = _d({"choice": "ax_1", "confidence": "0.75"})
    assert abs(d.confidence - 0.75) < 1e-9
    d2 = _d({"choice": "ax_1", "confidence": 3.2})
    assert d2.confidence == 1.0  # out-of-range confidence ignored -> safe default 1.0


def test_probability_temperature_flattens_distribution():
    data = {"probabilities": {"ax_1": 0.5, "ax_2": 0.25, "none": 0.25}}
    base = _d(data, temperature=1.0)
    hot = _d(data, temperature=0.5)
    cold = _d(data, temperature=2.0)
    assert base.choice == hot.choice == cold.choice == "ax_1"
    assert hot.confidence > base.confidence > cold.confidence  # lower T -> sharper
    assert hot.p_none < base.p_none < cold.p_none
    assert 0.8 < hot.confidence + hot.p_none < 1.0  # still a normalized distribution (ax_2 also has mass)


def test_parse_noul_score_variants():
    assert parse_noul_score({"noul": 0.8}) == 0.8
    assert parse_noul_score({"noul": "yes"}) == 1.0
    assert parse_noul_score({"noul": "否"}) == 0.0
    assert parse_noul_score({"done": True}) == 1.0
    assert parse_noul_score({"probabilities": {"yes": 0.7, "no": 0.3}}) == 0.7
    assert parse_noul_score({"choices": [{"message": {"content": "{\"noul\": 0.4}"}}]}) == 0.4
    assert parse_noul_score({"answer": 73}) == 0.73
    assert parse_noul_score({"unrelated": 1}) is None
    assert parse_noul_score({"noul": None}) is None


LEGACY_CFG = {"api": "legacy"}


def test_build_choice_payload_legacy_contract():
    cands = [make_candidate("ax_1", "搜索"), make_candidate("ax_2", "发送", point_norm=(500, 500), bbox_norm=(450, 450, 100, 100))]
    payload = build_choice_payload("data:image/png;base64,AAA", cands, "点击搜索", {"app": "a", "window": "w", "step": 2}, "是否完成？", rng=random.Random(0), api="legacy")
    assert payload["images"] == ["data:image/png;base64,AAA"]
    assert payload["coords"] == "norm1000"
    assert payload["state"] == {"app": "a", "window": "w", "step": 2}
    q = payload["questions"]
    assert q["next_control"]["type"] == "choice" and q["next_control"]["render"] == "marks"
    assert q["next_control"]["instructions"] == "点击搜索"
    crit = q["next_control"]["criteria"]
    assert set(crit.keys()) == {"ax_1", "ax_2", "none"}
    assert crit["none"] == "以上都不是"
    assert crit["ax_1"]["text"] == "搜索" and crit["ax_1"]["region"] == {"image": 0, "point": [108, 115]}
    assert q["done"] == {"type": "noul", "instructions": "是否完成？"}
    noul_payload = build_noul_payload("data:x", "上一步是否成功？", {"app": "a"}, api="legacy")
    assert noul_payload["questions"]["verify"] == {"type": "noul", "instructions": "上一步是否成功？"}
    assert noul_payload["images"] == ["data:x"]


def test_build_choice_payload_decide_api_contract():
    cands = [make_candidate("ax_1", "搜索框", point_norm=(108, 115)), make_candidate("dom_2", "发送", source="dom", point_norm=(500, 500), bbox_norm=(450, 450, 100, 100))]
    payload = build_choice_payload("data:image/png;base64,AAA", cands, "点击搜索框", {"app": "com.apple.finder", "window": "首页", "step": 3}, "当前界面是否已满足：窗口标题包含「结果」？", rng=random.Random(0))
    assert payload["model"] == "VLX-Decide-1.0-27B"
    assert set(payload.keys()) == {"model", "state", "questions"}
    state = payload["state"]
    assert isinstance(state, list) and len(state) == 2 and isinstance(state[0], str)
    assert "点击搜索框" in state[0] and "com.apple.finder" in state[0] and "首页" in state[0]
    assert "徽章" in state[0]
    assert state[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    q = payload["questions"]
    assert set(q.keys()) == {"next_control", "done"}
    nc = q["next_control"]
    assert nc["type"] == "choice" and "点击搜索框" in nc["instructions"]
    crit = nc["criteria"]
    assert set(crit.keys()) == {"ax_1", "dom_2", "none"}
    assert crit["ax_1"] == "搜索框（截图徽章编号 1）" and crit["dom_2"] == "发送（截图徽章编号 2）"
    assert crit["none"].startswith("以上都不是")
    done = q["done"]
    assert done["type"] == "noul" and "窗口标题包含「结果」" in done["instructions"]
    assert set(done["criteria"].keys()) == {"true", "false"} and done["criteria"]["true"] and done["criteria"]["false"]

    noul_payload = build_noul_payload("data:image/png;base64,BBB", "上一步是否成功？", {"app": "a", "window": "w"})
    assert noul_payload["model"] == "VLX-Decide-1.0-27B"
    assert noul_payload["state"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}
    v = noul_payload["questions"]["verify"]
    assert v["type"] == "noul" and v["instructions"] == "上一步是否成功？" and set(v["criteria"].keys()) == {"true", "false"}


def test_parse_decide_api_answers_format():
    data = {"model": "vlx-decide-test-27b-261130", "answers": {
        "done": {"type": "noul", "noul": 0.95},
        "next_control": {"type": "choice", "choice": "ax_2", "probabilities": {"ax_1": 0.01, "ax_2": 0.98, "none": 0.01}, "confidence": 0.98},
    }, "usage": {"input_tokens": 3490}, "id": "gen-dec-x"}
    d = _d(data, ["ax_1", "ax_2"])
    assert d.ok and d.choice == "ax_2"
    assert abs(d.p_none - 0.01) < 1e-9 and abs(d.confidence - 0.98) < 1e-9 and abs(d.done - 0.95) < 1e-9


def test_parse_decide_api_none_keeps_service_confidence():
    # Real response shape: choice=none, p_none=0.653, but the service's `confidence` is 0.242 (not p_none)
    data = {"model": "vlx-decide-test-27b-261130", "answers": {
        "done": {"type": "noul", "noul": 0.1064},
        "next_control": {"type": "choice", "choice": "none", "probabilities": {"ax_1": 0.0797, "ax_2": 0.2671, "none": 0.6532}, "confidence": 0.2423},
    }}
    d = _d(data, ["ax_1", "ax_2"])
    assert d.choice == "none"
    assert abs(d.p_none - 0.6532) < 1e-9
    assert abs(d.confidence - 0.2423) < 1e-9  # explicit confidence wins over probabilities[choice]
    assert abs(d.done - 0.1064) < 1e-9


def test_parse_noul_score_decide_answers_format():
    assert parse_noul_score({"answers": {"verify": {"type": "noul", "noul": 0.93}}}) == 0.93
    assert parse_noul_score({"model": "m", "answers": {"verify": {"type": "noul", "noul": 0.07}}, "id": "x"}) == 0.07


def _client(handler, **over):
    cfg = make_cfg(**over)
    return DecisionClient(cfg, transport=httpx.MockTransport(handler))


def test_client_decide_posts_expected_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choice": "ax_2", "confidence": 0.9, "p_none": 0.04, "done": 0.1})

    client = _client(handler, decision__api_key="secret")
    cands = [make_candidate("ax_1", "搜索"), make_candidate("ax_2", "发送", fingerprint="fp2")]
    d = client.decide("data:image/png;base64,AAA", cands, "点击搜索", {"app": "a", "window": "w", "step": 1}, "完成了吗？", rng=random.Random(0))
    assert d.choice == "ax_2" and d.ok and d.latency_ms >= 0
    assert seen["url"] == "http://127.0.0.1:9/v1/systemone"
    assert seen["auth"] == "Bearer secret"
    body = seen["body"]
    assert body["model"] == "VLX-Decide-1.0-27B"
    assert body["state"][1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
    assert "点击搜索" in body["state"][0] and "点击搜索" in body["questions"]["next_control"]["instructions"]
    assert set(body["questions"]["next_control"]["criteria"]) == {"ax_1", "ax_2", "none"}
    assert body["questions"]["next_control"]["criteria"]["ax_2"] == "发送（截图徽章编号 2）"
    assert body["questions"]["done"]["type"] == "noul" and body["questions"]["done"]["instructions"] == "完成了吗？"
    assert set(body["questions"]["done"]["criteria"]) == {"true", "false"}
    assert "images" not in body and "coords" not in body
    client.close()


def test_client_decide_parses_decide_api_answers():
    def handler(request):
        return httpx.Response(200, json={"model": "vlx-decide-test-27b-261130", "answers": {
            "done": {"type": "noul", "noul": 0.1},
            "next_control": {"type": "choice", "choice": "ax_2", "probabilities": {"ax_1": 0.05, "ax_2": 0.93, "none": 0.02}, "confidence": 0.93},
        }, "usage": {"input_tokens": 100}, "id": "x"})

    client = _client(handler)
    d = client.decide("data:image/png;base64,AAA", [make_candidate("ax_1", "搜索"), make_candidate("ax_2", "发送", fingerprint="fp2")], "点击发送", {"app": "a", "window": "w", "step": 1}, "完成了吗？")
    assert d.ok and d.choice == "ax_2" and d.done == 0.1 and abs(d.p_none - 0.02) < 1e-9 and abs(d.confidence - 0.93) < 1e-9
    client.close()


def test_client_decide_respects_legacy_api_mode():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "p_none": 0.02, "done": 0.0})

    client = _client(handler, decision__api="legacy")
    d = client.decide("data:x", [make_candidate("ax_1", "搜索")], "点击搜索", {"app": "a"}, "?")
    assert d.ok and d.choice == "ax_1"
    assert seen["body"]["images"] == ["data:x"] and "model" not in seen["body"]
    client.close()


def test_client_retries_on_500_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "p_none": 0.0, "done": 0.0})

    client = _client(handler, decision__retries=1)
    d = client.decide("data:x", [make_candidate("ax_1", "搜索")], "点击搜索", {}, "?")
    assert d.ok and d.choice == "ax_1" and calls["n"] == 2
    client.close()


def test_client_does_not_retry_4xx():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, text="bad request: invalid schema")

    client = _client(handler, decision__retries=2)
    d = client.decide("data:x", [make_candidate("ax_1", "搜索")], "点击搜索", {}, "?")
    assert not d.ok and "HTTP 400" in d.error and calls["n"] == 1
    client.close()


def test_client_timeout_returns_error_decision():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    client = _client(handler, decision__retries=0, decision__timeout_s=1.0)
    d = client.decide("data:x", [make_candidate("ax_1", "搜索")], "点击搜索", {}, "?")
    assert not d.ok and "超时" in d.error and d.latency_ms >= 0
    client.close()


def test_client_noul():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"noul": 0.73})

    client = _client(handler)
    score, lat, err = client.noul("data:x", "上一步是否成功？", {"app": "a", "window": "w"})
    assert err == "" and abs(score - 0.73) < 1e-9 and lat >= 0
    assert seen["body"]["questions"]["verify"]["type"] == "noul"
    assert seen["body"]["model"] == "VLX-Decide-1.0-27B"
    assert seen["body"]["state"][1] == {"type": "image_url", "image_url": {"url": "data:x"}}
    assert set(seen["body"]["questions"]["verify"]["criteria"]) == {"true", "false"}
    client.close()


def test_client_tcp_unreachable():
    client = _client(lambda request: httpx.Response(200, json={}), decision__url="http://127.0.0.1:9/v1/systemone")
    ok, msg = client.tcp_reachable()
    assert ok is False and "不可达" in msg
    client.close()
