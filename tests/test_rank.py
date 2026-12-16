from mcuaagent.candidates.rank import normalize_text, score_candidate, text_match_score, tokenize


def test_normalize_strips_punct_and_spaces():
    assert normalize_text(" 点击 搜索！ ") == "点击搜索"
    assert normalize_text("Send Message.") == "sendmessage"


def test_exact_and_substring_match():
    assert text_match_score("搜索", "搜索") == 1.0
    assert text_match_score("搜索", "点击搜索按钮") > 0.8
    assert text_match_score("发送", "点击搜索") < 0.2


def test_token_match_for_mixed_text():
    assert text_match_score("Send message", "click send") > 0.2
    assert tokenize("点击搜索") >= {"点击", "击搜", "搜索"}


def test_score_prefers_relevant_candidate_and_source_prior():
    ins = "点击搜索"
    rel_ax = score_candidate("搜索", ins, "ax", (100, 100, 80, 30))
    rel_ocr = score_candidate("搜索", ins, "ocr", (100, 100, 80, 30))
    irr_ax = score_candidate("设置", ins, "ax", (100, 100, 80, 30))
    assert rel_ax > rel_ocr > irr_ax
    assert 0.0 <= irr_ax < 0.2
