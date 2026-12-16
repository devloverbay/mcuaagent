from helpers import make_candidate, make_cfg, make_image, make_obs, node_ax

from mcuaagent.mac.ocr import OCRItem
from mcuaagent.models import ActionResult, Plan, PlanStep, Rect
from mcuaagent.verify.rules import RuleEngine, a_hash, a_hash_hex, hamming, region_diff_ratio


class FakeOCR:
    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        return [OCRItem(text=t, confidence=0.9, bbox_norm=(10, 10 + 20 * i, 100, 15)) for i, t in enumerate(self.texts)]


def _engine(ocr_texts=None, **over):
    cfg = make_cfg(**over)
    cfg.set("ocr.enabled", True)
    fake = FakeOCR(ocr_texts or [])
    return RuleEngine(cfg, ocr_reader=fake), fake


# ----------------------------------------------------------------- image utils
def test_ahash_and_hamming():
    a = make_image()
    b = make_image(rects=[(0, 0, 200, 400)])
    assert a_hash(a) == a_hash(make_image()) and hamming(a_hash(a), a_hash(a)) == 0
    assert hamming(a_hash(a), a_hash(b)) > 0
    assert isinstance(a_hash_hex(a), str) and len(a_hash_hex(a)) == 16


def test_region_diff_ratio_whole_and_region():
    a = make_image()
    b = make_image(rects=[(100, 100, 200, 200)])  # dark square covering the center quarter
    assert region_diff_ratio(a, a) == 0.0
    assert region_diff_ratio(a, b) > 0.05
    # bbox far away from the changed area -> ~0
    far = region_diff_ratio(a, b, bbox_norm=(600, 600, 80, 80), margin_norm=10)
    near = region_diff_ratio(a, b, bbox_norm=(250, 250, 40, 40), margin_norm=25)
    assert far == 0.0 and near > 0.3
    # different sizes -> treated as changed
    assert region_diff_ratio(a, make_image(size=(200, 200))) == 1.0


# ----------------------------------------------------------------- explicit checks
def test_explicit_checks_app_title_text():
    eng, fake = _engine(["我到了"])
    obs = make_obs(title="与张三的聊天", bundle="com.tencent.xinWeChat", app="WeChat", texts=["我到了", "你好"])
    r = eng.eval_checks([{"type": "app", "value": "微信"}, {"type": "window_title_contains", "value": "张三"}], obs)
    assert r.status == "PASS"
    r2 = eng.eval_checks([{"type": "app", "value": "Finder"}], obs)
    assert r2.status == "FAIL" and r2.evidence[0]["actual"] == "com.tencent.xinWeChat"
    r3 = eng.eval_checks([{"type": "window_title_contains", "value": "李四"}], obs)
    assert r3.status == "FAIL"
    r4 = eng.eval_checks([{"type": "window_title_not_contains", "value": "李四"}], obs)
    assert r4.status == "PASS"
    # found in AX text
    r5 = eng.eval_checks([{"type": "text_visible", "value": "我到了"}], obs)
    assert r5.status == "PASS" and r5.evidence[0]["source"] == "ax_or_ocr"
    # found only via lazy OCR (AX + OCR'd nodes don't contain it)
    obs2 = make_obs(title="与张三的聊天", bundle="com.tencent.xinWeChat", app="WeChat", texts=["你好"], phash="otherhash")
    r6 = eng.eval_checks([{"type": "text_visible", "value": "到了"}], obs2)
    assert r6.status == "PASS" and r6.evidence[0]["source"] == "ocr" and fake.calls == 1
    # absent everywhere -> FAIL
    r7 = eng.eval_checks([{"type": "text_visible", "value": "不存在的话"}], obs2)
    assert r7.status == "FAIL" and fake.calls == 1  # same screenshot hash -> OCR result reused


def test_all_any_and_unknown_types():
    eng, _ = _engine()
    obs = make_obs(title="结果页", texts=["完成"])
    assert eng.eval_checks([{"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}, {"type": "text_visible", "value": "完成"}]}], obs).status == "PASS"
    assert eng.eval_checks([{"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}, {"type": "text_visible", "value": "缺失"}]}], obs).status == "FAIL"
    assert eng.eval_checks([{"type": "any", "checks": [{"type": "window_title_contains", "value": "首页"}, {"type": "window_title_contains", "value": "结果"}]}], obs).status == "PASS"
    assert eng.eval_checks([{"type": "window_title_contains", "value": "结果"}, {"type": "weird_type", "value": "x"}], obs).status == "UNKNOWN"
    assert eng.eval_checks([], obs).status == "UNKNOWN"


def test_rule_done_and_ocr_cache_by_screenshot_hash():
    eng, fake = _engine(["我到了"])
    plan = Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "我到了"}]})
    obs = make_obs(title="聊天", phash="ph1", texts=["你好"], screenshot=make_image(rects=[(10, 10, 120, 190)]))
    assert eng.rule_done(plan, obs) is True
    assert eng.rule_done(plan, obs) is True
    assert fake.calls == 1  # same screenshot content -> OCR result reused
    obs2 = make_obs(title="聊天", phash="ph2", texts=["你好"], screenshot=make_image(rects=[(200, 50, 380, 120)]))
    assert eng.rule_done(plan, obs2) is True
    assert fake.calls == 2
    assert eng.rule_done(Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={}), obs) is False
    bad = Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "没出现"}]})
    assert eng.rule_done(bad, obs) is False


# ----------------------------------------------------------------- verify_action
def test_verify_open_app():
    eng, _ = _engine()
    step = PlanStep(1, "打开微信", action_hint="open_app", app_target="微信")
    action = ActionResult(type="open_app", text="微信", result="ok")
    assert eng.verify_action(step, None, None, make_obs(bundle="com.tencent.xinWeChat", app="WeChat"), action).status == "PASS"
    r = eng.verify_action(step, None, None, make_obs(bundle="com.apple.finder", app="Finder"), action)
    assert r.status == "UNKNOWN" and "尚未到前台" in r.reason


def test_verify_type_text_pass_fail_unknown():
    eng, _ = _engine()
    step = PlanStep(1, "输入文字", need_text=True)
    action = ActionResult(type="type_text", text="我到了", result="ok")
    field_ok = node_ax(1, "AXTextField", "", (10, 10, 200, 30), [], value="我到了")
    field_other = node_ax(1, "AXTextField", "", (10, 10, 200, 30), [], value="你走吧")
    r1 = eng.verify_action(step, None, None, make_obs(nodes=[field_ok]), action, typed_text="我到了")
    assert r1.status == "PASS" and r1.rule == "type_text_axvalue"
    r2 = eng.verify_action(step, None, None, make_obs(nodes=[field_other]), action, typed_text="我到了")
    assert r2.status == "FAIL"
    r3 = eng.verify_action(step, None, None, make_obs(nodes=[node_ax(0, "AXApplication", bbox=None)]), action, typed_text="我到了")
    assert r3.status == "UNKNOWN"


def test_verify_send_text_visible_via_ax_and_lazy_ocr():
    eng, fake = _engine(["我到了"])
    step = PlanStep(1, "输入并发送消息", need_text=True, action_hint="type_and_send")
    action = ActionResult(type="press_key", text="return", result="ok")
    r1 = eng.verify_action(step, None, None, make_obs(nodes=[node_ax(1, "AXWindow", title="与张三的聊天", bbox=None), node_ax(2, "AXStaticText", "我到了", (10, 100, 100, 20))]), action, typed_text="我到了", sent=True)
    assert r1.status == "PASS" and r1.rule == "send_text_visible"
    r2 = eng.verify_action(step, None, None, make_obs(title="与张三的聊天", texts=["你好"], phash="p2"), action, typed_text="我到了", sent=True)
    assert r2.status == "PASS" and r2.evidence[-1]["type"] == "text_visible" and r2.evidence[-1]["source"] == "ocr"
    # text still sits in the input box -> not a pass
    still = node_ax(1, "AXTextField", "", (10, 10, 200, 30), [], value="我到了")
    r3 = eng.verify_action(step, None, None, make_obs(nodes=[still], phash="p3"), action, typed_text="我到了", sent=True)
    assert r3.status == "UNKNOWN" and "仍在输入框中" in r3.reason


def test_verify_explicit_expect_overrides_heuristics():
    eng, _ = _engine()
    step = PlanStep(1, "点击搜索", expect={"type": "window_title_contains", "value": "结果"})
    action = ActionResult(type="click", result="ok")
    before = make_obs(title="首页")
    after_ok = make_obs(title="结果页", phase="after")
    after_bad = make_obs(title="首页", phase="after")
    assert eng.verify_action(step, None, before, after_ok, action).status == "PASS"
    r = eng.verify_action(step, None, before, after_bad, action)
    assert r.status == "FAIL" and r.rule == "expect"


def test_verify_click_implicit_evidence():
    eng, _ = _engine()
    step = PlanStep(1, "点击搜索")
    action = ActionResult(type="click", result="ok")
    cand = make_candidate("ax_1", "搜索")
    # window title changed -> PASS
    r1 = eng.verify_action(step, None, make_obs(title="首页"), make_obs(title="搜索页", phase="after"), action, cand)
    assert r1.status == "PASS" and r1.evidence[0]["type"] == "window_title_changed"
    # app changed -> PASS
    r2 = eng.verify_action(step, None, make_obs(bundle="com.apple.finder", app="Finder"), make_obs(bundle="com.tencent.xinWeChat", app="WeChat", title="微信"), action, cand)
    assert r2.status == "PASS" and r2.evidence[0]["type"] == "app_changed"
    # same title, pixel changed inside candidate region -> PASS
    before = make_obs(title="首页", screenshot=make_image())
    after = make_obs(title="首页", screenshot=make_image(rects=[(20, 30, 100, 90)]), phase="after")
    r3 = eng.verify_action(step, None, before, after, action, cand)
    assert r3.status == "PASS" and r3.evidence[0]["type"] == "pixel_diff"
    # identical screenshots, same title -> UNKNOWN
    same = make_obs(title="首页", screenshot=make_image(), phase="after")
    r4 = eng.verify_action(step, None, before, same, action, cand)
    assert r4.status == "UNKNOWN" and r4.rule == "state_changed"
    # no after observation -> UNKNOWN
    r5 = eng.verify_action(step, None, before, None, action, cand)
    assert r5.status == "UNKNOWN"


def test_lazy_ocr_cache_does_not_collide_on_same_phash_different_screens():
    """Regression: two different menus shared the same 64-bit aHash; text_visible must run OCR on the new
    screenshot instead of reusing OCR text of the earlier screen."""
    from PIL import Image, ImageDraw
    from mcuaagent.verify.rules import image_digest

    def mk(rects):
        im = Image.new("RGB", (400, 200), (240, 240, 240))
        d = ImageDraw.Draw(im)
        for r in rects:
            d.rectangle(r, fill=(20, 20, 20))
        return im

    img_a = mk([(10, 10, 120, 190)])
    img_b = mk([(10, 10, 120, 190), (200, 150, 205, 155)])
    assert a_hash_hex(img_a) == a_hash_hex(img_b) and image_digest(img_a) != image_digest(img_b)

    class SeqOCR:
        def __init__(self):
            self.calls = 0

        def recognize(self, image):
            self.calls += 1
            text = "撤销" if self.calls == 1 else "退出 Safari浏览器"
            return [OCRItem(text=text, confidence=0.9, bbox_norm=(10, 10, 100, 15))]

    cfg = make_cfg()
    cfg.set("ocr.enabled", True)
    fake = SeqOCR()
    eng = RuleEngine(cfg, ocr_reader=fake)
    plan_old = Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "撤销"}]})
    plan_new = Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "退出 Safari浏览器"}]})
    obs_a = make_obs(screenshot=img_a, phash="f8f8f8f8f8f8f8f8", ocr_used=False)
    obs_b = make_obs(screenshot=img_b, phash="f8f8f8f8f8f8f8f8", ocr_used=False)
    assert eng.rule_done(plan_old, obs_a) is True
    assert eng.rule_done(plan_old, obs_a) is True and fake.calls == 1  # identical screenshot -> reuse
    assert eng.rule_done(plan_new, obs_b) is True
    assert fake.calls == 2
