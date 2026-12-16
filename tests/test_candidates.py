import random

from helpers import make_candidate, make_cfg, make_image, make_obs, node_ax

from mcuaagent.candidates import coords
from mcuaagent.candidates.builder import CandidateBuilder, build_criteria, is_interactive_node, shift_candidates
from mcuaagent.candidates.marks import SOURCE_COLORS, render_marks
from mcuaagent.models import AXTree, Rect


def _rich_obs(ocr: bool = False, extra_ocr: int = 0):
    ocr_nodes = [
        node_ax(0, "AXOCRText", "搜索", (200, 100, 80, 30), source="ocr", confidence=0.9),
        node_ax(1, "AXOCRText", "孤独文本", (100, 420, 100, 20), source="ocr", confidence=0.8),
    ] + [node_ax(10 + i, "AXOCRText", f"额外{i}", (100 + (i % 5) * 120, 460 + (i // 5) * 40, 80, 20), source="ocr") for i in range(extra_ocr)]
    nodes = [
        node_ax(0, "AXApplication", bbox=None),
        node_ax(1, "AXWindow", title="首页", bbox=None),
        node_ax(2, "AXButton", "搜索", (200, 100, 80, 30), ["AXPress"], ref="ref-search"),
        node_ax(3, "AXButton", "搜索", (202, 101, 80, 30), ["AXPress"], ref="ref-search-dup"),
        node_ax(4, "AXTextField", "", (500, 200, 300, 40), [], description="", role_description="文本框"),
        node_ax(5, "AXButton", "禁用", (600, 300, 80, 30), ["AXPress"], enabled=False),
        node_ax(6, "AXButton", "太小", (10, 10, 5, 5), ["AXPress"]),
        node_ax(7, "AXStaticText", "欢迎", (200, 400, 100, 20), []),
        node_ax(8, "AXImage", "图标", (600, 100, 30, 30), ["AXPress"]),
        node_ax(9, "AXButton", "外面", (5000, 5000, 80, 30), ["AXPress"]),
        node_ax(10, "AXRow", "行1", (300, 400, 300, 40), ["AXPress"]),
    ]
    return make_obs(title="首页", bounds=(100, 50, 1000, 500), nodes=nodes, ocr_nodes=ocr_nodes if ocr else [], ocr_used=ocr)


def test_is_interactive_node():
    assert is_interactive_node(node_ax(0, "AXButton", "a", (0, 0, 20, 20), ["AXPress"]))
    assert not is_interactive_node(node_ax(0, "AXButton", "a", (0, 0, 20, 20), ["AXPress"], enabled=False))
    assert not is_interactive_node(node_ax(0, "AXStaticText", "t", (0, 0, 20, 20), []))
    assert is_interactive_node(node_ax(0, "AXStaticText", "t", (0, 0, 20, 20), ["AXPress"]))
    # web static text/group with only ShowMenu/ScrollToVisible is NOT a clickable candidate
    assert not is_interactive_node(node_ax(0, "AXStaticText", "A：正确", (0, 0, 20, 20), ["AXShowMenu", "AXScrollToVisible"]))
    assert not is_interactive_node(node_ax(0, "AXGroup", "组", (0, 0, 20, 20), ["AXShowMenu", "AXScrollToVisible"]))
    assert is_interactive_node(node_ax(0, "AXLink", "下一题", (0, 0, 20, 20), ["AXPress", "AXShowMenu"]))
    assert is_interactive_node(node_ax(0, "DOMElement", "b", (0, 0, 20, 20), ["DOMClick"], source="dom"))


def test_build_filters_dedupes_and_ranks():
    cfg = make_cfg()
    obs = _rich_obs(ocr=False)
    cands = CandidateBuilder(cfg).build(obs, "点击搜索")
    texts = [c.text for c in cands]
    assert texts[0] == "搜索"
    assert texts.count("搜索") == 1  # duplicate AX button merged
    assert "禁用" not in texts and "太小" not in texts and "欢迎" not in texts and "外面" not in texts
    assert "文本框" in texts  # empty AXTextField falls back to role_description
    assert "图标" in texts and "行1" in texts
    assert len(cands) == 4
    assert [c.rank for c in cands] == [1, 2, 3, 4]
    assert [c.id for c in cands] == [f"ax_{i}" for i in range(1, 5)]
    first = cands[0]
    assert first.ax_ref == "ref-search"
    # window bounds (100,50,1000,500): rect (200,100,80,30) -> norm ((100)*1000/1000=100, (50)*1000/500=100, 80, 60)
    assert first.bbox_norm == (100.0, 100.0, 80.0, 60.0)
    assert abs(first.point_norm[0] - 140.0) < 1e-6 and abs(first.point_norm[1] - 130.0) < 1e-6
    assert first.fingerprint.startswith("ax|100|AXButton|搜索|")  # source|pid|role|text|bbox
    assert first.pid == 100 and first.window_id == 1


def test_ocr_fallback_merges_duplicate_and_keeps_unique():
    cfg = make_cfg()
    obs = _rich_obs(ocr=True)
    cands = CandidateBuilder(cfg).build(obs, "点击搜索")
    texts = [c.text for c in cands]
    assert texts[0] == "搜索"
    assert texts.count("搜索") == 1
    assert "孤独文本" in texts
    ax_search = next(c for c in cands if c.text == "搜索")
    assert "ocr" in ax_search.merged_from
    # OCR candidate has no AX ref
    lonely = next(c for c in cands if c.text == "孤独文本")
    assert lonely.source == "ocr" and lonely.ax_ref is None


def test_caps_20_default_and_30_for_ocr_only():
    cfg = make_cfg()
    buttons = [node_ax(i, "AXButton", f"按钮{i}", (20 + (i % 8) * 110, 20 + (i // 8) * 60, 80, 30), ["AXPress"]) for i in range(25)]
    obs = make_obs(nodes=buttons)
    cands = CandidateBuilder(cfg).build(obs, "")
    assert len(cands) == 20
    assert [c.rank for c in cands] == list(range(1, 21))
    assert len({c.id for c in cands}) == 20

    ocr_nodes = [node_ax(i, "AXOCRText", f"词{i}", (20 + (i % 6) * 140, 20 + (i // 6) * 60, 90, 25), source="ocr") for i in range(36)]
    obs2 = make_obs(nodes=[node_ax(0, "AXApplication", bbox=None)], ocr_nodes=ocr_nodes, ocr_used=True)
    cands2 = CandidateBuilder(cfg).build(obs2, "")
    assert len(cands2) == 30
    assert all(c.id.startswith("ocr_") for c in cands2)
    assert [c.rank for c in cands2] == list(range(1, 31))


def test_dom_and_ax_dedupe_prefers_ax():
    cfg = make_cfg()
    ax_btn = node_ax(2, "AXButton", "登录", (100, 100, 100, 40), ["AXPress"], ref="r")
    dom_btn = node_ax(0, "DOMElement", "登录", (101, 101, 100, 40), ["DOMClick"], source="dom")
    obs = make_obs(nodes=[ax_btn], dom_nodes=[dom_btn])
    cands = CandidateBuilder(cfg).build(obs, "登录")
    login = [c for c in cands if c.text == "登录"]
    assert len(login) == 1
    assert login[0].source == "ax" and login[0].ax_ref == "r"
    assert "dom" in login[0].merged_from


def test_criteria_contains_none_and_all_ids():
    cands = CandidateBuilder(make_cfg()).build(_rich_obs(), "点击搜索")
    criteria = build_criteria(cands, rng=random.Random(1), shuffle=True)
    assert set(criteria.keys()) == {c.id for c in cands} | {"none"}
    assert criteria["none"] == "以上都不是"
    for c in cands:
        entry = criteria[c.id]
        assert entry["text"] == c.text
        assert entry["region"]["image"] == 0
        assert entry["region"]["point"] == [round(c.point_norm[0], 1), round(c.point_norm[1], 1)]


def test_shift_candidates_changes_ids_but_preserves_fingerprints():
    cands = CandidateBuilder(make_cfg()).build(_rich_obs(), "点击搜索")
    shifted, mapping = shift_candidates(cands, rng=random.Random(2), k=1)
    assert len(shifted) == len(cands) > 1
    # the second layout must really differ from the first (otherwise dual-question is meaningless)
    assert [c.fingerprint for c in shifted] != [c.fingerprint for c in cands]
    assert set(mapping.values()) == {c.fingerprint for c in cands}
    assert all(c.merged_from == [] for c in cands)
    for c in shifted:
        assert c.id == f"{c.source}_{c.rank}"
        assert mapping[c.id] == c.fingerprint
    # originals untouched
    assert [c.id for c in cands] == [f"ax_{i}" for i in range(1, len(cands) + 1)]


def test_render_marks_draws_badges_at_centers():
    img = make_image(size=(600, 400))
    cands = [
        make_candidate("ax_1", "搜索", point_norm=(200, 200), source="ax"),
        make_candidate("dom_2", "发送", point_norm=(800, 700), source="dom"),
    ]
    marked = render_marks(img, cands)
    assert marked.size == img.size
    assert img.tobytes() == make_image(size=(600, 400)).tobytes()  # original not mutated
    # pixel at center of first badge area should be colored or white halo, no longer background
    cx, cy = int(200 / 1000 * 600), int(200 / 1000 * 400)
    colors = {marked.getpixel((cx + dx, cy + dy)) for dx in (-2, 0, 2) for dy in (-2, 0, 2)}
    assert any(c in colors for c in SOURCE_COLORS.values()) or (255, 255, 255) in colors
    assert marked.tobytes() != img.tobytes()
    # empty candidates: returns an identical copy
    same = render_marks(img, [])
    assert same.tobytes() == img.tobytes()
