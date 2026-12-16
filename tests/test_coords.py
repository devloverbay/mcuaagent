from mcuaagent.candidates import coords
from mcuaagent.models import Rect


def test_pt_norm_roundtrip():
    win = Rect(100, 50, 1000, 500)
    xn, yn = coords.pt_to_norm(600, 300, win)
    assert xn == 500 and yn == 500
    x, y = coords.norm_to_pt(xn, yn, win)
    assert abs(x - 600) < 1e-9 and abs(y - 300) < 1e-9


def test_norm_clamped_to_window():
    win = Rect(0, 0, 1000, 1000)
    assert coords.pt_to_norm(-50, 2000, win) == (0.0, 1000.0)


def test_zero_window_does_not_divide_by_zero():
    assert coords.pt_to_norm(10, 10, Rect(0, 0, 0, 0)) == (0.0, 0.0)
    assert coords.rect_to_norm(Rect(1, 1, 5, 5), Rect(0, 0, 0, 0)) == (0.0, 0.0, 0.0, 0.0)


def test_rect_to_norm_clips_to_window():
    win = Rect(100, 100, 1000, 500)
    # rect extends past the right and bottom edges
    x, y, w, h = coords.rect_to_norm(Rect(1000, 500, 400, 400), win)
    assert abs(x - 900) < 1e-9
    assert abs(y - 800) < 1e-9
    assert abs(x + w - 1000) < 1e-9
    assert abs(y + h - 1000) < 1e-9


def test_center_point_uses_clipped_center():
    win = Rect(0, 0, 1000, 1000)
    # half of the rect is outside on the left; clipped part is (0,100)-(50,140), center (25,120)
    xn, yn = coords.center_point_norm(Rect(-50, 100, 100, 40), win)
    assert abs(xn - 25) < 1e-9 and abs(yn - 120) < 1e-9


def test_iou():
    a = (0, 0, 100, 100)
    assert coords.norm_iou(a, a) == 1.0
    assert coords.norm_iou(a, (200, 200, 50, 50)) == 0.0
    assert abs(coords.norm_iou(a, (50, 0, 100, 100)) - (50 * 100) / (15000)) < 1e-9
