"""TCC permission checks (Accessibility / Screen Recording / Automation) & onboarding."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Optional

from ..models import ObservationError, Rect

SETTINGS_URLS = {
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "automation": "x-apple.systempreferences:com.apple.preference.security?Privacy_Automation",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}

PERMISSION_LABELS = {
    "accessibility": "辅助功能（Accessibility）",
    "screen_recording": "屏幕录制（Screen Recording）",
    "automation": "自动化（Automation，按目标 app 弹窗）",
    "input_monitoring": "输入监控（Input Monitoring，默认不需要）",
}


@dataclass
class PermissionStatus:
    key: str
    label: str
    granted: bool
    required: bool = True
    detail: str = ""
    settings_url: str = ""


class PermissionManager:
    def accessibility(self) -> tuple[bool, str]:
        try:
            from ..mac.ax_tree import is_trusted

            ok = is_trusted()
            return bool(ok), "" if ok else "未授权：无法读取 AX 树 / AXPress / CGEvent"
        except Exception as e:
            return False, f"检测失败: {e}"

    def screen_recording(self) -> tuple[bool, str]:
        try:
            import Quartz

            ok = bool(Quartz.CGPreflightScreenCaptureAccess())
            return ok, "" if ok else "未授权：无法按窗口截图"
        except Exception as e:
            return False, f"检测失败: {e}"

    def test_capture(self) -> tuple[bool, str]:
        """Try to capture the frontmost normal window and check that the image is not blank."""
        try:
            from PIL import ImageStat

            from ..mac import capture, windows

            fa = windows.frontmost_app()
            win = windows.pick_main_window(fa["pid"]) if fa["pid"] else None
            if win is None:
                return True, "当前前台应用没有普通窗口，跳过试捕获"
            img = capture.capture_pil(win.window_id, timeout_s=5.0)
            stat = ImageStat.Stat(img.convert("L"))
            mean, stddev = stat.mean[0], stat.stddev[0]
            if mean < 3 or stddev < 1.0:
                return False, f"试捕获图像异常（mean={mean:.1f}, stddev={stddev:.2f}），可能未授权或窗口受保护"
            return True, f"试捕获成功：window={win.window_id} {img.size[0]}×{img.size[1]}px"
        except ObservationError as e:
            return False, str(e)
        except Exception as e:
            return False, f"试捕获异常: {e}"

    def check_automation(self, target: str = "System Events", timeout_s: float = 4.0) -> tuple[str, str]:
        """Best-effort check. May trigger a system prompt on first use; returns granted/denied/unknown."""
        try:
            script = f'tell application "{target}" to return name of first process'
            proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode == 0:
                return "granted", proc.stdout.strip()[:80]
            err = (proc.stderr or "").strip()
            if "-1743" in err or "not authorized" in err.lower() or "不允许" in err:
                return "denied", "未授权（错误 -1743）"
            return "unknown", err[:160]
        except subprocess.TimeoutExpired:
            return "unknown", "检测超时（可能正在等待系统弹窗）"
        except Exception as e:
            return "unknown", f"检测异常: {e}"

    def check_all(self, include_capture_test: bool = True, check_automation: bool = False) -> list[PermissionStatus]:
        out: list[PermissionStatus] = []
        ok, detail = self.accessibility()
        out.append(PermissionStatus("accessibility", PERMISSION_LABELS["accessibility"], ok, True, detail, SETTINGS_URLS["accessibility"]))
        ok, detail = self.screen_recording()
        if ok and include_capture_test:
            cap_ok, cap_detail = self.test_capture()
            ok = cap_ok
            detail = cap_detail if not cap_ok else f"{cap_detail}"
        out.append(PermissionStatus("screen_recording", PERMISSION_LABELS["screen_recording"], ok, True, detail, SETTINGS_URLS["screen_recording"]))
        if check_automation:
            state, detail = self.check_automation()
            out.append(PermissionStatus("automation", PERMISSION_LABELS["automation"], state == "granted", False, f"{state} {detail}".strip(), SETTINGS_URLS["automation"]))
        else:
            out.append(PermissionStatus("automation", PERMISSION_LABELS["automation"], True, False, "按需：首次使用菜单 / 系统事件时弹窗（可用 --check-automation 检测）", SETTINGS_URLS["automation"]))
        return out

    def open_settings(self, key: str) -> bool:
        url = SETTINGS_URLS.get(key)
        if not url:
            return False
        try:
            subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            return False

    @staticmethod
    def all_required_granted(statuses: list[PermissionStatus]) -> bool:
        return all(s.granted for s in statuses if s.required)


def format_permission_report(statuses: list[PermissionStatus]) -> str:
    lines = []
    for s in statuses:
        mark = "✓" if s.granted else ("✗" if s.required else "·")
        lines.append(f"  {mark} {s.label}：{'已授权' if s.granted else '未授权'}{(' — ' + s.detail) if s.detail else ''}")
    return "\n".join(lines)
