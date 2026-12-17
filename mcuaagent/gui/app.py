"""MCUAAgent menu bar GUI (PyObjC / AppKit).

Run with:
    mcuaagent gui                # or: .venv/bin/python -m mcuaagent.gui
    mcuaagent-gui

A status bar item (NSStatusItem) + one fixed-size window:
- task input, 开始 / 停止 (emergency stop), Dry-run checkbox
- quick actions: 观察当前窗口 / 权限检查 / 2B 探针 / 打开 runs / 打开配置 / 清空日志 / 刷新状态 / 打开最近 trace
- live step log (NSTextView) and the latest marks / observation screenshot preview (NSImageView)
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import AppKit
import objc
from PyObjCTools import AppHelper

from .. import __version__
from ..config import PROJECT_ROOT
from .controller import AgentController
from .orb import CallHud

W, H = 940, 760
MAX_LOG_CHARS = 400_000


def _rect(x, y, w, h):
    return AppKit.NSMakeRect(float(x), float(y), float(w), float(h))


class MCUAAgentAppDelegate(AppKit.NSObject):
    def init(self):
        self = objc.super(MCUAAgentAppDelegate, self).init()
        if self is None:
            return None
        self.config_path: Optional[str] = None
        self.runs_dir: Optional[str] = None
        self.controller: Optional[AgentController] = None
        self.window = None
        self.status_item = None
        self._status_img_cache: dict = {}
        self._log_text = ""
        self._state = "idle"
        self._last_state = "idle"
        self._last_info = {}
        self._last_status_text = "空闲"
        self._last_log_line = ""
        self._last_bubble_text = ""
        self._run_kind = "speaking"
        self._call_mode = False
        self._hud_suspended = False
        self._hidden_by_agent = False
        self.call_hud = None
        self._ctrl_display_id = 0   # CGDirectDisplayID the agent controls (obs.display)
        self._gui_display_id = 0    # CGDirectDisplayID where the MCUAAgent window lives (gui.display)
        self._hide_on_same = True
        self._capture_hud = False   # gui.capture_hud: include floating HUD in system screen recordings
        # widgets
        self.task_field = None
        self.start_btn = None
        self.stop_btn = None
        self.dry_checkbox = None
        self.log_view = None
        self.preview_view = None
        self.caption_label = None
        self.status_label = None
        self.badge_label = None
        self.trace_label = None
        self.last_trace_btn = None
        return self

    # ================================================================ lifecycle
    def applicationDidFinishLaunching_(self, notification):
        try:
            self.finish_launch()
        except Exception:
            import traceback

            tb = traceback.format_exc()
            try:
                print(tb, file=sys.stderr, flush=True)
            except Exception:
                pass
            raise

    def resolve_displays(self):
        """Resolve controlled display (obs.display) and the display for the MCUAAgent window (gui.display)."""
        try:
            from ..config import load_config
            from ..mac import windows as mac_windows

            cfg = load_config(self.config_path)
            ctrl_idx = max(1, int(cfg.get("obs.display", 1) or 1))
            self._ctrl_display_id = int(mac_windows.display_id(ctrl_idx))
            disps = mac_windows.active_displays()
            gui = mac_windows.choose_gui_display(disps, self._ctrl_display_id, cfg.get("gui.display", "other"))
            self._gui_display_id = int(gui["id"]) if gui else self._ctrl_display_id
            self._hide_on_same = bool(cfg.get("gui.hide_on_same_display", True))
            self._capture_hud = bool(cfg.get("gui.capture_hud", False))
        except Exception:
            self._ctrl_display_id = 0
            self._gui_display_id = 0
            self._hide_on_same = True
            self._capture_hud = False

    def finish_launch(self):
        self.resolve_displays()
        self.controller = AgentController(
            on_log=self.threadsafe_log,
            on_state=self.threadsafe_state,
            on_preview=self.threadsafe_preview,
            on_badge=self.threadsafe_badge,
            config_path=self.config_path,
            runs_dir=self.runs_dir,
        )
        self.call_hud = CallHud.alloc().initWithOnSend_(self._call_send)
        self.call_hud.setOnOrbClick_(self._call_orb_clicked)
        self.call_hud.setCaptureHud_(self._capture_hud)
        try:
            from ..mac import input as mac_input
            mac_input.set_synthetic_click_shield(self._hud_click_shield)
        except Exception:
            pass
        self.ui_build_main_menu()
        self.ui_build_status_item()
        self.ui_build_window()
        self.ui_apply_state("idle", {})
        # 启动时只驻留菜单栏；主面板仅在菜单栏「显示面板」时弹出
        self._log_display_setup()
        self.controller.refresh_status()

    def applicationShouldTerminateAfterLastWindowClosed_(self, app):
        return False  # closing the window only hides it; keep living in the menu bar

    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, has_visible):
        self.show_main_window()
        return True

    def windowShouldClose_(self, sender):
        self.window.orderOut_(None)
        if self._hud_suspended:
            self._hud_suspended = False
            self._restore_call_hud()
        return False

    # ================================================================ thread-safe callbacks
    def threadsafe_log(self, text: str):
        AppHelper.callAfter(self.ui_append_log, text)

    def threadsafe_state(self, state: str, info: dict):
        AppHelper.callAfter(self.ui_apply_state, state, info or {})

    def threadsafe_preview(self, caption: str, png: bytes):
        AppHelper.callAfter(self.ui_apply_preview, caption, png)

    def threadsafe_badge(self, text: str):
        AppHelper.callAfter(self.ui_apply_badge, text)

    # ================================================================ main thread UI updates
    def ui_append_log(self, text: str):
        if not text:
            return
        self._log_text += text + "\n"
        if len(self._log_text) > MAX_LOG_CHARS:
            self._log_text = self._log_text[-MAX_LOG_CHARS // 2:]
        tv = self.log_view
        if tv is not None:
            tv.setString_(self._log_text)
            tv.scrollRangeToVisible_(AppKit.NSMakeRange(len(self._log_text), 0))
        line = text.strip()
        if line:
            self._last_log_line = line
            if self._state == "running":
                kind = self._run_kind or "speaking"
                if any(k in line for k in ("[执行 API]", "[action]", "[text]", "[wait]", "[draw]")):
                    new_kind = "speaking"
                elif any(k in line for k in ("[predictor]", "[plan", "[spec]", "[obs]", "[hint", "[direct]")):
                    new_kind = "thinking"
                else:
                    new_kind = kind
                if new_kind != kind:
                    self._run_kind = new_kind
                    if self.call_hud is not None and self.call_hud.isVisible():
                        self.call_hud.set_kind(new_kind)

    def ui_apply_preview(self, caption: str, png: bytes):
        try:
            data = AppKit.NSData.dataWithBytes_length_(png, len(png))
            img = AppKit.NSImage.alloc().initWithData_(data)
        except Exception:
            img = None
        if img is not None and self.preview_view is not None:
            self.preview_view.setImage_(img)
        if self.caption_label is not None:
            self.caption_label.setStringValue_(caption or "")

    def ui_apply_badge(self, text: str):
        if self.badge_label is not None:
            self.badge_label.setStringValue_(text or "")

    def ui_symbol_image(self, name: str):
        img = self._status_img_cache.get(name)
        if img is None:
            img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(name, None)
            if img is None:
                img = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_("eye", None)
            if img is not None:
                img.setTemplate_(True)
            self._status_img_cache[name] = img
        return img

    def ui_set_icon(self, name: str, tooltip: str):
        item = self.status_item
        if item is None:
            return
        btn = item.button()
        img = self.ui_symbol_image(name)
        if img is not None:
            btn.setImage_(img)
        btn.setToolTip_(f"MCUAAgent · {tooltip}")

    @staticmethod
    def _result_bubble_message(state: str, info: dict, text: str, result: dict) -> str:
        """AI response bubble text: only the final assistant/task result message, never raw logs."""
        reason = str(result.get("reason") or "").strip()
        detail = str(result.get("detail") or "").strip()
        if reason.startswith("task_complete:"):
            reason = reason[len("task_complete:"):].strip()
        if state == "SUCCESS":
            msg = reason or detail or "任务已完成"
            if msg.lower() == "done_rule satisfied on post-action screenshot":
                msg = "任务完成（本地 done_rule 校验）"
            return msg[:220]
        if state == "NEEDS_INPUT":
            q = str(result.get("clarification_question") or result.get("reason") or info.get("question") or "").strip()
            opts = result.get("clarification_options") or info.get("options") or []
            try:
                from ..runtime.failure_explain import format_clarification
                return format_clarification(q, opts)[:300]
            except Exception:
                return (q or "请补充更具体的任务信息")[:300]
        if state == "FAILED":
            exp = str(result.get("failure_explanation") or "").strip()
            if exp:
                return exp[:280]
            msg = reason or detail or "任务失败"
            return msg[:220]
        if state == "PAUSED":
            exp = str(result.get("failure_explanation") or "").strip()
            if exp:
                return exp[:280]
            return (reason or detail or "任务已暂停")[:220]
        if state == "ABORTED":
            return "已停止当前任务"
        if state == "ERROR":
            return ("运行异常：" + str(info.get("error", ""))[:180]).strip()
        if state == "DRY_DONE":
            return "dry-run 完成（未执行任何动作）"
        return ""

    def ui_apply_state(self, state: str, info: dict):
        state = state or "idle"
        info = info or {}
        result = info.get("result") or {}
        color = AppKit.NSColor.labelColor()
        icon = "eye"
        if state == "running":
            text = "● 运行中" + ("（dry-run）" if info.get("dry_run") else "") + f"… {str(info.get('task', ''))[:24]}"
            color = AppKit.NSColor.systemOrangeColor()
            icon = "hourglass"
        elif state == "SUCCESS":
            if result.get("done_source") == "direct_answer":
                text = f"已回答 · {int(result.get('elapsed_ms', 0)) / 1000.0:.1f}s"
            else:
                text = f"● 成功 · 步数 {result.get('steps_used', '?')} · {int(result.get('elapsed_ms', 0)) / 1000.0:.1f}s"
                if result.get("done_source"):
                    text += f"（{result.get('done_source')}）"
            color = AppKit.NSColor.systemGreenColor()
            icon = "checkmark.circle"
        elif state == "DRY_DONE":
            text = "● dry-run 完成（未执行任何动作）"
            color = AppKit.NSColor.systemGreenColor()
            icon = "checkmark.circle"
        elif state == "FAILED":
            text = "● 失败" + (f" · 归因 {result.get('attribution')}" if result.get("attribution") else "") + f" · 步数 {result.get('steps_used', '?')}"
            color = AppKit.NSColor.systemRedColor()
            icon = "xmark.circle"
        elif state == "NEEDS_INPUT":
            text = "● 需要补充信息"
            color = AppKit.NSColor.systemYellowColor()
            icon = "questionmark.circle"
        elif state == "PAUSED":
            text = "● 已暂停（2B 不可用 / 熔断 / 权限）"
            color = AppKit.NSColor.systemYellowColor()
            icon = "pause.circle"
        elif state == "ABORTED":
            text = "● 已停止（用户）"
            color = AppKit.NSColor.systemGrayColor()
            icon = "stop.circle"
        elif state == "ERROR":
            text = f"● 异常：{str(info.get('error', ''))[:34]}"
            color = AppKit.NSColor.systemRedColor()
            icon = "xmark.circle"
        else:
            text = "● 空闲"
        self._state = state
        self._last_state = state
        self._last_info = dict(info)
        self._last_status_text = text
        running = state == "running"
        if running:
            self._run_kind = "speaking"
            self._last_bubble_text = ""
            if self._call_mode and self.call_hud is not None and not self._hud_suspended:
                self.call_hud.show_running(task=str(info.get("task", "") or ""), kind=self._run_kind)
        elif state == "NEEDS_INPUT":
            self._last_bubble_text = self._result_bubble_message(state, info, text, result)
            if self._call_mode and self.call_hud is not None and not self._hud_suspended:
                self.call_hud.show_question(self._last_bubble_text)
        elif state in ("SUCCESS", "FAILED", "PAUSED", "ABORTED", "ERROR", "DRY_DONE"):
            self._last_bubble_text = self._result_bubble_message(state, info, text, result)
            if self._call_mode and self.call_hud is not None and self.call_hud.isVisible() and not self._hud_suspended:
                self.call_hud.set_done(state, text, self._last_bubble_text)
        if self.status_label is not None:
            self.status_label.setStringValue_(text)
            self.status_label.setTextColor_(color)
        if self.start_btn is not None:
            self.start_btn.setEnabled_(not running)
        if self.stop_btn is not None:
            self.stop_btn.setEnabled_(running)
        self.ui_set_icon(icon, text)
        if self.controller is not None and self.controller.last_trace_dir:
            self.trace_label.setStringValue_(f"trace：{self.controller.last_trace_dir}")
            self.last_trace_btn.setEnabled_(True)
        if state in ("SUCCESS", "FAILED", "PAUSED", "ABORTED", "ERROR", "DRY_DONE", "NEEDS_INPUT") and self._hidden_by_agent:
            # The window was hidden before the run (to keep the desktop unobstructed): bring it back for review.
            self._restore_window_after_run()

    # ================================================================ builders
    def ui_build_main_menu(self):
        """Minimal main menu so Cmd+C/V/A work in the task field even as an accessory app."""
        main_menu = AppKit.NSMenu.alloc().init()
        app_item = AppKit.NSMenuItem.alloc().init()
        main_menu.addItem_(app_item)
        app_menu = AppKit.NSMenu.alloc().init()
        app_item.setSubmenu_(app_menu)
        app_menu.addItem_(AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("退出 MCUAAgent", "terminate:", "q"))
        edit_item = AppKit.NSMenuItem.alloc().init()
        main_menu.addItem_(edit_item)
        edit_menu = AppKit.NSMenu.alloc().initWithTitle_("编辑")
        edit_item.setSubmenu_(edit_menu)
        for title, sel, key in (("撤销", "undo:", "z"), ("重做", "redo:", "Z"), ("剪切", "cut:", "x"), ("复制", "copy:", "c"), ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a")):
            edit_menu.addItem_(AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, sel, key))
        AppKit.NSApp.setMainMenu_(main_menu)

    def ui_menu_add(self, menu, title, action, key=""):
        item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        item.setTarget_(self)
        menu.addItem_(item)
        return item

    def ui_build_status_item(self):
        bar = AppKit.NSStatusBar.systemStatusBar()
        item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
        button = item.button()
        img = self.ui_symbol_image("eye")
        if img is not None:
            button.setImage_(img)
        else:
            button.setTitle_("MA")
        button.setToolTip_(f"MCUAAgent v{__version__} · 空闲")
        menu = AppKit.NSMenu.alloc().init()
        menu.setAutoenablesItems_(False)
        self.ui_menu_add(menu, "开始任务", "onStartCall:", "")
        self.ui_menu_add(menu, "停止当前任务", "onStop:", "")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self.ui_menu_add(menu, "显示面板", "onShowWindow:", "o")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self.ui_menu_add(menu, "观察屏幕", "onObserve:", "")
        self.ui_menu_add(menu, "权限检查", "onCheckPermissions:", "")
        self.ui_menu_add(menu, "2B 探针", "onProbe:", "")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self.ui_menu_add(menu, "打开 runs 目录", "onOpenRuns:", "")
        self.ui_menu_add(menu, "打开配置文件", "onOpenConfig:", "")
        menu.addItem_(AppKit.NSMenuItem.separatorItem())
        self.ui_menu_add(menu, "退出 MCUAAgent", "onQuit:", "q")
        item.setMenu_(menu)
        self.status_item = item

    def ui_label(self, parent, text, x, y, w, h, *, size=12.0, bold=False, color=None, align=None, truncate=False):
        lbl = AppKit.NSTextField.labelWithString_(text)
        lbl.setFrame_(_rect(x, y, w, h))
        lbl.setFont_(AppKit.NSFont.boldSystemFontOfSize_(size) if bold else AppKit.NSFont.systemFontOfSize_(size))
        if color is not None:
            lbl.setTextColor_(color)
        if align is not None:
            lbl.setAlignment_(align)
        if truncate:
            try:
                lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            except Exception:
                pass
        parent.addSubview_(lbl)
        return lbl

    def ui_button(self, parent, title, x, y, w, h, action, *, key="", size=12.0):
        btn = AppKit.NSButton.buttonWithTitle_target_action_(title, self, action)
        btn.setFrame_(_rect(x, y, w, h))
        btn.setBezelStyle_(AppKit.NSBezelStyleRounded)
        btn.setFont_(AppKit.NSFont.systemFontOfSize_(size))
        if key:
            btn.setKeyEquivalent_(key)
        parent.addSubview_(btn)
        return btn

    def ui_build_window(self):
        style = AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable | AppKit.NSWindowStyleMaskMiniaturizable
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            _rect(0, 0, W, H), style, AppKit.NSBackingStoreBuffered, False
        )
        win.setTitle_(f"MCUAAgent v{__version__} · VLX macOS GUI Agent")
        win.setReleasedWhenClosed_(False)
        try:
            win.setSharingType_(AppKit.NSWindowSharingReadOnly if self._capture_hud
                                else AppKit.NSWindowSharingNone)
        except Exception:
            pass
        win.setDelegate_(self)
        self.ui_place_window(win)
        content = AppKit.NSView.alloc().initWithFrame_(_rect(0, 0, W, H))
        win.setContentView_(content)
        self.window = win

        # ---- row 1: title + run status + service / permission badges
        self.ui_label(content, "MCUAAgent · macOS GUI Agent", 16, 725, 250, 24, size=15.5, bold=True)
        self.status_label = self.ui_label(content, "● 空闲", 264, 727, 324, 20, size=12.5, bold=True, truncate=True)
        self.badge_label = self.ui_label(content, "权限 … · 2B … · LLM …", 590, 728, 334, 20, size=10.0,
                                       color=AppKit.NSColor.secondaryLabelColor(), align=AppKit.NSTextAlignmentRight, truncate=True)

        # ---- row 2: task field + Start / Stop
        field = AppKit.NSTextField.alloc().initWithFrame_(_rect(16, 688, 716, 30))
        field.setFont_(AppKit.NSFont.systemFontOfSize_(14.0))
        field.setPlaceholderString_("输入任务，例如：打开备忘录  /  打开微信，给张三发消息说我到了")
        field.setEditable_(True)
        field.setSelectable_(True)
        field.setBezeled_(True)
        field.setBezelStyle_(AppKit.NSTextFieldSquareBezel)
        field.setDrawsBackground_(True)
        content.addSubview_(field)
        self.task_field = field
        self.start_btn = self.ui_button(content, "开始", 740, 687, 88, 32, "onStart:", key="\r", size=13.0)
        self.stop_btn = self.ui_button(content, "停止", 836, 687, 88, 32, "onStop:", size=13.0)

        # ---- row 3: dry-run checkbox + quick actions
        cb = AppKit.NSButton.checkboxWithTitle_target_action_("Dry-run（只决策，不执行动作）", self, "onDryRun:")
        cb.setFrame_(_rect(16, 656, 276, 22))
        cb.setFont_(AppKit.NSFont.systemFontOfSize_(12.0))
        cb.setState_(0)
        content.addSubview_(cb)
        self.dry_checkbox = cb
        self.ui_button(content, "观察屏幕", 300, 653, 110, 26, "onObserve:")
        self.ui_button(content, "权限检查", 416, 653, 88, 26, "onCheckPermissions:")
        self.ui_button(content, "2B 探针", 510, 653, 84, 26, "onProbe:")
        self.ui_button(content, "打开 runs", 600, 653, 100, 26, "onOpenRuns:")
        self.ui_button(content, "打开配置", 706, 653, 100, 26, "onOpenConfig:")
        self.ui_button(content, "清空日志", 812, 653, 112, 26, "onClearLog:")

        # ---- log view (left)
        log_x, log_y, log_w, log_h = 16, 50, 510, 594
        scroll = AppKit.NSScrollView.alloc().initWithFrame_(_rect(log_x, log_y, log_w, log_h))
        scroll.setBorderType_(AppKit.NSBezelBorder)
        scroll.setHasVerticalScroller_(True)
        scroll.setHasHorizontalScroller_(False)
        scroll.setAutohidesScrollers_(True)
        scroll.setDrawsBackground_(True)
        tv = AppKit.NSTextView.alloc().initWithFrame_(_rect(0, 0, log_w - 16, log_h - 16))
        tv.setEditable_(False)
        tv.setSelectable_(True)
        tv.setRichText_(False)
        tv.setUsesFontPanel_(False)
        monofont = AppKit.NSFont.fontWithName_size_("Menlo", 10.5) or AppKit.NSFont.userFixedPitchFontOfSize_(10.5)
        tv.setFont_(monofont)
        tv.setTextColor_(AppKit.NSColor.labelColor())
        tv.setBackgroundColor_(AppKit.NSColor.textBackgroundColor())
        tv.setDrawsBackground_(True)
        tv.setVerticallyResizable_(True)
        tv.setHorizontallyResizable_(False)
        tv.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        tv.setMinSize_(AppKit.NSMakeSize(0, 0))
        tv.setMaxSize_(AppKit.NSMakeSize(10_000_000, 10_000_000))
        tc = tv.textContainer()
        tc.setContainerSize_(AppKit.NSMakeSize(log_w, 10_000_000))
        tc.setWidthTracksTextView_(True)
        tc.setHeightTracksTextView_(False)
        tv.setTextContainerInset_(AppKit.NSMakeSize(6, 6))
        scroll.setDocumentView_(tv)
        content.addSubview_(scroll)
        self.log_view = tv
        tv.setString_(
            f"MCUAAgent v{__version__} · 就绪。\n"
            "1) 输入任务，点击「开始」（或先勾选 Dry-run 只做观测 + 规划 + 一次 2B 决策）。\n"
            "2) 危险动作 / 发送消息默认被 SafetyGuard 拦截；发送白名单在 .env（MCUAAGENT_ALLOWED_CONTACTS）或配置中设置。\n"
            "3) 整屏模式：右侧预览为整屏截图 + marks 徽章（徽章数字 = 候选排名，与 id 后缀一致，如 ax_3 / dom_3）；候选来自所有可见窗口与 Dock。\n"
            "4) 点「开始」后主窗口会自动隐藏并把焦点还给下层应用（Dry-run 也一样，避免观测到 MCUAAgent 自己 / 遮挡画面），完成后自动重新显示；运行中可从菜单栏图标「停止当前任务」。\n"
        )
        self._log_text = str(tv.string())

        # ---- preview (right)
        px, pw = 542, 382
        pv = AppKit.NSImageView.alloc().initWithFrame_(_rect(px, 356, pw, 288))
        pv.setImageScaling_(AppKit.NSImageScaleProportionallyUpOrDown)
        pv.setImageFrameStyle_(AppKit.NSImageFramePhoto)
        pv.setEditable_(False)
        try:
            pv.setAnimates_(False)
        except Exception:
            pass
        content.addSubview_(pv)
        self.preview_view = pv
        self.caption_label = self.ui_label(content, "（尚无预览：点击「观察当前窗口」或开始任务）", px, 332, pw, 20, size=11.5,
                                         color=AppKit.NSColor.secondaryLabelColor(), truncate=True)
        hint_color = AppKit.NSColor.secondaryLabelColor()
        self.ui_label(content, "预览说明", px, 300, pw, 18, size=11.5, bold=True, color=hint_color)
        self.ui_label(content, "· 整屏截图；徽章数字 = 候选排名；id = 来源_排名（如 ax_3）", px, 280, pw, 18, size=11.0, color=hint_color, truncate=True)
        self.ui_label(content, "· 候选跨所有可见窗口 + Dock；被遮挡窗口不参与，点前复核遮挡", px, 260, pw, 18, size=11.0, color=hint_color, truncate=True)
        self.ui_label(content, "· AXPress 优先，失败再 CGEvent 屏幕坐标点击；中文走剪贴板", px, 240, pw, 18, size=11.0, color=hint_color, truncate=True)
        self.ui_label(content, "· ≤15 步 · 重试 ≤2 · 兜底 ≤3；「停止」在步骤间生效", px, 220, pw, 18, size=11.0, color=hint_color, truncate=True)

        # ---- bottom row: trace path + last trace / refresh
        self.trace_label = self.ui_label(content, "trace：—", 16, 16, 696, 18, size=11.0,
                                       color=AppKit.NSColor.secondaryLabelColor(), truncate=True)
        self.last_trace_btn = self.ui_button(content, "打开最近 trace", 720, 11, 110, 26, "onOpenLastTrace:", size=11.5)
        self.last_trace_btn.setEnabled_(False)
        self.ui_button(content, "刷新状态", 838, 11, 86, 26, "onRefreshStatus:", size=11.5)

    # ================================================================ multi-display helpers
    def ui_place_window(self, win):
        """Center the window on the resolved GUI display (gui.display=other -> the display not being controlled)."""
        try:
            target = int(self._gui_display_id or 0)
            screen = None
            if target:
                for s in AppKit.NSScreen.screens() or []:
                    try:
                        num = int(s.deviceDescription().get("NSScreenNumber", 0) or 0)
                    except Exception:
                        num = 0
                    if num == target:
                        screen = s
                        break
            if screen is None:
                win.center()
                return
            vf = screen.visibleFrame()
            fs = win.frame().size
            x = vf.origin.x + max(0.0, (vf.size.width - fs.width) / 2.0)
            y = vf.origin.y + max(0.0, (vf.size.height - fs.height) / 2.0)
            win.setFrameOrigin_(AppKit.NSMakePoint(x, y))
        except Exception:
            try:
                win.center()
            except Exception:
                pass

    def window_on_controlled_display(self) -> bool:
        """True if the MCUAAgent window is currently on the same display the agent is controlling."""
        try:
            if self.window is None or not self._ctrl_display_id:
                return True
            scr = self.window.screen()
            if scr is None:
                return True
            num = int(scr.deviceDescription().get("NSScreenNumber", 0) or 0)
            return num == int(self._ctrl_display_id)
        except Exception:
            return True

    def _log_display_setup(self):
        try:
            from ..mac import windows as mac_windows

            disps = mac_windows.active_displays()
            ctrl_idx = next((d["index"] for d in disps if d["id"] == self._ctrl_display_id), "?")
            gui_idx = next((d["index"] for d in disps if d["id"] == self._gui_display_id), "?")
            if self._ctrl_display_id and self._gui_display_id and self._ctrl_display_id != self._gui_display_id:
                self.ui_append_log(
                    f"多屏模式：受控屏幕 = 显示器 #{ctrl_idx}，MCUAAgent 主窗口位于显示器 #{gui_idx}（共 {len(disps)} 块屏）；"
                    "运行任务时主窗口保持显示，不会遮挡受控屏幕。"
                )
            else:
                self.ui_append_log(
                    f"单屏模式：受控屏幕与主窗口都在显示器 #{ctrl_idx}；点「开始」后主窗口会自动隐藏，完成后恢复显示。"
                )
        except Exception:
            pass

    # ================================================================ helpers
    def cfg_file_path(self) -> str:
        p = Path(self.config_path) if self.config_path else (PROJECT_ROOT / "configs" / "default.yaml")
        if not p.is_absolute():
            p = Path.cwd() / p
        if not p.is_file():
            p = PROJECT_ROOT / "configs" / "default.yaml"
        return str(p)

    def runs_path(self) -> str:
        try:
            if self.controller is not None:
                return str(self.controller._runs_path())
        except Exception:
            pass
        p = Path.cwd() / "runs"
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    @staticmethod
    def open_path(path: str):
        try:
            subprocess.Popen(["open", str(path)])
        except Exception:
            pass

    def show_main_window(self):
        if self.window is None:
            return
        if self.call_hud is not None and self.call_hud.isVisible():
            self.call_hud.hide()
            self._hud_suspended = True
        if self.controller is not None and self.controller.busy and self._hidden_by_agent:
            # A task is running with the window hidden on purpose: re-opening it would occlude the
            # desktop and make MCUAAgent itself the frontmost app. Beep instead; use "停止当前任务" to abort.
            try:
                AppKit.NSSound.beep()
            except Exception:
                pass
            return
        try:
            AppKit.NSApp.unhide_(None)
        except Exception:
            pass
        AppKit.NSApp.activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)
        if self.task_field is not None:
            self.window.makeFirstResponder_(self.task_field)

    # ================================================================ actions
    def onStart_(self, sender):
        self._call_mode = False
        self._hud_suspended = False
        task = str(self.task_field.stringValue() or "").strip()
        if not task:
            self.ui_append_log("⚠ 请先输入任务，例如：打开备忘录")
            return
        dry = bool(self.dry_checkbox.state())
        if self.controller.busy:
            self.controller.run_task(task, dry_run=dry)  # just logs the "busy" hint
            return
        if self.window is not None and self.window.isVisible() and self._hide_on_same and self.window_on_controlled_display():
            # 同屏：启动前先把主窗口隐藏并把焦点还给下层应用（Dry-run 也一样，否则观测到的
            # 最前台应用就是 MCUAAgent 自己，画面也被自己的窗口挡住）。稍等 0.25 s 再启动任务线程。
            self._hidden_by_agent = True
            self.window.orderOut_(None)
            try:
                AppKit.NSApp.hide_(None)
            except Exception:
                pass
            AppHelper.callLater(0.25, self._start_task_after_hide, task, dry)
        else:
            # 多屏：主窗口在另一块屏幕，保持显示展示实时日志/预览，不遮挡受控屏幕；把激活让回给
            # 受控屏幕上的应用（不会让 MCUAAgent 成为全局前台应用；受控屏幕的前台应用由窗口栈判定）。
            AppHelper.callLater(0.05, self._start_task_after_hide, task, dry)
            try:
                if hasattr(AppKit.NSApp, "deactivate"):
                    AppHelper.callLater(0.12, AppKit.NSApp.deactivate)
            except Exception:
                pass

    def _start_task_after_hide(self, task, dry):
        started = self.controller.run_task(task, dry_run=dry)
        if not started and self._hidden_by_agent:
            self._restore_window_after_run()

    def _restore_window_after_run(self):
        if not self._hidden_by_agent:
            return
        self._hidden_by_agent = False
        try:
            AppKit.NSApp.unhide_(None)
        except Exception:
            pass
        self.show_main_window()

    def onStop_(self, sender):
        if self.controller is None:
            return
        if self.controller.busy:
            self.controller.stop()
        else:
            self.ui_append_log("当前没有正在运行的任务。")

    def onDryRun_(self, sender):
        pass  # read on Start

    # ================================================================ cncontrol-style call HUD
    def onStartCall_(self, sender):
        """菜单栏「开始任务」：弹出 cncontrol 通话风格悬浮布局（orb + 状态胶囊 + 气泡 + 底部输入框）。"""
        self._call_mode = True
        self._hud_suspended = False
        try:
            if self.window is not None and self.window.isVisible():
                self.window.orderOut_(None)
        except Exception:
            pass
        if self.controller is not None and self.controller.busy:
            if self.call_hud is not None:
                self.call_hud.show_running(task=str(self._last_info.get("task", "") or ""),
                                           kind=self._run_kind or "speaking")
            return
        prefill = ""
        try:
            prefill = str(self.task_field.stringValue() or "").strip() if self.task_field is not None else ""
        except Exception:
            prefill = ""
        if self.call_hud is not None:
            pending = self.controller.pending_clarification() if self.controller is not None else None
            if pending and pending.get("question"):
                try:
                    from ..runtime.failure_explain import format_clarification
                    q = format_clarification(pending.get("question"), pending.get("options"))
                except Exception:
                    q = str(pending.get("question") or "")
                self.call_hud.show_question(q)
            else:
                self.call_hud.show_waiting(initial_text=prefill)

    def _call_send(self, task: str):
        task = str(task or "").strip()
        if not task or self.controller is None:
            return
        if self.controller.busy:
            return
        self._call_mode = True
        self._hud_suspended = False
        self._run_kind = "speaking"
        try:
            dry = bool(self.dry_checkbox.state()) if self.dry_checkbox is not None else False
        except Exception:
            dry = False
        pending = self.controller.pending_clarification()
        display_task = str(pending.get("base_task") or "") if pending else ""
        started = self.controller.run_task(task, dry_run=dry)
        if started and self.call_hud is not None:
            # switch to running HUD immediately; input capsule stays visible (user can collapse manually)
            # but resigns key focus so the agent gets keyboard events back
            self.call_hud.show_running(task=display_task or task, kind="speaking")

    def _hud_click_shield(self, active: bool):
        """Called by mac_input before/after posting synthetic mouse events: let clicks pass through HUD panels."""
        if self.call_hud is None:
            return
        try:
            if AppKit.NSThread.isMainThread():
                self.call_hud.setClickThrough_(bool(active))
            else:
                self.call_hud.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "setClickThrough:", AppKit.NSNumber.numberWithBool_(bool(active)), True)
        except Exception:
            pass

    def _call_orb_clicked(self):
        if self.controller is not None and self.controller.busy:
            self.controller.stop()
        else:
            if self.controller is not None:
                self.controller.clear_pending_clarification()
            if self.call_hud is not None:
                self.call_hud.hide()
            self._call_mode = False
            self._hud_suspended = False

    def _restore_call_hud(self):
        if not self._call_mode or self.call_hud is None:
            return
        if self.controller is not None and self.controller.busy:
            self.call_hud.show_running(task=str(self._last_info.get("task", "") or ""),
                                       kind=self._run_kind or "speaking")
        elif self._last_state == "NEEDS_INPUT":
            self.call_hud.show_question(self._last_bubble_text or "请补充更具体的任务信息")
        elif self._last_state in ("SUCCESS", "FAILED", "PAUSED", "ABORTED", "ERROR", "DRY_DONE"):
            self.call_hud.show_done(self._last_state, self._last_status_text, self._last_bubble_text)
        else:
            self.call_hud.show_waiting(initial_text="")

    def onObserve_(self, sender):
        self.controller.observe_once()

    def onCheckPermissions_(self, sender):
        self.controller.check_permissions()

    def onProbe_(self, sender):
        self.controller.probe_2b()

    def onRefreshStatus_(self, sender):
        self.controller.refresh_status()

    def onClearLog_(self, sender):
        self._log_text = ""
        if self.log_view is not None:
            self.log_view.setString_("")

    def onShowWindow_(self, sender):
        self.show_main_window()

    def onOpenRuns_(self, sender):
        self.open_path(self.runs_path())

    def onOpenConfig_(self, sender):
        self.open_path(self.cfg_file_path())

    def onOpenLastTrace_(self, sender):
        if self.controller is not None and self.controller.last_trace_dir:
            self.open_path(self.controller.last_trace_dir)

    def onQuit_(self, sender):
        try:
            from ..mac import input as mac_input
            mac_input.set_synthetic_click_shield(None)
        except Exception:
            pass
        try:
            if self.call_hud is not None:
                self.call_hud.hide()
        except Exception:
            pass
        try:
            self.controller.stop()
        except Exception:
            pass
        AppKit.NSApp.terminate_(None)
        AppHelper.stopEventLoop()


def main(config_path: Optional[str] = None, runs_dir: Optional[str] = None) -> int:
    if sys.platform != "darwin":
        print("mcuaagent gui 只支持 macOS", file=sys.stderr)
        return 2
    app = AppKit.NSApplication.sharedApplication()
    # Accessory: no Dock icon, no app menu bar; lives in the macOS menu bar via NSStatusItem.
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    delegate = MCUAAgentAppDelegate.alloc().init()
    delegate.config_path = config_path
    delegate.runs_dir = runs_dir
    app.setDelegate_(delegate)
    AppHelper.runEventLoop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
