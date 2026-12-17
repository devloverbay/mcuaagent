"""MCUAAgent menu bar GUI (PyObjC / AppKit) — cncontrol-style call HUD redesign.

Run with:
    mcuaagent gui                # or: .venv/bin/python -m mcuaagent.gui
    mcuaagent-gui

A status bar item (NSStatusItem) + one modern dark HUD window:
- animated call orb (breathing rings, orbit arcs, glass disc, shimmer, hover-stop) ported from cncontrol
- floating orb + status pill at top-center while a task is running (excluded from screen captures)
- task capsule input, Start/Stop capsule buttons, quick actions, live log, screenshot preview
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
from .orb import (
    FloatingHud, HudButton, OrbHUDView, StatusPillView, make_hud_button,
    rgba, BLUE, VIOLET, CYAN, GREEN, AMBER, RED, MAGENTA,
)

W, H = 1000, 800
MAX_LOG_CHARS = 400_000


def _rect(x, y, w, h):
    return AppKit.NSMakeRect(float(x), float(y), float(w), float(h))


class _GlowBackdropView(AppKit.NSView):
    """Dark HUD background with soft blue/violet ambient glows."""

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 2 or h <= 2:
            return
        try:
            base = AppKit.NSGradient.alloc().initWithColors_([
                rgba(0.055, 0.068, 0.115, 0.62), rgba(0.025, 0.030, 0.058, 0.82)])
            base.drawInRect_angle_(b, 90.0)
        except Exception:
            pass
        try:
            g1 = AppKit.NSGradient.alloc().initWithColors_([
                rgba(*BLUE, 0.22), rgba(*VIOLET, 0.10), rgba(*VIOLET, 0.0)])
            g1.drawFromCenter_radius_toCenter_radius_options_(
                AppKit.NSMakePoint(w * 0.08, h * 0.94), 0.0,
                AppKit.NSMakePoint(w * 0.08, h * 0.94), w * 0.58, 0)
        except Exception:
            pass
        try:
            g2 = AppKit.NSGradient.alloc().initWithColors_([
                rgba(*MAGENTA, 0.12), rgba(*CYAN, 0.06), rgba(*CYAN, 0.0)])
            g2.drawFromCenter_radius_toCenter_radius_options_(
                AppKit.NSMakePoint(w * 0.94, h * 0.08), 0.0,
                AppKit.NSMakePoint(w * 0.94, h * 0.08), w * 0.48, 0)
        except Exception:
            pass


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
        self.floating_hud = None
        self._status_img_cache: dict = {}
        self._log_text = ""
        self._state = "idle"
        self._hidden_by_agent = False
        self._ctrl_display_id = 0
        self._gui_display_id = 0
        self._hide_on_same = True
        self._run_started_at = 0.0
        self._run_task = ""
        self._run_kind = "speaking"
        # widgets
        self.task_field = None
        self.start_btn = None
        self.stop_btn = None
        self.dry_checkbox = None
        self.log_view = None
        self.preview_view = None
        self.caption_label = None
        self.status_label = None
        self.status_pill = None
        self.orb_view = None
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
        except Exception:
            self._ctrl_display_id = 0
            self._gui_display_id = 0
            self._hide_on_same = True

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
        self.floating_hud = FloatingHud.alloc().initWithOnStop_(self._floating_stop)
        self.floating_hud.setScreenProvider_(self._screen_for_gui)
        self.ui_build_main_menu()
        self.ui_build_status_item()
        self.ui_build_window()
        self.ui_apply_state("idle", {})
        self.show_main_window()
        self._log_display_setup()
        self.controller.refresh_status()

    def applicationShouldTerminateAfterLastWindowClosed_(self, app):
        return False

    def applicationShouldHandleReopen_hasVisibleWindows_(self, app, has_visible):
        self.show_main_window()
        return True

    def windowShouldClose_(self, sender):
        self.window.orderOut_(None)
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
        if self._state == "running":
            kind = self._run_kind or "speaking"
            t = text
            if any(k in t for k in ("[执行 API]", "[action]", "[text]", "[wait]", "[draw]")):
                new_kind = "speaking"
            elif any(k in t for k in ("[predictor]", "[plan", "[spec]", "[obs]", "[hint", "[direct]")):
                new_kind = "thinking"
            else:
                new_kind = kind
            if new_kind != kind:
                self._run_kind = new_kind
                if self.orb_view is not None:
                    self.orb_view.setKind_(new_kind)
                if self.status_pill is not None:
                    self.status_pill.setKind_(new_kind)
                if self.floating_hud is not None and self.floating_hud.visible:
                    self.floating_hud.update(kind=new_kind)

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

    def _state_kind(self, state: str) -> str:
        return {
            "running": self._run_kind or "speaking",
            "SUCCESS": "success",
            "DRY_DONE": "success",
            "FAILED": "error",
            "ERROR": "error",
            "PAUSED": "thinking",
            "ABORTED": "busy",
        }.get(state, "idle")

    def ui_apply_state(self, state: str, info: dict):
        state = state or "idle"
        info = info or {}
        result = info.get("result") or {}
        color = AppKit.NSColor.labelColor()
        icon = "eye"
        if state == "running":
            text = "MCUAAgent 正在执行 · " + str(info.get("task", ""))[:30]
            color = AppKit.NSColor.systemOrangeColor()
            icon = "hourglass"
        elif state == "SUCCESS":
            text = f"成功 · 步数 {result.get('steps_used', '?')} · {int(result.get('elapsed_ms', 0)) / 1000.0:.1f}s"
            if result.get("done_source"):
                text += f"（{result.get('done_source')}）"
            color = AppKit.NSColor.systemGreenColor()
            icon = "checkmark.circle"
        elif state == "DRY_DONE":
            text = "dry-run 完成（未执行任何动作）"
            color = AppKit.NSColor.systemGreenColor()
            icon = "checkmark.circle"
        elif state == "FAILED":
            text = "失败" + (f" · 归因 {result.get('attribution')}" if result.get("attribution") else "") + f" · 步数 {result.get('steps_used', '?')}"
            color = AppKit.NSColor.systemRedColor()
            icon = "xmark.circle"
        elif state == "PAUSED":
            text = "已暂停（2B 不可用 / 熔断 / 权限）"
            color = AppKit.NSColor.systemYellowColor()
            icon = "pause.circle"
        elif state == "ABORTED":
            text = "已停止（用户）"
            color = AppKit.NSColor.systemGrayColor()
            icon = "stop.circle"
        elif state == "ERROR":
            text = f"异常：{str(info.get('error', ''))[:34]}"
            color = AppKit.NSColor.systemRedColor()
            icon = "xmark.circle"
        else:
            text = "空闲 · 输入任务开始"
        self._state = state
        running = state == "running"
        kind = self._state_kind(state)
        if state == "running":
            self._run_started_at = time.time()
            self._run_task = str(info.get("task", "") or "")
            if not self._run_kind or self._run_kind not in ("speaking", "thinking"):
                self._run_kind = "speaking"
            kind = self._run_kind
            if self.floating_hud is not None:
                if not self.floating_hud.visible:
                    self.floating_hud.show(task=self._run_task, kind=kind, prefix="MCUAAgent 正在执行")
                else:
                    self.floating_hud.update(kind=kind, task=self._run_task)
        else:
            if self.floating_hud is not None:
                self.floating_hud.hide()
        if self.status_pill is not None:
            self.status_pill.setStringValue_(text)
            self.status_pill.setTextColor_(color)
            self.status_pill.setKind_(kind)
            self.status_pill.setActive_(running)
        elif self.status_label is not None:
            self.status_label.setStringValue_(text)
            self.status_label.setTextColor_(color)
        if self.orb_view is not None:
            self.orb_view.setKind_(kind)
            self.orb_view.setActive_(running)
        if self.start_btn is not None:
            self.start_btn.setEnabled_(not running)
            self.start_btn.setNeedsDisplay_(True)
        if self.stop_btn is not None:
            self.stop_btn.setEnabled_(running)
            self.stop_btn.setNeedsDisplay_(True)
        self.ui_set_icon(icon, text)
        if self.controller is not None and self.controller.last_trace_dir:
            self.trace_label.setStringValue_(f"trace：{self.controller.last_trace_dir}")
            self.last_trace_btn.setEnabled_(True)
        if state in ("SUCCESS", "FAILED", "PAUSED", "ABORTED", "ERROR", "DRY_DONE") and self._hidden_by_agent:
            self._restore_window_after_run()

    # ================================================================ builders
    def ui_build_main_menu(self):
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
        for title, sel, key in (("撤销", "undo:", "z"), ("重做", "redo:", "Z"), ("剪切", "cut:", "x"),
                                ("复制", "copy:", "c"), ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a")):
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
        self.ui_menu_add(menu, "显示主窗口", "onShowWindow:", "o")
        self.ui_menu_add(menu, "停止当前任务", "onStop:", "")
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

    def ui_label(self, parent, text, x, y, w, h, *, size=12.0, bold=False, color=None, align=None, truncate=False,
                 weight=None):
        lbl = AppKit.NSTextField.labelWithString_(text)
        lbl.setFrame_(_rect(x, y, w, h))
        if weight is not None:
            font = AppKit.NSFont.systemFontOfSize_weight_(float(size), float(weight))
        else:
            font = AppKit.NSFont.boldSystemFontOfSize_(size) if bold else AppKit.NSFont.systemFontOfSize_(size)
        lbl.setFont_(font)
        if color is not None:
            lbl.setTextColor_(color)
        else:
            lbl.setTextColor_(rgba(0.93, 0.95, 1.0, 0.9))
        lbl.setDrawsBackground_(False)
        lbl.setBezeled_(False)
        if align is not None:
            lbl.setAlignment_(align)
        if truncate:
            try:
                lbl.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            except Exception:
                pass
        parent.addSubview_(lbl)
        return lbl

    def ui_card(self, parent, x, y, w, h, *, radius=16.0, fill=(1, 1, 1, 0.065), border=(1, 1, 1, 0.115)):
        v = AppKit.NSView.alloc().initWithFrame_(_rect(x, y, w, h))
        v.setWantsLayer_(True)
        layer = v.layer()
        try:
            layer.setCornerRadius_(float(radius))
            layer.setBackgroundColor_(rgba(*fill).CGColor())
            layer.setBorderWidth_(1.0)
            layer.setBorderColor_(rgba(*border).CGColor())
            layer.setMasksToBounds_(True)
        except Exception:
            pass
        parent.addSubview_(v)
        return v

    def ui_pill_button(self, parent, title, x, y, w, h, action, *, style="secondary", size=11.5):
        btn = make_hud_button(title, self, action, _rect(x, y, w, h), style=style, font_size=size)
        parent.addSubview_(btn)
        return btn

    def ui_build_window(self):
        style = (AppKit.NSWindowStyleMaskTitled | AppKit.NSWindowStyleMaskClosable
                 | AppKit.NSWindowStyleMaskMiniaturizable | AppKit.NSWindowStyleMaskFullSizeContentView)
        win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            _rect(0, 0, W, H), style, AppKit.NSBackingStoreBuffered, False
        )
        win.setTitle_(f"MCUAAgent v{__version__}")
        win.setTitleVisibility_(AppKit.NSWindowTitleHidden)
        win.setTitlebarAppearsTransparent_(True)
        try:
            win.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        win.setReleasedWhenClosed_(False)
        win.setDelegate_(self)
        win.setMovableByWindowBackground_(True)
        self.ui_place_window(win)
        self.window = win

        # frosted HUD backdrop + coloured ambient glow
        root = AppKit.NSVisualEffectView.alloc().initWithFrame_(_rect(0, 0, W, H))
        root.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        root.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        root.setState_(AppKit.NSVisualEffectStateActive)
        try:
            root.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        win.setContentView_(root)
        backdrop = _GlowBackdropView.alloc().initWithFrame_(_rect(0, 0, W, H))
        backdrop.setAutoresizingMask_(AppKit.NSViewWidthSizable | AppKit.NSViewHeightSizable)
        root.addSubview_(backdrop)

        # ---- hero: call orb + title + status pill
        hero_top = 34.0
        self.orb_view = OrbHUDView.alloc().initWithFrame_(_rect(20, H - hero_top - 104, 140, 100))
        self.orb_view.setLogoText_("M")
        self.orb_view.setClickable_(True)
        self.orb_view.setOnClick_(self._floating_stop_clicked)
        root.addSubview_(self.orb_view)

        self.ui_label(root, "MCUAAgent", 168, H - hero_top - 48, 360, 36, size=25.0, weight=0.42,
                      color=rgba(0.97, 0.98, 1.0, 0.97))
        self.ui_label(root, "HINT  ASYNC  ·  macOS GUI AGENT", 171, H - hero_top - 68, 400, 18,
                      size=10.5, weight=0.22, color=rgba(0.68, 0.74, 0.9, 0.72))
        self.status_pill = StatusPillView.alloc().initWithFrame_(_rect(168, H - hero_top - 96, 450, 32))
        self.status_pill.setStringValue_("空闲 · 输入任务开始")
        self.status_pill.setKind_("idle")
        self.status_pill.setActive_(False)
        root.addSubview_(self.status_pill)
        self.status_label = self.status_pill
        self.badge_label = self.ui_label(root, f"v{__version__} · 权限 … · 2B … · LLM …", W - 382, H - hero_top - 60,
                                        358, 20, size=10.0, color=rgba(0.68, 0.74, 0.9, 0.68),
                                        align=AppKit.NSTextAlignmentRight, truncate=True)

        # ---- task capsule row
        task_top = 148.0
        task_h = 52.0
        task_y = H - task_top - task_h
        card_w = W - 48
        card = self.ui_card(root, 24, task_y, card_w, task_h, radius=18.0,
                            fill=(1, 1, 1, 0.075), border=(1, 1, 1, 0.13))
        btn_w, btn_h = 86.0, 34.0
        btn_y = (task_h - btn_h) / 2.0
        stop_x = card_w - 16 - btn_w
        start_x = stop_x - 10 - btn_w
        field = AppKit.NSTextField.alloc().initWithFrame_(_rect(22, 11, start_x - 22 - 14, 30))
        field.setFont_(AppKit.NSFont.systemFontOfSize_weight_(14.5, 0.18))
        field.setPlaceholderString_("输入任务，例如：打开备忘录  /  打开微信，给张三发消息说我到了")
        try:
            field.setFocusRingType_(AppKit.NSFocusRingTypeNone)
        except Exception:
            pass
        field.setEditable_(True)
        field.setSelectable_(True)
        field.setBezeled_(False)
        field.setDrawsBackground_(False)
        field.setTextColor_(rgba(0.97, 0.98, 1.0, 0.96))
        card.addSubview_(field)
        self.task_field = field
        self.start_btn = make_hud_button("开始", self, "onStart:", _rect(start_x, btn_y, btn_w, btn_h),
                                         style="primary", font_size=13.0)
        self.start_btn.setKeyEquivalent_("\r")
        card.addSubview_(self.start_btn)
        self.stop_btn = make_hud_button("停止", self, "onStop:", _rect(stop_x, btn_y, btn_w, btn_h),
                                        style="stop", font_size=13.0)
        self.stop_btn.setEnabled_(False)
        card.addSubview_(self.stop_btn)

        # ---- quick action row
        quick_top = task_top + task_h + 12.0
        row_h = 30.0
        row_y = H - quick_top - row_h
        sw = AppKit.NSSwitch.alloc().initWithFrame_(_rect(26, row_y + 3, 40, 22))
        try:
            sw.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        sw.setState_(0)
        sw.setTarget_(self)
        sw.setAction_("onDryRun:")
        root.addSubview_(sw)
        self.dry_checkbox = sw
        self.ui_label(root, "Dry-run（只决策，不执行动作）", 72, row_y + 2, 206, 24, size=11.8,
                      color=rgba(0.82, 0.86, 0.96, 0.78))
        quick = [("观察屏幕", "onObserve:", 88), ("权限检查", "onCheckPermissions:", 88),
                 ("2B 探针", "onProbe:", 76), ("打开 runs", "onOpenRuns:", 92),
                 ("打开配置", "onOpenConfig:", 92), ("清空日志", "onClearLog:", 84)]
        gap = 8.0
        total = sum(q[2] for q in quick) + gap * (len(quick) - 1)
        qx = W - 24 - total
        for title, action, w in quick:
            self.ui_pill_button(root, title, qx, row_y + 1, w, 28, action, style="secondary", size=11.5)
            qx += w + gap

        # ---- content cards: log (left) + preview (right)
        content_top = 256.0
        content_bottom = 52.0
        content_h = H - content_top - content_bottom
        content_y = content_bottom
        log_w = 556.0
        gap_cards = 16.0
        prev_w = W - 48 - log_w - gap_cards
        prev_x = 24 + log_w + gap_cards

        log_card = self.ui_card(root, 24, content_y, log_w, content_h, radius=18.0,
                                fill=(0.02, 0.03, 0.06, 0.44), border=(1, 1, 1, 0.10))
        self.ui_label(log_card, "运行日志", 18, content_h - 34, 160, 22, size=12.5, weight=0.3,
                      color=rgba(0.9, 0.94, 1.0, 0.88))
        self.ui_label(log_card, "LIVE LOG", log_w - 112, content_h - 32, 94, 18, size=9.5, weight=0.24,
                      color=rgba(0.6, 0.68, 0.88, 0.55), align=AppKit.NSTextAlignmentRight)
        scroll = AppKit.NSScrollView.alloc().initWithFrame_(_rect(10, 10, log_w - 20, content_h - 46))
        try:
            scroll.setBorderType_(AppKit.NSNoBorder)
            scroll.setDrawsBackground_(False)
            scroll.setHasVerticalScroller_(True)
            scroll.setHasHorizontalScroller_(False)
            scroll.setAutohidesScrollers_(True)
            scroll.setScrollerStyle_(AppKit.NSScrollerStyleOverlay)
            scroll.setWantsLayer_(True)
            scroll.layer().setCornerRadius_(10.0)
            scroll.layer().setBackgroundColor_(rgba(0.0, 0.0, 0.0, 0.16).CGColor())
            scroll.layer().setMasksToBounds_(True)
        except Exception:
            pass
        tv = AppKit.NSTextView.alloc().initWithFrame_(_rect(0, 0, log_w - 20, content_h - 46))
        tv.setEditable_(False)
        tv.setSelectable_(True)
        tv.setRichText_(False)
        tv.setUsesFontPanel_(False)
        monofont = AppKit.NSFont.fontWithName_size_("Menlo", 10.5) or AppKit.NSFont.userFixedPitchFontOfSize_(10.5)
        tv.setFont_(monofont)
        tv.setTextColor_(rgba(0.84, 0.89, 1.0, 0.88))
        tv.setBackgroundColor_(AppKit.NSColor.clearColor())
        tv.setDrawsBackground_(False)
        tv.setVerticallyResizable_(True)
        tv.setHorizontallyResizable_(False)
        tv.setAutoresizingMask_(AppKit.NSViewWidthSizable)
        tv.setMinSize_(AppKit.NSMakeSize(0, 0))
        tv.setMaxSize_(AppKit.NSMakeSize(10_000_000, 10_000_000))
        tc = tv.textContainer()
        tc.setContainerSize_(AppKit.NSMakeSize(log_w, 10_000_000))
        tc.setWidthTracksTextView_(True)
        tc.setHeightTracksTextView_(False)
        tv.setTextContainerInset_(AppKit.NSMakeSize(10, 10))
        scroll.setDocumentView_(tv)
        log_card.addSubview_(scroll)
        self.log_view = tv
        tv.setString_(
            f"MCUAAgent v{__version__} · 就绪。\n"
            "1) 输入任务，点击「开始」（或先勾选 Dry-run 只做观测 + 规划）。\n"
            "2) 危险动作 / 发送消息默认被 SafetyGuard 拦截；发送白名单在配置中设置。\n"
            "3) 运行中顶部会显示 cncontrol 风格悬浮 orb + 状态胶囊，点击 orb 可停止任务；主窗口单屏时自动隐藏，完成后恢复。\n"
            "4) 整屏模式：右侧预览为整屏截图 + marks 徽章（徽章数字 = 候选排名）。\n"
        )
        self._log_text = str(tv.string())

        prev_card = self.ui_card(root, prev_x, content_y, prev_w, content_h, radius=18.0,
                                 fill=(0.02, 0.03, 0.06, 0.44), border=(1, 1, 1, 0.10))
        self.ui_label(prev_card, "实时预览", 18, content_h - 34, 160, 22, size=12.5, weight=0.3,
                      color=rgba(0.9, 0.94, 1.0, 0.88))
        self.ui_label(prev_card, "SCREEN", prev_w - 102, content_h - 32, 84, 18, size=9.5, weight=0.24,
                      color=rgba(0.6, 0.68, 0.88, 0.55), align=AppKit.NSTextAlignmentRight)
        self.caption_label = self.ui_label(prev_card, "点击「观察屏幕」或开始任务", 16, content_h - 58,
                                           prev_w - 32, 18, size=11.0, color=rgba(0.72, 0.8, 0.96, 0.7),
                                           truncate=True)
        pv = AppKit.NSImageView.alloc().initWithFrame_(_rect(12, 14, prev_w - 24, content_h - 82))
        pv.setImageScaling_(AppKit.NSImageScaleProportionallyUpOrDown)
        pv.setImageFrameStyle_(AppKit.NSImageFrameNone)
        pv.setEditable_(False)
        try:
            pv.setAnimates_(False)
            pv.setWantsLayer_(True)
            pv.layer().setCornerRadius_(12.0)
            pv.layer().setMasksToBounds_(True)
            pv.layer().setBackgroundColor_(rgba(0.0, 0.0, 0.0, 0.24).CGColor())
        except Exception:
            pass
        prev_card.addSubview_(pv)
        self.preview_view = pv

        # ---- footer: trace path + secondary controls
        self.trace_label = self.ui_label(root, "trace：—", 26, 14, W - 300, 20, size=10.5,
                                         color=rgba(0.62, 0.7, 0.9, 0.62), truncate=True)
        self.last_trace_btn = self.ui_pill_button(root, "打开最近 trace", W - 24 - 104 - 8 - 128, 11, 128, 26,
                                                  "onOpenLastTrace:", style="secondary", size=11.2)
        self.last_trace_btn.setEnabled_(False)
        self.ui_pill_button(root, "刷新状态", W - 24 - 104, 11, 104, 26, "onRefreshStatus:",
                            style="secondary", size=11.2)

    # ================================================================ multi-display helpers
    def _screen_for_display(self, display_id: int):
        try:
            target = int(display_id or 0)
            if target:
                for s in AppKit.NSScreen.screens() or []:
                    try:
                        num = int(s.deviceDescription().get("NSScreenNumber", 0) or 0)
                    except Exception:
                        num = 0
                    if num == target:
                        return s
        except Exception:
            pass
        return None

    def _screen_for_gui(self):
        scr = self._screen_for_display(self._gui_display_id)
        return scr or AppKit.NSScreen.mainScreen()

    def ui_place_window(self, win):
        try:
            screen = self._screen_for_gui()
            if screen is None:
                win.center()
                return
            vf = screen.visibleFrame()
            fs = win.frame().size
            x = vf.origin.x + max(0.0, (vf.size.width - fs.width) / 2.0)
            y = vf.origin.y + max(0.0, (vf.size.height - fs.height) / 2.0 + 8.0)
            win.setFrameOrigin_(AppKit.NSMakePoint(x, y))
        except Exception:
            try:
                win.center()
            except Exception:
                pass

    def window_on_controlled_display(self) -> bool:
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
                    f"单屏模式：受控屏幕与主窗口都在显示器 #{ctrl_idx}；运行任务时主窗口自动隐藏，顶部悬浮 orb 显示进度并可点击停止。"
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
        if self.controller is not None and self.controller.busy and self._hidden_by_agent:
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
    def _floating_stop(self):
        if self.controller is not None and self.controller.busy:
            self.controller.stop()
            if self.floating_hud is not None and self.floating_hud.visible:
                self.floating_hud.update(kind="busy", status_text="正在停止")

    def _floating_stop_clicked(self):
        if self._state == "running":
            self._floating_stop()

    def onStart_(self, sender):
        task = str(self.task_field.stringValue() or "").strip()
        if not task:
            self.ui_append_log("⚠ 请先输入任务，例如：打开备忘录")
            return
        try:
            dry = bool(self.dry_checkbox.state())
        except Exception:
            dry = False
        if self.controller.busy:
            self.controller.run_task(task, dry_run=dry)
            return
        if self.window is not None and self.window.isVisible() and self._hide_on_same and self.window_on_controlled_display():
            self._hidden_by_agent = True
            self.window.orderOut_(None)
            try:
                AppKit.NSApp.hide_(None)
            except Exception:
                pass
            AppHelper.callLater(0.25, self._start_task_after_hide, task, dry)
        else:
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
        pass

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
            if self.floating_hud is not None:
                self.floating_hud.hide()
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
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    delegate = MCUAAgentAppDelegate.alloc().init()
    delegate.config_path = config_path
    delegate.runs_dir = runs_dir
    app.setDelegate_(delegate)
    AppHelper.runEventLoop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
