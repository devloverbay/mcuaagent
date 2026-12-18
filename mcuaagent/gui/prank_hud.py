"""Standalone prank floating HUD (does not touch the real MCUAAgent GUI/HUD).

Run:
    .venv/bin/python -m mcuaagent.gui.prank_hud

A big circular meme logo at top center + status pill + AI bubble + bottom input capsule.
Typing "你好基尼ai" (or any non-empty text) and pressing Enter replies "草鱼吧你！".
Click the big logo to close the prank window.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import AppKit
import objc
from PyObjCTools import AppHelper

from .orb import (
    AMBER, CORAL, GOLD, PEACH, ROSE, GREEN,
    CallInputPanel, CallTypingView, SpeechBubbleView, StatusPillView,
    _activate_app, rgba,
)

_ASSET = Path(__file__).resolve().parent / "assets" / "prank_face.png"


class PrankLogoView(AppKit.NSView):
    """Large circular meme logo with warm pulsing halo and rotating highlight arcs."""

    def initWithFrame_(self, frame):
        self = objc.super(PrankLogoView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._image = AppKit.NSImage.alloc().initWithContentsOfFile_(str(_ASSET))
        self._on_click = None
        self._hover = False
        self._excited_until = 0.0
        return self

    @objc.python_method
    def setOnClick_(self, cb):
        self._on_click = cb

    @objc.python_method
    def setExcited(self, seconds: float = 1.0):
        self._excited_until = time.time() + max(0.0, float(seconds))

    def acceptsFirstMouse_(self, event):
        return True

    def mouseDown_(self, event):
        if callable(self._on_click):
            try:
                self._on_click()
            except Exception:
                pass

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = float(b.size.width), float(b.size.height)
        if w <= 4 or h <= 4:
            return
        cx, cy = w / 2.0, h / 2.0
        t = time.time()
        excited = t < self._excited_until
        # breathing scale/glow
        pulse = 0.5 + 0.5 * math.sin(t * 2.6)
        r = min(w, h) * 0.415
        try:
            # outer soft glow rings
            for i, (col, extra, lw, a) in enumerate([
                (GOLD, 16.0, 6.0, 0.10 + 0.05 * pulse),
                (AMBER, 10.0, 4.0, 0.20 + 0.10 * pulse),
                (CORAL, 5.0, 2.5, 0.45 + 0.20 * pulse),
            ]):
                ring = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                    AppKit.NSMakeRect(cx - r - extra, cy - r - extra, 2 * (r + extra), 2 * (r + extra)))
                rgba(col[0], col[1], col[2], a).setStroke()
                ring.setLineWidth_(lw)
                ring.stroke()
            # two rotating arcs
            for i in range(2):
                ang = (math.degrees(t) * (95.0 if i == 0 else -75.0) + i * 150.0) % 360.0
                arc = AppKit.NSBezierPath.bezierPath()
                try:
                    arc.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_(
                        AppKit.NSMakePoint(cx, cy), r + 8.0 + i * 4.0, ang, ang + (110.0 if i == 0 else 80.0))
                except Exception:
                    continue
                arc.setLineWidth_(3.0)
                arc.setLineCapStyle_(AppKit.NSLineCapStyleRound)
                col = (AMBER if i == 0 else ROSE)
                rgba(col[0], col[1], col[2], 0.9 if excited else 0.72).setStroke()
                arc.stroke()
            # dark glass disc behind image
            disc = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(cx - r - 1.0, cy - r - 1.0, 2 * (r + 1.0), 2 * (r + 1.0)))
            rgba(0.06, 0.06, 0.08, 0.94).setFill()
            disc.fill()
            # clip to circle and draw the meme image as a big round logo
            if self._image is not None:
                AppKit.NSGraphicsContext.saveGraphicsState()
                clip = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                    AppKit.NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))
                clip.addClip()
                iw, ih = float(self._image.size().width), float(self._image.size().height)
                side = min(iw, ih) if iw > 0 and ih > 0 else 1.0
                sx = max(0.0, (iw - side) / 2.0)
                sy = max(0.0, (ih - side) / 2.0)
                dest = AppKit.NSMakeRect(cx - r + 1.0, cy - r + 1.0, 2 * (r - 1.0), 2 * (r - 1.0))
                self._image.drawInRect_fromRect_operation_fraction_respectFlipped_hints_(
                    dest, AppKit.NSMakeRect(sx, sy, side, side),
                    AppKit.NSCompositingOperationSourceOver, 1.0, False, None)
                AppKit.NSGraphicsContext.restoreGraphicsState()
            # warm rim border + inner top highlight
            rim = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(cx - r, cy - r, 2 * r, 2 * r))
            rim.setLineWidth_(3.2)
            rgba(1.0, 0.84, 0.46, 0.92).setStroke()
            rim.stroke()
            inner = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(cx - r + 4.0, cy - r + 4.0, 2 * (r - 4.0), 2 * (r - 4.0)))
            inner.setLineWidth_(1.0)
            rgba(1.0, 1.0, 1.0, 0.22).setStroke()
            inner.stroke()
        except Exception:
            pass


class PrankHud(AppKit.NSObject):
    def init(self):
        self = objc.super(PrankHud, self).init()
        if self is None:
            return None
        self._logo_panel = None
        self._logo_view = None
        self._pill_panel = None
        self._pill_glass = None
        self._pill_view = None
        self._pill_width = 220.0
        self._pill_tint_kind = None
        self._bubble_panel = None
        self._bubble_view = None
        self._typing_panel = None
        self._typing_view = None
        self._typing_collapsed = False
        self._timer = None
        self._reply = "草鱼吧你！"
        return self

    # ------------------------------------------------------------ panels/layout
    @objc.python_method
    def _panel(self, w, h, *, interactive=False, key=False):
        cls = CallInputPanel if key else AppKit.NSPanel
        style = AppKit.NSWindowStyleMaskBorderless
        if not key:
            style |= AppKit.NSWindowStyleMaskNonactivatingPanel
        p = cls.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, w, h), style, AppKit.NSBackingStoreBuffered, False)
        p.setFloatingPanel_(True)
        p.setBecomesKeyOnlyIfNeeded_(not key)
        p.setHidesOnDeactivate_(False)
        p.setLevel_(AppKit.NSStatusWindowLevel)
        p.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle)
        p.setBackgroundColor_(AppKit.NSColor.clearColor())
        p.setOpaque_(False)
        p.setHasShadow_(False)
        p.setIgnoresMouseEvents_(not interactive)
        try:
            p.setSharingType_(AppKit.NSWindowSharingReadOnly)
        except Exception:
            pass
        p.setMovableByWindowBackground_(False)
        p.setAcceptsMouseMovedEvents_(bool(interactive))
        return p

    @objc.python_method
    def build(self):
        # --- big meme logo panel (220x220, larger than the normal HUD orb)
        self._logo_panel = self._panel(220, 220, interactive=True)
        self._logo_view = PrankLogoView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 220, 220))
        self._logo_view.setOnClick_(self._close)
        self._logo_panel.setContentView_(self._logo_view)

        # --- frosted glass status pill
        self._pill_panel = self._panel(240, 34, interactive=False)
        glass = AppKit.NSVisualEffectView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 240, 34))
        glass.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        glass.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        glass.setState_(AppKit.NSVisualEffectStateActive)
        try:
            glass.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        try:
            glass.setWantsLayer_(True)
            glass.layer().setCornerRadius_(17.0)
            glass.layer().setMasksToBounds_(True)
            glass.layer().setBorderWidth_(0.8)
            glass.layer().setBorderColor_(rgba(1, 1, 1, 0.22).CGColor())
        except Exception:
            pass
        self._pill_glass = glass
        self._pill_view = StatusPillView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 240, 34))
        self._pill_view.setStringValue_("MCUAAgent 等待指令…")
        self._pill_view.setKind_("idle")
        self._pill_view.setActive_(False)
        glass.addSubview_(self._pill_view)
        self._pill_panel.setContentView_(glass)

        # --- speech bubble
        self._bubble_panel = self._panel(560, 80, interactive=False)
        self._bubble_view = SpeechBubbleView.alloc().initWithFrame_(AppKit.NSMakeRect(20, 0, 520, 80))
        self._bubble_panel.setContentView_(self._bubble_view)

        # --- bottom input capsule (reuse the real HUD input component)
        self._typing_panel = self._panel(560, 56, interactive=True, key=True)
        self._typing_view = CallTypingView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 560, 56))
        self._typing_view.setOnSubmit_(self._handle_submit)
        self._typing_view.setOnToggle_(self._toggle_collapsed)
        try:
            field = self._typing_view._field
            font = AppKit.NSFont.systemFontOfSize_weight_(14.5, 0.18)
            ph = AppKit.NSAttributedString.alloc().initWithString_attributes_(
                "输入任务，回车发送…（试试：你好基尼ai）",
                {AppKit.NSFontAttributeName: font,
                 AppKit.NSForegroundColorAttributeName: rgba(1.0, 0.96, 0.90, 0.46)})
            field.setPlaceholderAttributedString_(ph)
        except Exception:
            pass
        self._typing_panel.setContentView_(self._typing_view)
        try:
            self._typing_panel.setMovableByWindowBackground_(True)
        except Exception:
            pass
        self._layout()
        for p in (self._logo_panel, self._pill_panel, self._bubble_panel, self._typing_panel):
            p.orderFrontRegardless()
        self._bubble_panel.orderOut_(None)

    @objc.python_method
    def _screen(self):
        try:
            scr = AppKit.NSScreen.mainScreen()
            if scr is not None:
                return scr
            screens = AppKit.NSScreen.screens()
            return screens[0] if screens else None
        except Exception:
            return None

    @objc.python_method
    def _layout(self):
        scr = self._screen()
        if scr is None:
            return
        frame = scr.frame()
        top = float(frame.origin.y + frame.size.height)
        mid_x = float(frame.origin.x + frame.size.width / 2.0)
        logo_size = 220.0
        if self._logo_panel is not None:
            self._logo_panel.setFrame_display_(
                AppKit.NSMakeRect(mid_x - logo_size / 2.0, top - 16.0 - logo_size, logo_size, logo_size), True)
        pill_text = str(self._pill_view.stringValue() or "") if self._pill_view is not None else ""
        pill_w = float(self._pill_view.preferredWidthForText_(pill_text)) if self._pill_view is not None else 220.0
        pill_h = 34.0
        self._pill_width = pill_w
        pill_top = top - 16.0 - logo_size - 2.0
        if self._pill_panel is not None:
            self._pill_panel.setFrame_display_(
                AppKit.NSMakeRect(mid_x - pill_w / 2.0, pill_top - pill_h, pill_w, pill_h), True)
            if self._pill_glass is not None:
                self._pill_glass.setFrame_(AppKit.NSMakeRect(0, 0, pill_w, pill_h))
                try:
                    self._pill_glass.layer().setCornerRadius_(pill_h / 2.0)
                except Exception:
                    pass
            if self._pill_view is not None:
                self._pill_view.setFrame_(AppKit.NSMakeRect(0, 0, pill_w, pill_h))
        if self._bubble_view is not None and self._bubble_panel is not None:
            text = self._bubble_view.text()
            bw, bh = self._bubble_view.metrics() if text else (0.0, 0.0)
            if bh > 0:
                bh = max(28.0, min(220.0, bh))
                panel_top = pill_top - pill_h - 4.0
                self._bubble_view.setFrame_(AppKit.NSMakeRect(20, 0, 520, bh))
                self._bubble_panel.setFrame_display_(
                    AppKit.NSMakeRect(mid_x - 280.0, panel_top - bh, 560.0, bh), True)
        if self._typing_panel is not None:
            vf = scr.visibleFrame()
            tw = 62.0 if self._typing_collapsed else 560.0
            if self._typing_view is not None:
                self._typing_view.setFrame_(AppKit.NSMakeRect(0.0, 0.0, tw, 56.0))
                try:
                    self._typing_view.layoutBackdrop()
                except Exception:
                    pass
            self._typing_panel.setFrame_display_(
                AppKit.NSMakeRect(mid_x - tw / 2.0, float(vf.origin.y) + 16.0, tw, 56.0), True)

    @objc.python_method
    def _refresh_pill(self):
        if self._pill_view is None:
            return
        self._pill_view.setStringValue_(self._pill_view.stringValue())
        kind_now = str(self._pill_view._kind or "idle")
        if self._pill_glass is not None and kind_now != self._pill_tint_kind:
            self._pill_tint_kind = kind_now
            from .orb import accent_rgb
            rgb = accent_rgb(kind_now)
            try:
                self._pill_glass.layer().setBackgroundColor_(rgba(rgb[0], rgb[1], rgb[2], 0.18).CGColor())
            except Exception:
                pass
        if self._pill_view is not None:
            need_w = float(self._pill_view.preferredWidthForText_(str(self._pill_view.stringValue() or "")))
            if abs(need_w - float(self._pill_width or 0.0)) > 0.5:
                self._layout()

    # ------------------------------------------------------------ interactions
    @objc.python_method
    def _focus_typing(self):
        _activate_app()
        try:
            if self._typing_panel is not None:
                self._typing_panel.orderFrontRegardless()
                self._typing_panel.makeKeyAndOrderFront_(None)
                self._typing_view.focusNow()
                self._typing_panel.makeFirstResponder_(self._typing_view._field)
        except Exception:
            pass

    @objc.python_method
    def _toggle_collapsed(self, collapsed):
        self._typing_collapsed = bool(collapsed)
        try:
            self._typing_view.setCollapsed_(self._typing_collapsed)
        except Exception:
            pass
        self._layout()
        if not self._typing_collapsed:
            self._focus_typing()

    @objc.python_method
    def _close(self):
        try:
            AppKit.NSApp.terminate_(None)
        except Exception:
            os._exit(0)

    @objc.python_method
    def _handle_submit(self, text):
        text = str(text or "").strip()
        if not text:
            return
        if self._pill_view is not None:
            self._pill_view.setKind_("thinking")
            self._pill_view.setActive_(True)
            self._pill_view.setStringValue_("MCUAAgent 正在思考…")
            self._refresh_pill()
        try:
            self._bubble_view.setText_("")
            self._bubble_panel.orderOut_(None)
        except Exception:
            pass
        AppHelper.callLater(0.32, self._deliver_reply, str(self._reply))

    @objc.python_method
    def _deliver_reply(self, reply):
        if self._pill_view is not None:
            self._pill_view.setKind_("speaking")
            self._pill_view.setActive_(False)
            self._pill_view.setStringValue_("MCUAAgent 已回复")
            self._refresh_pill()
        if self._bubble_view is not None and self._bubble_panel is not None:
            self._bubble_view.setText_(reply or self._reply)
            self._layout()
            self._bubble_panel.orderFrontRegardless()
        try:
            self._logo_view.setExcited(1.2)
        except Exception:
            pass
        self._focus_typing()

    def tick_(self, timer):
        try:
            if self._logo_view is not None:
                self._logo_view.setNeedsDisplay_(True)
            if self._pill_view is not None:
                self._pill_view.setNeedsDisplay_(True)
        except Exception:
            pass

    @objc.python_method
    def show_and_focus(self):
        self._layout()
        for p in (self._logo_panel, self._pill_panel, self._typing_panel):
            if p is not None:
                p.orderFrontRegardless()
        self._focus_typing()
        try:
            self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                1.0 / 24.0, self, "tick:", None, True)
        except Exception:
            pass
        try:
            AppHelper.callLater(0.12, self._focus_typing)
        except Exception:
            pass


def _install_edit_menu():
    """Give the accessory app a minimal main menu so Cmd+V paste works in the input field."""
    try:
        main_menu = AppKit.NSMenu.alloc().init()
        app_item = AppKit.NSMenuItem.alloc().init()
        main_menu.addItem_(app_item)
        app_menu = AppKit.NSMenu.alloc().init()
        app_item.setSubmenu_(app_menu)
        app_menu.addItem_(AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "退出恶搞悬浮窗", "terminate:", "q"))
        edit_item = AppKit.NSMenuItem.alloc().init()
        main_menu.addItem_(edit_item)
        edit_menu = AppKit.NSMenu.alloc().initWithTitle_("编辑")
        edit_item.setSubmenu_(edit_menu)
        for title, sel, key in (("剪切", "cut:", "x"), ("复制", "copy:", "c"),
                                ("粘贴", "paste:", "v"), ("全选", "selectAll:", "a")):
            edit_menu.addItem_(AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
                title, sel, key))
        AppKit.NSApp.setMainMenu_(main_menu)
    except Exception:
        pass


def main():
    app = AppKit.NSApplication.sharedApplication()
    app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    _install_edit_menu()
    hud = PrankHud.alloc().init()
    hud.build()
    hud.show_and_focus()
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
