"""cncontrol-style call-animation HUD components for the MCUAAgent GUI.

Ported from `~/InnoPt/cncontrol/tools/hud_ui.swift` into pure PyObjC/AppKit drawing:
- breathing orb with radial accent glow
- two expanding pulse rings (mic-level aware when listening)
- two counter-rotating angular-gradient orbit arcs
- frosted glass disc with glossy specular highlight
- shimmer sweep while thinking/speaking
- active status dot
- hover -> red stop/hang-up state with hint capsule
- floating borderless non-activating panel (excluded from screen capture via sharingType=None by default;
  gui.capture_hud=true / setCaptureHud_(True) switches it to NSWindowSharingReadOnly for screen recording)
- pill-shaped status bubble with glowing/pulsing state dot
- modern capsule buttons for the main window
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

import AppKit
import objc
from PyObjCTools import AppHelper

# warm sunset/glass palette (no purple/blue)
RED = (1.00, 0.32, 0.26)
CORAL = (1.00, 0.44, 0.30)
ROSE = (0.95, 0.30, 0.44)
AMBER = (1.00, 0.70, 0.26)
GOLD = (1.00, 0.82, 0.38)
PEACH = (1.00, 0.60, 0.42)
GREEN = (0.22, 0.83, 0.52)
ORBIT = [GOLD, AMBER, CORAL, ROSE, PEACH, GOLD]
HOVER_ORBIT = [PEACH, ROSE, CORAL, ROSE]


def rgba(r: float, g: float, b: float, a: float = 1.0):
    return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(float(r), float(g), float(b), float(a))


def accent_rgb(kind: str) -> tuple[float, float, float]:
    return {
        "listening": GREEN,
        "speaking": CORAL,
        "thinking": AMBER,
        "busy": (0.72, 0.72, 0.72),
        "success": GREEN,
        "error": RED,
        "failed": RED,
        "idle": PEACH,
    }.get(kind, CORAL)


def _activate_app():
    try:
        AppKit.NSApp.unhide_(None)
    except Exception:
        pass
    try:
        AppKit.NSApp.activateIgnoringOtherApps_(True)
    except Exception:
        pass
    try:
        opts = getattr(AppKit, "NSApplicationActivateAllWindows", 1) | getattr(AppKit, "NSApplicationActivateIgnoringOtherApps", 2)
        cur = AppKit.NSRunningApplication.currentApplication()
        cur.activateWithOptions_(int(opts))
    except Exception:
        pass


def _palette_color(colors: list[tuple[float, float, float]], f: float) -> tuple[float, float, float]:
    f = max(0.0, min(1.0, float(f)))
    if len(colors) == 1:
        return colors[0]
    x = f * (len(colors) - 1)
    i = min(len(colors) - 2, int(x))
    t = x - i
    c0, c1 = colors[i], colors[i + 1]
    return (c0[0] + (c1[0] - c0[0]) * t, c0[1] + (c1[1] - c0[1]) * t, c0[2] + (c1[2] - c0[2]) * t)


class _AnimatedView(AppKit.NSView):
    """Base view with a 60fps timer that skips drawing while its window is hidden."""

    def initWithFrame_(self, frame):
        self = objc.super(_AnimatedView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._timer = None
        self._t0 = time.time()
        self._wants_fps = 60.0
        return self

    def acceptsFirstMouse_(self, event):
        return True

    def viewDidMoveToWindow(self):
        if self.window() is not None:
            self.start_animation()
        else:
            self.stop_animation()

    @objc.python_method
    def start_animation(self):
        if self._timer is not None:
            return
        dt = 1.0 / max(15.0, float(self._wants_fps or 60.0))
        self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            dt, self, "tick:", None, True
        )
        try:
            AppKit.NSRunLoop.currentRunLoop().addTimer_forMode_(self._timer, AppKit.NSRunLoopCommonModes)
        except Exception:
            pass

    @objc.python_method
    def stop_animation(self):
        t = self._timer
        self._timer = None
        if t is not None:
            try:
                t.invalidate()
            except Exception:
                pass

    def tick_(self, timer):
        w = self.window()
        if w is not None and w.isVisible():
            self.setNeedsDisplay_(True)

    @objc.python_method
    def time_now(self) -> float:
        return time.time() - self._t0

    def dealloc(self):
        try:
            self.stop_animation()
        except Exception:
            pass
        objc.super(_AnimatedView, self).dealloc()


class OrbHUDView(_AnimatedView):
    """The cncontrol call orb: breathing rings, orbit arcs, glass body, shimmer, hover-stop."""

    PANEL_W = 140.0
    PANEL_H = 100.0

    def initWithFrame_(self, frame):
        self = objc.super(OrbHUDView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._kind = "speaking"
        self._active = False
        self._hovered = False
        self._level = 0.0
        self._clickable = True
        self._on_click: Optional[Callable[[], None]] = None
        self._tracking = None
        self._logo_text = "M"
        self._hover_text = "点击停止"
        return self

    # ------------------------------------------------------------- configuration
    def setKind_(self, kind: str):
        self._kind = str(kind or "speaking")
        self.setNeedsDisplay_(True)

    def setActive_(self, active: bool):
        self._active = bool(active)
        if not self._active:
            self._hovered = False
        self.setNeedsDisplay_(True)

    def setLevel_(self, level: float):
        try:
            self._level = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            self._level = 0.0

    def setClickable_(self, clickable: bool):
        self._clickable = bool(clickable)

    def setOnClick_(self, cb):
        self._on_click = cb

    def setLogoText_(self, text: str):
        self._logo_text = str(text or "M")[:2]

    def setHoverText_(self, text: str):
        self._hover_text = str(text or "点击停止")

    def isHovered(self) -> bool:
        return bool(self._hovered)

    # ------------------------------------------------------------- hover / click
    def updateTrackingAreas(self):
        try:
            if self._tracking is not None:
                self.removeTrackingArea_(self._tracking)
            opts = (AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveAlways
                    | AppKit.NSTrackingInVisibleRect)
            self._tracking = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                self.bounds(), opts, self, None)
            self.addTrackingArea_(self._tracking)
        except Exception:
            pass

    def mouseEntered_(self, event):
        if self._clickable:
            self._hovered = True
            try:
                AppKit.NSCursor.pointingHandCursor().set()
            except Exception:
                pass
            self.setNeedsDisplay_(True)

    def mouseExited_(self, event):
        if self._hovered:
            self._hovered = False
            try:
                AppKit.NSCursor.arrowCursor().set()
            except Exception:
                pass
            self.setNeedsDisplay_(True)

    def mouseDown_(self, event):
        if self._clickable and callable(self._on_click):
            try:
                self._on_click()
            except Exception:
                pass

    # ------------------------------------------------------------- drawing helpers
    @objc.python_method
    @staticmethod
    def _oval_path(cx: float, cy: float, radius: float):
        return AppKit.NSBezierPath.bezierPathWithOvalInRect_(
            AppKit.NSMakeRect(cx - radius, cy - radius, radius * 2.0, radius * 2.0))

    @objc.python_method
    def _draw_gradient_arc(self, cx, cy, radius, trim0, trim1, rotation_deg, colors, width, alpha=1.0):
        n = 56
        span = (trim1 - trim0)
        for i in range(n):
            f0 = trim0 + span * (i / float(n))
            f1 = trim0 + span * ((i + 1.0) / float(n) + 0.012)
            f1 = min(trim1 + span * 0.012, f1)
            a0 = math.radians(90.0 - rotation_deg - f0 * 360.0)
            a1 = math.radians(90.0 - rotation_deg - f1 * 360.0)
            p0 = (cx + radius * math.cos(a0), cy + radius * math.sin(a0))
            p1 = (cx + radius * math.cos(a1), cy + radius * math.sin(a1))
            r, g, b = _palette_color(colors, (i + 0.5) / float(n))
            path = AppKit.NSBezierPath.bezierPath()
            path.moveToPoint_(p0)
            path.lineToPoint_(p1)
            path.setLineWidth_(width)
            try:
                path.setLineCapStyle_(AppKit.NSLineCapStyleRound)
            except Exception:
                pass
            rgba(r, g, b, alpha).setStroke()
            path.stroke()

    @objc.python_method
    @staticmethod
    def _draw_centered_text(text, rect, font, color):
        try:
            ps = AppKit.NSMutableParagraphStyle.alloc().init()
            ps.setAlignment_(AppKit.NSTextAlignmentCenter)
            attrs = {
                AppKit.NSFontAttributeName: font,
                AppKit.NSForegroundColorAttributeName: color,
                AppKit.NSParagraphStyleAttributeName: ps,
            }
            AppKit.NSString.stringWithString_(str(text)).drawInRect_withAttributes_(rect, attrs)
        except Exception:
            pass

    @objc.python_method
    def _draw_logo(self, cx, cy, scale, rgb):
        """Clean vision-eye emblem: white almond eye + gradient iris + pupil highlight."""
        w = 14.5 * scale
        h = 8.2 * scale
        eye = AppKit.NSBezierPath.bezierPath()
        eye.moveToPoint_(AppKit.NSMakePoint(cx - w, cy))
        eye.curveToPoint_controlPoint1_controlPoint2_(
            AppKit.NSMakePoint(cx + w, cy),
            AppKit.NSMakePoint(cx - w * 0.38, cy + h * 1.28),
            AppKit.NSMakePoint(cx + w * 0.38, cy + h * 1.28))
        eye.curveToPoint_controlPoint1_controlPoint2_(
            AppKit.NSMakePoint(cx - w, cy),
            AppKit.NSMakePoint(cx + w * 0.38, cy - h * 1.28),
            AppKit.NSMakePoint(cx - w * 0.38, cy - h * 1.28))
        eye.closePath()
        try:
            AppKit.NSGraphicsContext.saveGraphicsState()
            sh = AppKit.NSShadow.alloc().init()
            sh.setShadowOffset_(AppKit.NSMakeSize(0.0, -1.0 * scale))
            sh.setShadowBlurRadius_(3.0 * scale)
            sh.setShadowColor_(rgba(*rgb, 0.35))
            sh.set()
            eye.fill()
            AppKit.NSGraphicsContext.restoreGraphicsState()
            rgba(0.95, 0.98, 1.0, 0.97).setFill()
            eye.fill()
        except Exception:
            rgba(0.95, 0.98, 1.0, 0.97).setFill()
            eye.fill()
        # iris (warm gold -> amber -> coral gradient)
        ir = 5.4 * scale
        iris = self._oval_path(cx, cy, ir)
        try:
            grad = AppKit.NSGradient.alloc().initWithColors_([
                rgba(*GOLD, 0.98), rgba(*AMBER, 0.98), rgba(*CORAL, 0.98)])
            grad.drawInBezierPath_angle_(iris, 35.0)
            iris.setLineWidth_(0.7 * scale)
            rgba(1, 1, 1, 0.55).setStroke()
            iris.stroke()
        except Exception:
            rgba(*CORAL, 0.95).setFill()
            iris.fill()
        # pupil + specular highlight
        pupil = self._oval_path(cx, cy, 2.35 * scale)
        rgba(0.04, 0.06, 0.13, 0.96).setFill()
        pupil.fill()
        hl = self._oval_path(cx - 1.7 * scale, cy + 1.7 * scale, 1.25 * scale)
        rgba(1, 1, 1, 0.95).setFill()
        hl.fill()

    # ------------------------------------------------------------- paint
    def drawRect_(self, dirtyRect):
        bounds = self.bounds()
        w, h = bounds.size.width, bounds.size.height
        if w <= 1 or h <= 1:
            return
        # SwiftUI orb used top-left coords: center (70, 42) in a 140x100 panel; hover hint at y=87 from top.
        cx = w / 2.0
        cy = h - 42.0 * (h / 100.0)
        scale = min(w / 140.0, h / 100.0)
        t = self.time_now()
        kind = self._kind or "speaking"
        hovered = bool(self._hovered)
        active = bool(self._active)
        rgb = accent_rgb(kind)
        accent = rgba(*rgb, 1.0)
        breath = 0.5 + 0.5 * math.sin(t * (2.0 * math.pi / 3.6) - math.pi / 2.0)
        level = self._level

        # ---- accent glow behind the orb
        glow_a = 0.52 if hovered else 0.36
        glow_r = 46.0 * scale * (1.0 + 0.07 * breath)
        try:
            glow_cols = [rgba(*(RED if hovered else rgb), glow_a), rgba(*(RED if hovered else rgb), 0.0)]
            g = AppKit.NSGradient.alloc().initWithColors_(glow_cols)
            g.drawFromCenter_radius_toCenter_radius_options_(
                AppKit.NSMakePoint(cx, cy), 2.0 * scale, AppKit.NSMakePoint(cx, cy), glow_r, 0
            )
        except Exception:
            pass

        # ---- pulse rings (active, not hovered)
        if active and not hovered:
            duration = 2.0 if kind == "listening" else 1.8
            for i in range(2):
                phase = (t / duration + i * 0.5) % 1.0
                base = 30.0 * scale
                if kind == "listening":
                    extra = (8.0 + 10.0 * level) * scale
                    a = 0.58 * (1.0 - phase) * (0.65 + 0.5 * level)
                else:
                    extra = (14.0 if kind == "speaking" else 12.0) * scale
                    a = 0.44 * (1.0 - phase)
                r = base + phase * extra
                p = self._oval_path(cx, cy, r)
                p.setLineWidth_(2.0)
                accent.colorWithAlphaComponent_(max(0.0, min(1.0, a))).setStroke()
                p.stroke()

        # ---- body animation transform
        body_scale = 1.08 if hovered else (1.0 + 0.035 * breath)
        body_y = 0.0 if hovered else (1.5 * breath * scale)  # SwiftUI offset y:-1.5*breath (up)
        orbit_colors = HOVER_ORBIT if hovered else ORBIT
        arc_radius = 32.5 * scale * body_scale
        spin1 = 70.0 if hovered else (42.0 if kind == "speaking" else 26.0)
        try:
            # two counter-rotating gradient arcs
            self._draw_gradient_arc(cx, cy + body_y, arc_radius, 0.04, 0.34,
                                    t * spin1, orbit_colors, 2.2 * scale, 1.0)
            self._draw_gradient_arc(cx, cy + body_y, arc_radius, 0.55, 0.71,
                                    -t * (42.0 if hovered else 17.0), list(reversed(orbit_colors)),
                                    1.4 * scale, 0.85)
        except Exception:
            pass

        # ---- glass disc
        disc_r = 28.0 * scale * body_scale
        disc_cy = cy + body_y
        disc_path = self._oval_path(cx, disc_cy, disc_r)
        ctx = AppKit.NSGraphicsContext.currentContext()
        try:
            AppKit.NSGraphicsContext.saveGraphicsState()
            sh = AppKit.NSShadow.alloc().init()
            sh.setShadowOffset_(AppKit.NSMakeSize(0.0, -4.0 * scale))
            sh.setShadowBlurRadius_((16.0 if hovered else 12.0) * scale)
            sh.setShadowColor_(rgba(*(RED if hovered else rgb), 0.58))
            sh.set()
            disc_path.fill()
            AppKit.NSGraphicsContext.restoreGraphicsState()

            # base dark/tinted fill + glossy gradient
            rgba(0.08, 0.11, 0.19, 0.55 if not hovered else 0.35).setFill()
            disc_path.fill()
            if hovered:
                grad = AppKit.NSGradient.alloc().initWithColors_([
                    rgba(1.00, 0.50, 0.46, 1.0), rgba(0.82, 0.12, 0.27, 1.0)])
                grad.drawInBezierPath_angle_(disc_path, -45.0)
            else:
                grad = AppKit.NSGradient.alloc().initWithColors_([
                    rgba(1, 1, 1, 0.58), rgba(1, 1, 1, 0.16), rgba(1, 1, 1, 0.03)])
                grad.drawInBezierPath_angle_(disc_path, -55.0)
        except Exception:
            rgba(0.12, 0.16, 0.28, 0.8).setFill()
            disc_path.fill()

        # ---- logo or stop glyph
        if hovered:
            # white rounded stop square
            s = 9.0 * scale
            r = 3.5 * scale
            sq = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                AppKit.NSMakeRect(cx - s, disc_cy - s, s * 2.0, s * 2.0), r, r)
            rgba(1, 1, 1, 0.96).setFill()
            sq.fill()
        else:
            self._draw_logo(cx, disc_cy, scale, rgb)

        # ---- shimmer sweep while thinking/speaking
        if (not hovered) and kind in ("thinking", "speaking"):
            try:
                ctx.saveGraphicsState()
                disc_path.addClip()
                phase = (t % 1.1) / 1.1
                band_w = 18.0 * scale
                band_h = 92.0 * scale
                NSGraphicsContext.saveGraphicsState()
                tr = AppKit.NSAffineTransform.transform()
                tr.translateXBy_yBy_(cx, disc_cy)
                tr.rotateByDegrees_(25.0)
                tr.concat()
                x = (-42.0 + 84.0 * phase) * scale - band_w / 2.0
                band_rect = AppKit.NSMakeRect(x, -band_h / 2.0, band_w, band_h)
                sg = AppKit.NSGradient.alloc().initWithColors_([
                    rgba(1, 1, 1, 0.0), rgba(1, 1, 1, 0.88), rgba(*GOLD, 0.62), rgba(1, 1, 1, 0.0)])
                sg.drawInRect_angle_(band_rect, 0.0)
                NSGraphicsContext.restoreGraphicsState()
                ctx.restoreGraphicsState()
            except Exception:
                try:
                    ctx.restoreGraphicsState()
                except Exception:
                    pass

        # ---- glossy specular highlight (tilted pill)
        try:
            ctx.saveGraphicsState()
            tr = AppKit.NSAffineTransform.transform()
            tr.translateXBy_yBy_(cx - 7.0 * scale, disc_cy + 15.0 * scale)
            tr.rotateByDegrees_(30.0)
            tr.concat()
            hl = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(-15.0 * scale, -7.0 * scale, 30.0 * scale, 14.0 * scale))
            rgba(1, 1, 1, 0.30 if hovered else 0.34).setFill()
            hl.fill()
            ctx.restoreGraphicsState()
        except Exception:
            try:
                ctx.restoreGraphicsState()
            except Exception:
                pass

        # ---- borders
        try:
            inner = self._oval_path(cx, disc_cy, disc_r + 0.6 * scale)
            inner.setLineWidth_(1.3 * scale)
            rgba(1, 1, 1, 0.55 if hovered else 0.80).setStroke()
            inner.stroke()
            outer = self._oval_path(cx, disc_cy, disc_r + 2.5 * scale)
            outer.setLineWidth_(1.0 * scale)
            (rgba(1, 1, 1, 0.38) if hovered else rgba(*rgb, 0.72)).setStroke()
            outer.stroke()
        except Exception:
            pass

        # ---- active status dot
        if active and not hovered:
            dx, dy = cx + 19.0 * scale, disc_cy - 19.0 * scale
            dot = self._oval_path(dx, dy, 5.5 * scale)
            rgba(*rgb, 1.0).setFill()
            dot.fill()
            dot.setLineWidth_(2.2 * scale)
            rgba(1, 1, 1, 1.0).setStroke()
            dot.stroke()

        # ---- hover hint capsule ("点击停止" / "点击关闭")
        if hovered:
            hint_text = self._hover_text or "点击停止"
            cw, ch = 88.0 * scale, 21.0 * scale
            x0 = cx - cw / 2.0
            y0 = max(1.0 * scale, h - 97.5 * (h / 100.0))
            cap = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                AppKit.NSMakeRect(x0, y0, cw, ch), ch / 2.0, ch / 2.0)
            try:
                sg = AppKit.NSGradient.alloc().initWithColors_([
                    rgba(0.97, 0.27, 0.34, 1.0), rgba(0.72, 0.08, 0.22, 1.0)])
                sg.drawInBezierPath_angle_(cap, -90.0)
                cap.setLineWidth_(0.7)
                rgba(1, 1, 1, 0.28).setStroke()
                cap.stroke()
            except Exception:
                pass
            font = AppKit.NSFont.systemFontOfSize_weight_(11.5 * scale, AppKit.NSFontWeightSemibold)
            self._draw_centered_text(hint_text, AppKit.NSMakeRect(x0, y0 + 2.0 * scale, cw, ch - 3.0 * scale),
                                     font, rgba(1, 1, 1, 0.98))


class StatusPillView(_AnimatedView):
    """Transparent overlay for the frosted-glass status capsule: glowing animated dot, text and sheen."""

    def initWithFrame_(self, frame):
        self = objc.super(StatusPillView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._text = "● 空闲"
        self._kind = "idle"
        self._active = False
        self._color = None
        self._wants_fps = 30.0
        return self

    def setStringValue_(self, text):
        self._text = str(text or "")
        self.setNeedsDisplay_(True)

    def stringValue(self):
        return self._text

    def setTextColor_(self, color):
        self._color = color
        self.setNeedsDisplay_(True)

    def setKind_(self, kind: str):
        self._kind = str(kind or "idle")
        self.setNeedsDisplay_(True)

    def setActive_(self, active: bool):
        self._active = bool(active)
        self.setNeedsDisplay_(True)

    @objc.python_method
    def preferredWidthForText_(self, text: str) -> float:
        font = AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightSemibold)
        attrs = {AppKit.NSFontAttributeName: font}
        try:
            tw = float(AppKit.NSString.stringWithString_(str(text or "")).sizeWithAttributes_(attrs).width)
        except Exception:
            tw = max(80.0, len(str(text or "")) * 8.0)
        return float(max(128.0, min(520.0, math.ceil(tw) + 28.0 + 16.0)))

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 2 or h <= 2:
            return
        t = self.time_now()
        kind = self._kind or "idle"
        rgb = accent_rgb(kind)
        accent = rgba(*rgb, 1.0)
        # frosted glass sheen + rim (actual blur/tint comes from the NSVisualEffectView behind)
        capsule = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSMakeRect(0.5, 0.5, w - 1.0, h - 1.0), (h - 1.0) / 2.0, (h - 1.0) / 2.0)
        try:
            sheen = AppKit.NSGradient.alloc().initWithColors_([
                rgba(1, 1, 1, 0.16), rgba(1, 1, 1, 0.05), rgba(1, 1, 1, 0.015)])
            sheen.drawInBezierPath_angle_(capsule, 90.0)
            capsule.setLineWidth_(0.9)
            rgba(1, 1, 1, 0.26).setStroke()
            capsule.stroke()
            # faint top specular highlight line
            hl = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                AppKit.NSMakeRect(h / 2.0, h - 3.2, max(4.0, w - h), 1.4), 0.7, 0.7)
            rgba(1, 1, 1, 0.26).setFill()
            hl.fill()
        except Exception:
            pass

        # animated dot
        dot_x = 16.0
        dot_y = h / 2.0
        if kind == "listening":
            dot_a = 0.55 + 0.45 * math.cos(t * 2.0 * math.pi / 1.2)
        else:
            dot_a = 1.0
        dot_scale = 1.0 + (0.16 * math.sin(t * 9.0) if kind == "speaking" else 0.0)
        dot_r = 3.5 * max(0.4, dot_scale)
        try:
            glow = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(dot_x - dot_r - 4.0, dot_y - dot_r - 4.0,
                                  (dot_r + 4.0) * 2.0, (dot_r + 4.0) * 2.0))
            accent.colorWithAlphaComponent_(0.28 * max(0.0, dot_a)).setFill()
            glow.fill()
        except Exception:
            pass
        dot = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
            AppKit.NSMakeRect(dot_x - dot_r, dot_y - dot_r, dot_r * 2.0, dot_r * 2.0))
        accent.colorWithAlphaComponent_(max(0.0, min(1.0, dot_a))).setFill()
        dot.fill()

        # text
        text = self._text or ""
        font = AppKit.NSFont.systemFontOfSize_weight_(13.0, AppKit.NSFontWeightSemibold)
        tx = 28.0
        tw = max(10.0, w - tx - 14.0)
        try:
            ps = AppKit.NSMutableParagraphStyle.alloc().init()
            ps.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            attrs = {
                AppKit.NSFontAttributeName: font,
                AppKit.NSForegroundColorAttributeName: rgba(0.98, 0.99, 1.0, 0.97),
                AppKit.NSParagraphStyleAttributeName: ps,
            }
            ns = AppKit.NSString.stringWithString_(text)
            size = ns.sizeWithAttributes_(attrs)
            th = float(size.height)
            rect = AppKit.NSMakeRect(tx, (h - th) / 2.0 - 0.5, tw, th + 1.0)
            ns.drawInRect_withAttributes_(rect, attrs)
        except Exception:
            pass


class HudButton(AppKit.NSButton):
    """Modern capsule button (primary amber-coral, red stop, translucent secondary)."""

    def acceptsFirstMouse_(self, event):
        return True

    def updateTrackingAreas(self):
        try:
            if self._tracking is not None:
                self.removeTrackingArea_(self._tracking)
            opts = (AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveAlways
                    | AppKit.NSTrackingInVisibleRect)
            self._tracking = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                self.bounds(), opts, self, None)
            self.addTrackingArea_(self._tracking)
        except Exception:
            pass

    def mouseEntered_(self, event):
        self._hovered = True
        try:
            AppKit.NSCursor.pointingHandCursor().set()
        except Exception:
            pass
        self.setNeedsDisplay_(True)

    def mouseExited_(self, event):
        self._hovered = False
        try:
            AppKit.NSCursor.arrowCursor().set()
        except Exception:
            pass
        self.setNeedsDisplay_(True)

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 1 or h <= 1:
            return
        style = getattr(self, "_style", "primary")
        enabled = bool(self.isEnabled())
        pressed = False
        try:
            pressed = bool(self.isHighlighted())
        except Exception:
            pass
        r = min(h / 2.0, 17.0)
        path = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSMakeRect(0.8, 0.8, w - 1.6, h - 1.6), r, r)
        hover = 1.0 if self._hovered else 0.0
        try:
            AppKit.NSGraphicsContext.saveGraphicsState()
            sh = AppKit.NSShadow.alloc().init()
            sh.setShadowOffset_(AppKit.NSMakeSize(0.0, -2.0))
            sh.setShadowBlurRadius_(6.0)
            sh.setShadowColor_(rgba(0, 0, 0, 0.22))
            sh.set()
            if style == "primary":
                c1 = (1.00, 0.72 + 0.04 * hover, 0.34)
                c2 = (1.00, 0.38 + 0.04 * hover, 0.30)
                grad = AppKit.NSGradient.alloc().initWithColors_([rgba(*c1, 1.0), rgba(*c2, 1.0)])
                grad.drawInBezierPath_angle_(path, 0.0)
            elif style == "stop":
                c1 = (1.00, 0.34 + 0.06 * hover, 0.30)
                c2 = (0.78 + 0.05 * hover, 0.12, 0.24)
                grad = AppKit.NSGradient.alloc().initWithColors_([rgba(*c1, 1.0), rgba(*c2, 1.0)])
                grad.drawInBezierPath_angle_(path, -90.0)
            elif style == "success":
                c1 = (0.24, 0.84, 0.55)
                c2 = (0.12, 0.62, 0.42)
                grad = AppKit.NSGradient.alloc().initWithColors_([rgba(*c1, 1.0), rgba(*c2, 1.0)])
                grad.drawInBezierPath_angle_(path, -90.0)
            else:  # secondary
                a = 0.095 + 0.075 * hover
                rgba(1, 1, 1, a).setFill()
                path.fill()
            AppKit.NSGraphicsContext.restoreGraphicsState()
            path.setLineWidth_(0.9)
            rgba(1, 1, 1, 0.20 if style != "secondary" else 0.18).setStroke()
            path.stroke()
            if pressed:
                rgba(0, 0, 0, 0.14).setFill()
                path.fill()
            if not enabled:
                rgba(0.06, 0.07, 0.11, 0.52).setFill()
                path.fill()
        except Exception:
            pass
        font = AppKit.NSFont.systemFontOfSize_weight_(getattr(self, "_font_size", 12.5),
                                                      AppKit.NSFontWeightSemibold if style != "secondary" else 0.24)
        text = str(self.title() or "")
        alpha = 0.42 if not enabled else (0.95 if style == "secondary" else 1.0)
        try:
            ps = AppKit.NSMutableParagraphStyle.alloc().init()
            ps.setAlignment_(AppKit.NSTextAlignmentCenter)
            ps.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
            attrs = {
                AppKit.NSFontAttributeName: font,
                AppKit.NSForegroundColorAttributeName: rgba(1, 1, 1, alpha),
                AppKit.NSParagraphStyleAttributeName: ps,
            }
            ns = AppKit.NSString.stringWithString_(text)
            sz = ns.sizeWithAttributes_(attrs)
            th = float(sz.height)
            ns.drawInRect_withAttributes_(AppKit.NSMakeRect(6.0, (h - th) / 2.0 - 0.5, w - 12.0, th + 1.0), attrs)
        except Exception:
            pass


class SpeechBubbleView(AppKit.NSView):
    """cncontrol-style light speech bubble with curved tail below the status pill."""

    def initWithFrame_(self, frame):
        self = objc.super(SpeechBubbleView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._text = ""
        self._font = AppKit.NSFont.systemFontOfSize_weight_(15.5, AppKit.NSFontWeightSemibold)
        return self

    @objc.python_method
    def setText_(self, text):
        t = str(text or "").strip()
        if len(t) > 170:
            t = t[:170] + "…"
        self._text = t
        self.setNeedsDisplay_(True)

    @objc.python_method
    def text(self) -> str:
        return self._text

    @objc.python_method
    def _attrs(self, *, dark=True):
        ps = AppKit.NSMutableParagraphStyle.alloc().init()
        ps.setLineSpacing_(2.0)
        ps.setLineBreakMode_(AppKit.NSLineBreakByWordWrapping)
        return {
            AppKit.NSFontAttributeName: self._font,
            AppKit.NSForegroundColorAttributeName: (rgba(0.08, 0.09, 0.12, 0.95) if dark else rgba(1, 1, 1, 0.92)),
            AppKit.NSParagraphStyleAttributeName: ps,
        }

    @objc.python_method
    def metrics(self):
        text = self._text
        if not text:
            return 0.0, 0.0
        attrs = self._attrs()
        ns = AppKit.NSString.stringWithString_(text)
        bound = ns.boundingRectWithSize_options_attributes_(
            AppKit.NSMakeSize(430.0, 10000.0),
            AppKit.NSStringDrawingUsesLineFragmentOrigin | AppKit.NSStringDrawingUsesFontLeading,
            attrs,
        )
        th = float(math.ceil(bound.size.height))
        bw = min(462.0, max(120.0, float(math.ceil(bound.size.width)) + 32.0))
        return bw, 7.0 + th + 29.0

    def drawRect_(self, dirtyRect):
        text = self._text
        if not text:
            return
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 2 or h <= 8:
            return
        bw, bh = self.metrics()
        bw = min(bw, w - 8.0)
        bh = min(bh, h)
        x = (w - bw) / 2.0
        body_top = h - 7.0
        body_rect = AppKit.NSMakeRect(x, 0.0, bw, max(8.0, body_top))
        r = min(18.0, max(6.0, body_top / 2.0))
        body = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(body_rect, r, r)
        tail = AppKit.NSBezierPath.bezierPath()
        cx = x + bw / 2.0
        tail.moveToPoint_(AppKit.NSMakePoint(cx - 8.0, body_top - 0.5))
        tail.curveToPoint_controlPoint1_controlPoint2_(
            AppKit.NSMakePoint(cx, h), AppKit.NSMakePoint(cx - 4.0, h - 1.0), AppKit.NSMakePoint(cx - 2.0, h))
        tail.curveToPoint_controlPoint1_controlPoint2_(
            AppKit.NSMakePoint(cx + 8.0, body_top - 0.5), AppKit.NSMakePoint(cx + 2.0, h), AppKit.NSMakePoint(cx + 4.0, h - 1.0))
        tail.closePath()
        path = AppKit.NSBezierPath.bezierPath()
        path.appendBezierPath_(body)
        path.appendBezierPath_(tail)
        try:
            AppKit.NSGraphicsContext.saveGraphicsState()
            sh = AppKit.NSShadow.alloc().init()
            sh.setShadowOffset_(AppKit.NSMakeSize(0.0, -4.0))
            sh.setShadowBlurRadius_(12.0)
            sh.setShadowColor_(rgba(0, 0, 0, 0.26))
            sh.set()
            path.fill()
            AppKit.NSGraphicsContext.restoreGraphicsState()
            rgba(0.96, 0.97, 1.0, 0.95).setFill()
            path.fill()
            path.setLineWidth_(0.8)
            rgba(1, 1, 1, 0.55).setStroke()
            path.stroke()
        except Exception:
            rgba(0.96, 0.97, 1.0, 0.95).setFill()
            path.fill()
        attrs = self._attrs()
        ns = AppKit.NSString.stringWithString_(text)
        bound = ns.boundingRectWithSize_options_attributes_(
            AppKit.NSMakeSize(430.0, 10000.0),
            AppKit.NSStringDrawingUsesLineFragmentOrigin | AppKit.NSStringDrawingUsesFontLeading,
            attrs,
        )
        th = float(math.ceil(bound.size.height))
        tx = x + 16.0
        tw = max(20.0, bw - 32.0)
        ty = 11.0
        try:
            ns.drawInRect_withAttributes_(AppKit.NSMakeRect(tx, ty, tw, th + 2.0), attrs)
        except Exception:
            pass


class HudIconButton(AppKit.NSButton):
    """Small circular icon button with vector-drawn icons (chevron-down / arrow-up / keyboard / xmark)."""

    def acceptsFirstMouse_(self, event):
        return True

    def updateTrackingAreas(self):
        try:
            if getattr(self, "_tracking", None) is not None:
                self.removeTrackingArea_(self._tracking)
            opts = (AppKit.NSTrackingMouseEnteredAndExited | AppKit.NSTrackingActiveAlways
                    | AppKit.NSTrackingInVisibleRect)
            self._tracking = AppKit.NSTrackingArea.alloc().initWithRect_options_owner_userInfo_(
                self.bounds(), opts, self, None)
            self.addTrackingArea_(self._tracking)
        except Exception:
            pass

    def mouseEntered_(self, event):
        self._hovered = True
        try:
            AppKit.NSCursor.pointingHandCursor().set()
        except Exception:
            pass
        self.setNeedsDisplay_(True)

    def mouseExited_(self, event):
        self._hovered = False
        try:
            AppKit.NSCursor.arrowCursor().set()
        except Exception:
            pass
        self.setNeedsDisplay_(True)

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 1 or h <= 1:
            return
        style = getattr(self, "_style", "glass")
        icon = getattr(self, "_icon", "arrow_up")
        hover = 1.0 if getattr(self, "_hovered", False) else 0.0
        pressed = False
        try:
            pressed = bool(self.isHighlighted())
        except Exception:
            pressed = False
        enabled = bool(self.isEnabled())
        path = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
            AppKit.NSMakeRect(1.0, 1.0, w - 2.0, h - 2.0))
        try:
            if style == "primary":
                grad = AppKit.NSGradient.alloc().initWithColors_([
                    rgba(1.0, 0.74 + 0.04 * hover, 0.34, 1.0),
                    rgba(1.0, 0.40 + 0.04 * hover, 0.30, 1.0)])
                grad.drawInBezierPath_angle_(path, 0.0)
            else:
                rgba(1, 1, 1, 0.10 + 0.09 * hover if enabled else 0.05).setFill()
                path.fill()
            path.setLineWidth_(0.8)
            rgba(1, 1, 1, 0.20 if style != "primary" else 0.28).setStroke()
            path.stroke()
            if pressed:
                rgba(0, 0, 0, 0.12).setFill()
                path.fill()
        except Exception:
            pass
        if not enabled:
            rgba(0.06, 0.07, 0.11, 0.45).setFill()
            path.fill()
        cx, cy = w / 2.0, h / 2.0
        sc = min(w, h) / 28.0

        def yy(v: float) -> float:
            # NSButton is flipped (y grows downward), so invert the icon's y offsets
            return cy - float(v) * sc

        col = rgba(1, 1, 1, 0.95 if enabled else 0.35)
        col.setStroke()
        col.setFill()
        try:
            if icon == "chevron_down":
                p = AppKit.NSBezierPath.bezierPath()
                p.moveToPoint_(AppKit.NSMakePoint(cx - 4.2 * sc, yy(1.8)))
                p.lineToPoint_(AppKit.NSMakePoint(cx, yy(-2.4)))
                p.lineToPoint_(AppKit.NSMakePoint(cx + 4.2 * sc, yy(1.8)))
                p.setLineWidth_(1.9 * sc)
                p.setLineCapStyle_(AppKit.NSLineCapStyleRound)
                p.setLineJoinStyle_(AppKit.NSLineJoinStyleRound)
                p.stroke()
            elif icon == "arrow_up":
                p = AppKit.NSBezierPath.bezierPath()
                p.moveToPoint_(AppKit.NSMakePoint(cx, yy(-5.4)))
                p.lineToPoint_(AppKit.NSMakePoint(cx, yy(5.2)))
                p.moveToPoint_(AppKit.NSMakePoint(cx - 4.2 * sc, yy(1.2)))
                p.lineToPoint_(AppKit.NSMakePoint(cx, yy(5.4)))
                p.lineToPoint_(AppKit.NSMakePoint(cx + 4.2 * sc, yy(1.2)))
                p.setLineWidth_(2.0 * sc)
                p.setLineCapStyle_(AppKit.NSLineCapStyleRound)
                p.setLineJoinStyle_(AppKit.NSLineJoinStyleRound)
                p.stroke()
            elif icon == "keyboard":
                kr = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                    AppKit.NSMakeRect(cx - 8.5 * sc, cy - 5.4 * sc, 17.0 * sc, 10.8 * sc), 2.6 * sc, 2.6 * sc)
                kr.setLineWidth_(1.45 * sc)
                kr.stroke()
                for gx in (-5.0, -1.7, 1.7, 5.0):
                    for gy in (1.1, -1.6):
                        dot = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                            AppKit.NSMakeRect(cx + gx * sc - 0.85 * sc, yy(gy) - 0.85 * sc, 1.7 * sc, 1.7 * sc))
                        dot.fill()
                sp = AppKit.NSBezierPath.bezierPath()
                sp.moveToPoint_(AppKit.NSMakePoint(cx - 3.4 * sc, yy(-3.5)))
                sp.lineToPoint_(AppKit.NSMakePoint(cx + 3.4 * sc, yy(-3.5)))
                sp.setLineWidth_(1.45 * sc)
                sp.setLineCapStyle_(AppKit.NSLineCapStyleRound)
                sp.stroke()
            elif icon == "xmark":
                p = AppKit.NSBezierPath.bezierPath()
                p.moveToPoint_(AppKit.NSMakePoint(cx - 4.0 * sc, yy(4.0)))
                p.lineToPoint_(AppKit.NSMakePoint(cx + 4.0 * sc, yy(-4.0)))
                p.moveToPoint_(AppKit.NSMakePoint(cx - 4.0 * sc, yy(-4.0)))
                p.lineToPoint_(AppKit.NSMakePoint(cx + 4.0 * sc, yy(4.0)))
                p.setLineWidth_(1.9 * sc)
                p.setLineCapStyle_(AppKit.NSLineCapStyleRound)
                p.stroke()
        except Exception:
            pass


def make_icon_button(icon: str, target, action, frame, *, style: str = "glass"):
    btn = HudIconButton.alloc().initWithFrame_(frame)
    btn.setTitle_("")
    btn.setTarget_(target)
    btn.setAction_(action)
    btn.setButtonType_(AppKit.NSButtonTypeMomentaryChange)
    btn.setBordered_(False)
    btn.setFocusRingType_(AppKit.NSFocusRingTypeNone)
    btn._icon = icon
    btn._style = style
    btn._hovered = False
    btn._tracking = None
    try:
        btn.setWantsLayer_(True)
        btn.layer().setMasksToBounds_(False)
    except Exception:
        pass
    return btn


class GlassSheenView(AppKit.NSView):
    """Transparent sheen + rim overlay for frosted-glass capsules."""

    def hitTest_(self, point):
        return None

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 2 or h <= 2:
            return
        capsule = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSMakeRect(0.5, 0.5, w - 1.0, h - 1.0), (h - 1.0) / 2.0, (h - 1.0) / 2.0)
        try:
            sheen = AppKit.NSGradient.alloc().initWithColors_([
                rgba(1, 1, 1, 0.17), rgba(1, 1, 1, 0.055), rgba(1, 1, 1, 0.015)])
            sheen.drawInBezierPath_angle_(capsule, 90.0)
            capsule.setLineWidth_(0.9)
            rgba(1, 1, 1, 0.28).setStroke()
            capsule.stroke()
            hl = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
                AppKit.NSMakeRect(h / 2.0, h - 3.2, max(4.0, w - h), 1.4), 0.7, 0.7)
            rgba(1, 1, 1, 0.28).setFill()
            hl.fill()
        except Exception:
            pass


class CallTextField(AppKit.NSTextField):
    """Single-line task field that also grabs key focus on the first click while the HUD is inactive."""

    def acceptsFirstMouse_(self, event):
        return True

    def mouseDown_(self, event):
        try:
            _activate_app()
            w = self.window()
            if w is not None:
                w.makeKeyAndOrderFront_(None)
                w.makeFirstResponder_(self)
        except Exception:
            pass
        try:
            objc.super(CallTextField, self).mouseDown_(event)
        except Exception:
            pass


class CallTypingView(AppKit.NSView):
    """Bottom-center frosted-glass task input capsule with collapse-to-keyboard-button."""

    def initWithFrame_(self, frame):
        self = objc.super(CallTypingView, self).initWithFrame_(frame)
        if self is None:
            return None
        self._on_submit = None
        self._on_toggle = None
        self._collapsed = False
        # frosted glass backdrop (NSVisualEffectView blur + subtle warm tint) behind the capsule
        glass = AppKit.NSVisualEffectView.alloc().initWithFrame_(AppKit.NSMakeRect(8, 6, 544, 44))
        glass.setMaterial_(AppKit.NSVisualEffectMaterialHUDWindow)
        glass.setBlendingMode_(AppKit.NSVisualEffectBlendingModeBehindWindow)
        glass.setState_(AppKit.NSVisualEffectStateActive)
        try:
            glass.setAppearance_(AppKit.NSAppearance.appearanceNamed_(AppKit.NSAppearanceNameDarkAqua))
        except Exception:
            pass
        try:
            glass.setWantsLayer_(True)
            glass.layer().setCornerRadius_(22.0)
            glass.layer().setMasksToBounds_(True)
            glass.layer().setBackgroundColor_(rgba(1.0, 0.95, 0.88, 0.12).CGColor())
        except Exception:
            pass
        self._glass = glass
        self.addSubview_(self._glass)
        self._sheen = GlassSheenView.alloc().initWithFrame_(AppKit.NSMakeRect(8, 6, 544, 44))
        self.addSubview_(self._sheen)
        # NSTextField draws text ~4.5pt above the frame center inside a borderless cell; offset down so the
        # placeholder/typed text sits optically centered in the capsule (capsule center y=28).
        field_font = AppKit.NSFont.systemFontOfSize_weight_(14.5, 0.18)
        self._field = CallTextField.alloc().initWithFrame_(AppKit.NSMakeRect(52, 9.5, 452, 28))
        self._field.setFont_(field_font)
        try:
            ph = AppKit.NSAttributedString.alloc().initWithString_attributes_(
                "输入任务，回车发送…",
                {AppKit.NSFontAttributeName: field_font,
                 AppKit.NSForegroundColorAttributeName: rgba(1.0, 0.96, 0.90, 0.46)})
            self._field.setPlaceholderAttributedString_(ph)
        except Exception:
            self._field.setPlaceholderString_("输入任务，回车发送…")
        try:
            self._field.setFocusRingType_(AppKit.NSFocusRingTypeNone)
        except Exception:
            pass
        self._field.setBezeled_(False)
        self._field.setDrawsBackground_(False)
        self._field.setTextColor_(rgba(1.0, 0.97, 0.92, 0.97))
        self._field.setEditable_(True)
        self._field.setSelectable_(True)
        self._field.setUsesSingleLineMode_(True)
        try:
            cell = self._field.cell()
            cell.setWraps_(False)
            cell.setUsesSingleLineMode_(True)
            cell.setScrollable_(True)
            cell.setLineBreakMode_(AppKit.NSLineBreakByTruncatingTail)
        except Exception:
            pass
        self._field.setTarget_(self)
        self._field.setAction_("submit:")
        self._field.setDelegate_(self)
        self.addSubview_(self._field)
        self._collapse = make_icon_button("chevron_down", self, "collapseAction:", AppKit.NSMakeRect(22, 17, 22, 22),
                                          style="glass")
        self.addSubview_(self._collapse)
        self._send = make_icon_button("arrow_up", self, "submit:", AppKit.NSMakeRect(514, 15, 26, 26),
                                      style="primary")
        self.addSubview_(self._send)
        self._keyboard = make_icon_button("keyboard", self, "expandAction:", AppKit.NSMakeRect(10, 7, 42, 42),
                                          style="glass")
        self._keyboard.setHidden_(True)
        self.addSubview_(self._keyboard)
        self.layoutBackdrop()
        return self

    @objc.python_method
    def layoutBackdrop(self):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if self._collapsed:
            rect = AppKit.NSMakeRect(10, 7, 42, 42)
            radius = 21.0
            self._sheen.setHidden_(True)
        else:
            rect = AppKit.NSMakeRect(8, 6, max(1.0, w - 16.0), max(1.0, h - 12.0))
            radius = max(1.0, (h - 12.0) / 2.0)
            self._sheen.setHidden_(False)
            self._sheen.setFrame_(rect)
            try:
                self._sheen.setNeedsDisplay_(True)
            except Exception:
                pass
        try:
            self._glass.setFrame_(rect)
            self._glass.layer().setCornerRadius_(radius)
        except Exception:
            pass

    @objc.python_method
    def setOnSubmit_(self, cb):
        self._on_submit = cb

    @objc.python_method
    def setOnToggle_(self, cb):
        self._on_toggle = cb

    @objc.python_method
    def setCollapsed_(self, collapsed: bool):
        self._collapsed = bool(collapsed)
        hidden = self._collapsed
        self._field.setHidden_(hidden)
        self._collapse.setHidden_(hidden)
        self._send.setHidden_(hidden)
        self._keyboard.setHidden_(not self._collapsed)
        self.layoutBackdrop()
        self.setNeedsDisplay_(True)

    @objc.python_method
    def isCollapsed(self) -> bool:
        return bool(self._collapsed)

    @objc.python_method
    def setText_(self, text):
        try:
            self._field.setStringValue_(str(text or ""))
        except Exception:
            pass

    @objc.python_method
    def focusNow(self):
        try:
            self._field.window().makeFirstResponder_(self._field)
        except Exception:
            pass

    def acceptsFirstMouse_(self, event):
        return True

    def mouseDown_(self, event):
        if not self._collapsed:
            self.focusNow()

    def collapseAction_(self, sender):
        if callable(self._on_toggle):
            self._on_toggle(True)

    def expandAction_(self, sender):
        if callable(self._on_toggle):
            self._on_toggle(False)

    def submit_(self, sender):
        try:
            text = str(self._field.stringValue() or "").strip()
        except Exception:
            text = ""
        if not text:
            return
        try:
            self._field.setStringValue_("")
        except Exception:
            pass
        if callable(self._on_submit):
            try:
                self._on_submit(text)
            except Exception:
                pass

    def control_textView_doCommandBySelector_(self, control, textView, selector):
        try:
            if "insertNewline" in str(selector) or "insertReturn" in str(selector):
                self.submit_(None)
                return True
        except Exception:
            pass
        return False

    def drawRect_(self, dirtyRect):
        # backdrop is a real NSVisualEffectView + GlassSheenView; nothing to paint here
        return


class CallInputPanel(AppKit.NSPanel):
    # AppKit checks -canBecomeKeyWindow / -canBecomeMainWindow on borderless panels (Swift exposes them as
    # canBecomeKey / canBecomeMain; PyObjC must use the Objective-C selector names!)
    def canBecomeKeyWindow(self):
        return True

    def canBecomeMainWindow(self):
        return False


class CallHud(AppKit.NSObject):
    """cncontrol call layout while MCUAAgent runs: top orb + status pill + speech bubble (+ typing input while waiting)."""

    def initWithOnSend_(self, on_send):
        self = objc.super(CallHud, self).init()
        if self is None:
            return None
        self._on_send = on_send
        self._on_orb_click = None
        self.visible = False
        self._mode = "idle"          # waiting | running | done
        self._task = ""
        self._kind = "speaking"
        self._started = 0.0
        self._status_prefix = ""
        self._status_text = ""
        self._orb_panel = None
        self._pill_panel = None
        self._pill_glass = None
        self._pill_width = 200.0
        self._pill_tint_kind = None
        self._bubble_panel = None
        self._typing_panel = None
        self._orb_view = None
        self._pill_view = None
        self._bubble_view = None
        self._typing_view = None
        self._timer = None
        self._typing_collapsed = False
        self._click_through = False
        self._capture_hud = False
        return self

    def setCaptureHud_(self, value):
        """ObjC selector: make HUD panels shareable for system screen recording (NSWindowSharingReadOnly)
        instead of being excluded (NSWindowSharingNone). Default stays excluded so agent screenshots and
        recordings do not include the HUD."""
        try:
            flag = bool(value.boolValue()) if hasattr(value, "boolValue") else bool(value)
        except Exception:
            flag = bool(value)
        self._capture_hud = flag
        sharing = AppKit.NSWindowSharingReadOnly if flag else AppKit.NSWindowSharingNone
        for p in (self._orb_panel, self._pill_panel, self._bubble_panel, self._typing_panel):
            if p is not None:
                try:
                    p.setSharingType_(sharing)
                except Exception:
                    pass

    def setClickThrough_(self, value):
        """ObjC selector (called synchronously from worker via performSelectorOnMainThread) to make all HUD
        panels ignore mouse events while the agent posts synthetic clicks, then restore user interactivity."""
        try:
            flag = bool(value.boolValue()) if hasattr(value, "boolValue") else bool(value)
        except Exception:
            flag = bool(value)
        self._click_through = flag
        for p in (self._orb_panel, self._pill_panel, self._bubble_panel, self._typing_panel):
            if p is not None:
                try:
                    p.setIgnoresMouseEvents_(flag)
                except Exception:
                    pass

    @objc.python_method
    def setOnOrbClick_(self, cb):
        self._on_orb_click = cb

    @objc.python_method
    def _run_main(self, fn, *args):
        try:
            if AppKit.NSThread.isMainThread():
                fn(*args)
            else:
                AppHelper.callAfter(fn, *args)
        except Exception:
            pass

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
    def _panel(self, w: float, h: float, *, interactive: bool, key: bool = False):
        cls = CallInputPanel if key else AppKit.NSPanel
        style = AppKit.NSWindowStyleMaskBorderless
        if not key:
            style |= AppKit.NSWindowStyleMaskNonactivatingPanel
        panel = cls.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, w, h),
            style,
            AppKit.NSBackingStoreBuffered, False)
        panel.setFloatingPanel_(True)
        panel.setBecomesKeyOnlyIfNeeded_(not key)
        panel.setHidesOnDeactivate_(False)
        panel.setLevel_(AppKit.NSStatusWindowLevel)
        panel.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle
        )
        panel.setBackgroundColor_(AppKit.NSColor.clearColor())
        panel.setOpaque_(False)
        panel.setHasShadow_(False)
        panel.setIgnoresMouseEvents_(not interactive)
        panel.setSharingType_(AppKit.NSWindowSharingReadOnly
                              if getattr(self, "_capture_hud", False) else AppKit.NSWindowSharingNone)
        panel.setMovableByWindowBackground_(False)
        panel.setAcceptsMouseMovedEvents_(bool(interactive))
        return panel

    @objc.python_method
    def _ensure_panels(self):
        if self._orb_panel is None:
            self._orb_panel = self._panel(140, 100, interactive=True)
            self._orb_view = OrbHUDView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 140, 100))
            self._orb_view.setLogoText_("M")
            self._orb_view.setClickable_(True)
            self._orb_view.setHoverText_("点击关闭")
            self._orb_view.setOnClick_(self._orb_clicked_dispatch)
            self._orb_panel.setContentView_(self._orb_view)
        if self._pill_panel is None:
            self._pill_panel = self._panel(220, 34, interactive=False)
            glass = AppKit.NSVisualEffectView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 220, 34))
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
            self._pill_view = StatusPillView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 220, 34))
            self._pill_view.setStringValue_("MCUAAgent 等待指令…")
            self._pill_view.setKind_("idle")
            self._pill_view.setActive_(False)
            glass.addSubview_(self._pill_view)
            self._pill_panel.setContentView_(glass)
            self._pill_glass = glass
        if self._bubble_panel is None:
            self._bubble_panel = self._panel(560, 80, interactive=False)
            self._bubble_view = SpeechBubbleView.alloc().initWithFrame_(AppKit.NSMakeRect(20, 0, 520, 80))
            self._bubble_panel.setContentView_(self._bubble_view)
        if self._typing_panel is None:
            self._typing_panel = self._panel(560, 56, interactive=True, key=True)
            self._typing_view = CallTypingView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 560, 56))
            self._typing_view.setOnSubmit_(self._typing_submit)
            self._typing_view.setOnToggle_(self._typing_toggle)
            self._typing_panel.setContentView_(self._typing_view)
            try:
                self._typing_panel.setMovableByWindowBackground_(True)
            except Exception:
                pass
        if getattr(self, "_click_through", False):
            for p in (self._orb_panel, self._pill_panel, self._bubble_panel, self._typing_panel):
                if p is not None:
                    try:
                        p.setIgnoresMouseEvents_(True)
                    except Exception:
                        pass

    @objc.python_method
    def _layout(self):
        if not self.visible:
            return
        scr = self._screen()
        if scr is None:
            return
        frame = scr.frame()
        top = float(frame.origin.y + frame.size.height)
        mid_x = float(frame.origin.x + frame.size.width / 2.0)
        orb_w, orb_h = 140.0, 100.0
        if self._orb_panel is not None:
            self._orb_panel.setFrame_display_(AppKit.NSMakeRect(mid_x - orb_w / 2.0, top - 44.0 - orb_h, orb_w, orb_h), True)
        pill_text = self._status_text_for_display()
        pill_w = float(self._pill_view.preferredWidthForText_(pill_text)) if self._pill_view is not None else 220.0
        pill_h = 34.0
        self._pill_width = pill_w
        pill_top = top - 146.0
        if self._pill_panel is not None:
            pill_rect = AppKit.NSMakeRect(mid_x - pill_w / 2.0, pill_top - pill_h, pill_w, pill_h)
            self._pill_panel.setFrame_display_(pill_rect, True)
            if self._pill_glass is not None:
                self._pill_glass.setFrame_(AppKit.NSMakeRect(0, 0, pill_w, pill_h))
                try:
                    self._pill_glass.layer().setCornerRadius_(pill_h / 2.0)
                except Exception:
                    pass
            if self._pill_view is not None:
                self._pill_view.setFrame_(AppKit.NSMakeRect(0, 0, pill_w, pill_h))
        # speech bubble directly below status pill
        if self._bubble_view is not None and self._bubble_panel is not None:
            text = self._bubble_view.text()
            bw, bh = self._bubble_view.metrics() if text else (0.0, 0.0)
            if bh > 0:
                bh = max(28.0, min(220.0, bh))
                panel_top = pill_top - pill_h - 4.0
                self._bubble_view.setFrame_(AppKit.NSMakeRect(20, 0, 520, bh))
                self._bubble_panel.setFrame_display_(
                    AppKit.NSMakeRect(mid_x - 280.0, panel_top - bh, 560.0, bh), True)
                self._bubble_panel.orderFrontRegardless()
            else:
                self._bubble_panel.orderOut_(None)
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
    def _status_text_for_display(self) -> str:
        if self._mode == "waiting":
            return "MCUAAgent 等待指令…"
        if self._mode == "question":
            return "MCUAAgent 需要补充信息…"
        if self._mode == "running":
            elapsed = int(max(0.0, time.time() - self._started))
            mm, ss = divmod(elapsed, 60)
            task = (self._task or "").strip()
            if len(task) > 24:
                task = task[:24] + "…"
            base = f"MCUAAgent 正在执行 · {mm:02d}:{ss:02d}"
            return f"{base} · {task}" if task else base
        return self._status_text or "MCUAAgent"

    @objc.python_method
    def _refresh_text(self):
        if self._pill_view is not None:
            kind_now = self._kind if self._mode not in ("waiting", "idle") else "idle"
            self._pill_view.setStringValue_(self._status_text_for_display())
            self._pill_view.setKind_(kind_now)
            self._pill_view.setActive_(self._mode in ("running", "question"))
            if self._pill_glass is not None and kind_now != getattr(self, "_pill_tint_kind", None):
                self._pill_tint_kind = kind_now
                rgb = accent_rgb(kind_now)
                try:
                    self._pill_glass.layer().setBackgroundColor_(rgba(rgb[0], rgb[1], rgb[2], 0.18).CGColor())
                except Exception:
                    pass
            if self.visible:
                need_w = float(self._pill_view.preferredWidthForText_(self._status_text_for_display()))
                if abs(need_w - float(self._pill_width or 0.0)) > 0.5:
                    self._layout()

    @objc.python_method
    def _ensure_timer(self):
        if self._timer is None:
            self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                0.5, self, "tick:", None, True)

    def tick_(self, timer):
        if not self.visible:
            return
        self._refresh_text()

    @objc.python_method
    def _orb_clicked(self):
        if callable(self._on_orb_click):
            try:
                self._on_orb_click()
            except Exception:
                pass

    @objc.python_method
    def _orb_clicked_dispatch(self):
        self._run_main(self._orb_clicked)

    @objc.python_method
    def _typing_submit(self, text):
        text = str(text or "").strip()
        if not text:
            return
        if callable(self._on_send):
            try:
                self._on_send(text)
            except Exception:
                pass

    @objc.python_method
    def _typing_toggle(self, collapsed):
        try:
            self._run_main(self._set_typing_collapsed_main, bool(collapsed))
        except Exception:
            pass

    @objc.python_method
    def _set_typing_collapsed_main(self, collapsed: bool):
        if self._typing_panel is None or self._typing_view is None:
            return
        self._typing_collapsed = bool(collapsed)
        self._typing_view.setCollapsed_(self._typing_collapsed)
        try:
            self._typing_panel.orderOut_(None)
        except Exception:
            pass
        self._layout()
        self._typing_panel.orderFrontRegardless()
        if not self._typing_collapsed:
            _activate_app()
            self._typing_panel.makeKeyAndOrderFront_(None)
            self._typing_view.focusNow()
            try:
                AppHelper.callLater(0.05, self._focus_typing)
            except Exception:
                pass

    # ---------------------------------------------------------------- public API (Python)
    @objc.python_method
    def isVisible(self) -> bool:
        return bool(self.visible)

    @objc.python_method
    def show_waiting(self, initial_text: str = ""):
        try:
            AppHelper.callLater(0.05, self._show_waiting_main, initial_text)
        except Exception:
            self._run_main(self._show_waiting_main, initial_text)

    @objc.python_method
    def _focus_typing(self):
        if not self.visible or self._typing_panel is None:
            return
        _activate_app()
        try:
            self._typing_panel.orderFrontRegardless()
            self._typing_panel.makeKeyAndOrderFront_(None)
            self._typing_view.focusNow()
            self._typing_panel.makeFirstResponder_(self._typing_view._field)
        except Exception:
            pass

    @objc.python_method
    def _show_waiting_main(self, initial_text: str = ""):
        self._ensure_panels()
        self.visible = True
        self._mode = "waiting"
        self._task = ""
        self._kind = "idle"
        self._started = time.time()
        self._orb_view.setKind_("idle")
        self._orb_view.setActive_(False)
        self._orb_view.setHoverText_("点击关闭")
        self._pill_view.setKind_("idle")
        self._pill_view.setActive_(False)
        self._bubble_view.setText_("")
        self._typing_collapsed = False
        self._typing_view.setCollapsed_(False)
        self._typing_view.setText_(initial_text or "")
        self._layout()
        self._bubble_panel.orderFrontRegardless()
        self._pill_panel.orderFrontRegardless()
        self._orb_panel.orderFrontRegardless()
        self._typing_panel.orderFrontRegardless()
        _activate_app()
        self._typing_panel.makeKeyAndOrderFront_(None)
        self._typing_view.focusNow()
        try:
            AppHelper.callLater(0.08, self._focus_typing)
        except Exception:
            pass
        self._refresh_text()
        self._ensure_timer()

    @objc.python_method
    def show_question(self, question: str):
        """Planner needs clarification: show question in the AI bubble and keep the input focused for the answer."""
        self._run_main(self._show_question_main, str(question or "请补充更具体的任务信息"))

    @objc.python_method
    def _show_question_main(self, question: str):
        self._ensure_panels()
        self.visible = True
        self._mode = "question"
        self._task = ""
        self._kind = "thinking"
        self._started = time.time()
        self._orb_view.setKind_("thinking")
        self._orb_view.setActive_(True)
        self._orb_view.setHoverText_("点击关闭")
        self._pill_view.setKind_("thinking")
        self._pill_view.setActive_(True)
        self._bubble_view.setText_(str(question or "请补充更具体的任务信息"))
        self._typing_collapsed = False
        self._typing_view.setCollapsed_(False)
        self._typing_view.setText_("")
        self._layout()
        self._bubble_panel.orderFrontRegardless()
        self._pill_panel.orderFrontRegardless()
        self._orb_panel.orderFrontRegardless()
        self._typing_panel.orderFrontRegardless()
        _activate_app()
        try:
            self._typing_panel.makeKeyAndOrderFront_(None)
            self._typing_view.focusNow()
            self._typing_panel.makeFirstResponder_(self._typing_view._field)
        except Exception:
            pass
        try:
            AppHelper.callLater(0.08, self._focus_typing)
        except Exception:
            pass
        self._refresh_text()
        self._ensure_timer()

    @objc.python_method
    def show_running(self, task: str = "", kind: str = "speaking", bubble: Optional[str] = None):
        self._run_main(self._show_running_main, task, kind, bubble)

    @objc.python_method
    def _show_running_main(self, task="", kind="speaking", bubble=None):
        self._ensure_panels()
        first_show = not self.visible
        prev_mode = self._mode
        self.visible = True
        self._mode = "running"
        self._task = str(task or "")
        self._kind = str(kind or "speaking")
        self._started = time.time()
        if bubble is not None:
            self._bubble_view.setText_(bubble)
        elif first_show or prev_mode in ("waiting", "idle", "question"):
            self._bubble_view.setText_("")
        self._orb_view.setKind_(self._kind)
        self._orb_view.setActive_(True)
        self._orb_view.setHoverText_("点击停止")
        self._pill_view.setKind_(self._kind)
        self._pill_view.setActive_(True)
        # Keep the input capsule in whatever expanded/collapsed state the user left it; only resign its
        # key-window/focus so keyboard input (cmd+v, typing, Return) goes back to the controlled app.
        if self._typing_panel is not None:
            try:
                self._typing_panel.orderOut_(None)
            except Exception:
                pass
        self._layout()
        self._pill_panel.orderFrontRegardless()
        self._orb_panel.orderFrontRegardless()
        if self._bubble_view is not None and self._bubble_view.text():
            self._bubble_panel.orderFrontRegardless()
        if self._typing_panel is not None:
            self._typing_panel.orderFrontRegardless()
        try:
            AppKit.NSApp.deactivate()
        except Exception:
            pass
        self._refresh_text()
        self._ensure_timer()

    @objc.python_method
    def set_kind(self, kind: str):
        self._run_main(self._set_kind_main, kind)

    @objc.python_method
    def _set_kind_main(self, kind: str):
        if not self.visible or self._mode != "running":
            return
        self._kind = str(kind or "speaking")
        if self._orb_view is not None:
            self._orb_view.setKind_(self._kind)
        if self._pill_view is not None:
            self._pill_view.setKind_(self._kind)

    @objc.python_method
    def set_bubble(self, text: str):
        self._run_main(self._set_bubble_main, text)

    @objc.python_method
    def _set_bubble_main(self, text: str):
        if not self.visible or self._bubble_view is None:
            return
        self._bubble_view.setText_(text)
        self._layout()

    @objc.python_method
    def set_done(self, state: str, text: str, bubble: Optional[str] = None):
        self._run_main(self._set_done_main, state, text, bubble, False)

    @objc.python_method
    def show_done(self, state: str, text: str, bubble: Optional[str] = None):
        self._run_main(self._set_done_main, state, text, bubble, True)

    @objc.python_method
    def _set_done_main(self, state: str, text: str, bubble=None, force_show: bool = False):
        if not self.visible:
            if not force_show:
                return
            self._ensure_panels()
            self.visible = True
            self._bubble_panel.orderFrontRegardless()
            self._pill_panel.orderFrontRegardless()
            self._orb_panel.orderFrontRegardless()
            if self._typing_panel is not None:
                self._typing_panel.orderFrontRegardless()
        self._mode = "done"
        self._status_text = str(text or "")
        self._kind = {
            "SUCCESS": "success", "DRY_DONE": "success", "FAILED": "error", "ERROR": "error",
            "PAUSED": "thinking", "ABORTED": "busy",
        }.get(str(state), "idle")
        if self._orb_view is not None:
            self._orb_view.setKind_(self._kind)
            self._orb_view.setActive_(False)
            self._orb_view.setHoverText_("点击关闭")
        if self._pill_view is not None:
            self._pill_view.setKind_(self._kind)
            self._pill_view.setActive_(False)
        if bubble is not None and self._bubble_view is not None:
            self._bubble_view.setText_(bubble)
        self._layout()
        if self._typing_panel is not None:
            self._typing_panel.orderFrontRegardless()
        self._refresh_text()

    @objc.python_method
    def hide(self):
        self._run_main(self._hide_main)

    @objc.python_method
    def _hide_main(self):
        self.visible = False
        self._mode = "idle"
        self._click_through = False
        if self._timer is not None:
            try:
                self._timer.invalidate()
            except Exception:
                pass
            self._timer = None
        for p in (self._orb_panel, self._pill_panel, self._bubble_panel, self._typing_panel):
            if p is not None:
                try:
                    p.orderOut_(None)
                except Exception:
                    pass
