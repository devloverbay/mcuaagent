"""cncontrol-style call-animation HUD components for the MCUAAgent GUI.

Ported from `~/InnoPt/cncontrol/tools/hud_ui.swift` into pure PyObjC/AppKit drawing:
- breathing orb with radial accent glow
- two expanding pulse rings (mic-level aware when listening)
- two counter-rotating angular-gradient orbit arcs
- frosted glass disc with glossy specular highlight
- shimmer sweep while thinking/speaking
- active status dot
- hover -> red stop/hang-up state with hint capsule
- floating borderless non-activating panel (excluded from screen capture via sharingType=None)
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

# palette copied from cncontrol HudColors
RED = (1.00, 0.32, 0.26)
MAGENTA = (0.72, 0.28, 0.98)
VIOLET = (0.48, 0.30, 1.00)
BLUE = (0.20, 0.44, 1.00)
CYAN = (0.18, 0.80, 1.00)
GREEN = (0.22, 0.83, 0.52)
AMBER = (1.00, 0.68, 0.22)
ORBIT = [RED, MAGENTA, VIOLET, BLUE, CYAN, RED]
HOVER_ORBIT = [(1.00, 0.52, 0.48), (0.86, 0.12, 0.28), (1.00, 0.48, 0.42), (0.86, 0.12, 0.28)]


def rgba(r: float, g: float, b: float, a: float = 1.0):
    return AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(float(r), float(g), float(b), float(a))


def accent_rgb(kind: str) -> tuple[float, float, float]:
    return {
        "listening": GREEN,
        "speaking": BLUE,
        "thinking": AMBER,
        "busy": (0.72, 0.72, 0.72),
        "success": GREEN,
        "error": RED,
        "failed": RED,
        "idle": (0.42, 0.54, 0.98),
    }.get(kind, BLUE)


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
        if self._clickable and self._active:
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
        if self._clickable and self._active and callable(self._on_click):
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
            font = AppKit.NSFont.systemFontOfSize_weight_(28.0 * scale, 0.45)
            self._draw_centered_text(self._logo_text, AppKit.NSMakeRect(cx - 34 * scale, disc_cy - 21 * scale,
                                                                       68 * scale, 42 * scale),
                                     font, rgba(0.93, 0.97, 1.0, 0.96))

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
                    rgba(1, 1, 1, 0.0), rgba(1, 1, 1, 0.88), rgba(*CYAN, 0.58), rgba(1, 1, 1, 0.0)])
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

        # ---- hover hint capsule ("点击停止")
        if hovered:
            hint_text = "点击停止"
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
    """Frosted capsule status pill with glowing animated dot and truncating text."""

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

    def drawRect_(self, dirtyRect):
        b = self.bounds()
        w, h = b.size.width, b.size.height
        if w <= 2 or h <= 2:
            return
        t = self.time_now()
        kind = self._kind or "idle"
        rgb = accent_rgb(kind)
        accent = rgba(*rgb, 1.0)
        capsule = AppKit.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(
            AppKit.NSMakeRect(0.5, 0.5, w - 1.0, h - 1.0), h / 2.0, h / 2.0)
        try:
            AppKit.NSGraphicsContext.saveGraphicsState()
            sh = AppKit.NSShadow.alloc().init()
            sh.setShadowOffset_(AppKit.NSMakeSize(0.0, -4.0))
            sh.setShadowBlurRadius_(10.0)
            sh.setShadowColor_(rgba(0, 0, 0, 0.24))
            sh.set()
            cap_grad = AppKit.NSGradient.alloc().initWithColors_([
                rgba(0.22, 0.26, 0.38, 0.82), rgba(0.10, 0.12, 0.19, 0.84)])
            cap_grad.drawInBezierPath_angle_(capsule, 90.0)
            AppKit.NSGraphicsContext.restoreGraphicsState()
            capsule.setLineWidth_(0.8)
            rgba(1, 1, 1, 0.16).setStroke()
            capsule.stroke()
        except Exception:
            rgba(0.14, 0.17, 0.26, 0.85).setFill()
            capsule.fill()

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
            # glow
            glow = AppKit.NSBezierPath.bezierPathWithOvalInRect_(
                AppKit.NSMakeRect(dot_x - dot_r - 3.0, dot_y - dot_r - 3.0,
                                  (dot_r + 3.0) * 2.0, (dot_r + 3.0) * 2.0))
            accent.colorWithAlphaComponent_(0.22 * max(0.0, dot_a)).setFill()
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
                AppKit.NSForegroundColorAttributeName: rgba(0.96, 0.97, 1.0, 0.94),
                AppKit.NSParagraphStyleAttributeName: ps,
            }
            ns = AppKit.NSString.stringWithString_(text)
            size = ns.sizeWithAttributes_(attrs)
            th = float(size.height)
            rect = AppKit.NSMakeRect(tx, (h - th) / 2.0 - 0.5, tw, th + 1.0)
            ns.drawInRect_withAttributes_(rect, attrs)
        except Exception:
            pass


def make_hud_button(title: str, target, action, frame, *, style: str = "primary", font_size: float = 12.5):
    btn = HudButton.alloc().initWithFrame_(frame)
    btn.setTitle_(title or "")
    btn.setTarget_(target)
    btn.setAction_(action)
    btn.setButtonType_(AppKit.NSButtonTypeMomentaryChange)
    btn.setBordered_(False)
    btn.setFocusRingType_(AppKit.NSFocusRingTypeNone)
    btn._style = style
    btn._font_size = float(font_size)
    btn._hovered = False
    btn._tracking = None
    try:
        btn.setWantsLayer_(True)
        btn.layer().setMasksToBounds_(False)
    except Exception:
        pass
    return btn


class HudButton(AppKit.NSButton):
    """Modern capsule button (primary blue-violet, red stop, translucent secondary)."""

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
                c1 = (0.28 + 0.06 * hover, 0.50 + 0.05 * hover, 1.00)
                c2 = (0.52 + 0.05 * hover, 0.34, 1.00)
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


class FloatingHud(AppKit.NSObject):
    """Top-center floating orb + status pill shown while a task is running (cncontrol call HUD)."""

    def initWithOnStop_(self, on_stop):
        self = objc.super(FloatingHud, self).init()
        if self is None:
            return None
        self._on_stop = on_stop
        self._screen_provider: Optional[Callable[[], object]] = None
        self.visible = False
        self._orb_panel = None
        self._pill_panel = None
        self._orb_view = None
        self._pill_view = None
        self._timer = None
        self._started = 0.0
        self._task = ""
        self._kind = "speaking"
        self._status_prefix = "MCUAAgent 正在执行"
        return self

    def setScreenProvider_(self, fn):
        self._screen_provider = fn
        if self.visible:
            self._position()

    @objc.python_method
    def _screen(self):
        try:
            scr = self._screen_provider() if callable(self._screen_provider) else None
            if scr is not None:
                return scr
        except Exception:
            pass
        try:
            scr = AppKit.NSScreen.mainScreen()
            if scr is not None:
                return scr
            screens = AppKit.NSScreen.screens()
            return screens[0] if screens else None
        except Exception:
            return None

    @objc.python_method
    def _panel(self, w: float, h: float, *, interactive: bool):
        panel = AppKit.NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            AppKit.NSMakeRect(0, 0, w, h),
            AppKit.NSWindowStyleMaskBorderless | AppKit.NSWindowStyleMaskNonactivatingPanel,
            AppKit.NSBackingStoreBuffered, False)
        panel.setFloatingPanel_(True)
        panel.setBecomesKeyOnlyIfNeeded_(True)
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
        panel.setSharingType_(AppKit.NSWindowSharingNone)  # keep orb/pill out of screenshots sent to the model
        panel.setMovableByWindowBackground_(False)
        panel.setAcceptsMouseMovedEvents_(bool(interactive))
        return panel

    @objc.python_method
    def _ensure_panels(self):
        if self._orb_panel is None:
            self._orb_panel = self._panel(140, 100, interactive=True)
            self._orb_view = OrbHUDView.alloc().initWithFrame_(AppKit.NSMakeRect(0, 0, 140, 100))
            self._orb_view.setLogoText_("M")
            self._orb_view.setActive_(True)
            self._orb_view.setClickable_(True)
            self._orb_view.setOnClick_(self._do_stop)
            self._orb_panel.setContentView_(self._orb_view)
        if self._pill_panel is None:
            self._pill_panel = self._panel(560, 38, interactive=False)
            self._pill_view = StatusPillView.alloc().initWithFrame_(AppKit.NSMakeRect(20, 3, 520, 32))
            self._pill_view.setActive_(True)
            self._pill_view.setStringValue_("MCUAAgent 正在执行")
            self._pill_view.setKind_("speaking")
            self._pill_panel.setContentView_(self._pill_view)

    @objc.python_method
    def _do_stop(self):
        if callable(self._on_stop):
            try:
                self._on_stop()
            except Exception:
                pass

    @objc.python_method
    def _position(self):
        if self._orb_panel is None or self._pill_panel is None:
            return
        scr = self._screen()
        if scr is None:
            return
        frame = scr.frame()
        top = float(frame.origin.y + frame.size.height)
        mid_x = float(frame.origin.x + frame.size.width / 2.0)
        orb_w, orb_h = 140.0, 100.0
        self._orb_panel.setFrame_display_(AppKit.NSMakeRect(mid_x - orb_w / 2.0, top - 44.0 - orb_h, orb_w, orb_h), True)
        pill_w, pill_h = 560.0, 38.0
        self._pill_panel.setFrame_display_(AppKit.NSMakeRect(mid_x - pill_w / 2.0, top - 146.0 - pill_h, pill_w, pill_h), True)

    @objc.python_method
    def _status_text(self) -> str:
        elapsed = int(max(0.0, time.time() - self._started))
        mm, ss = divmod(elapsed, 60)
        task = (self._task or "").strip()
        if len(task) > 24:
            task = task[:24] + "…"
        base = f"{self._status_prefix} · {mm:02d}:{ss:02d}"
        return f"{base} · {task}" if task else base

    @objc.python_method
    def _refresh_text(self):
        if self._pill_view is not None:
            self._pill_view.setStringValue_(self._status_text())
            self._pill_view.setKind_(self._kind)
            self._pill_view.setActive_(True)
        if self._orb_view is not None:
            self._orb_view.setKind_(self._kind)
            self._orb_view.setActive_(True)

    def tick_(self, timer):
        if not self.visible:
            return
        self._refresh_text()

    @objc.python_method
    def show(self, task: str = "", kind: str = "speaking", prefix: str = "MCUAAgent 正在执行"):
        AppHelper.callAfter(self._show_main, task, kind, prefix)

    @objc.python_method
    def _show_main(self, task, kind, prefix):
        self._ensure_panels()
        self.visible = True
        self._task = str(task or "")
        self._kind = str(kind or "speaking")
        self._status_prefix = str(prefix or "MCUAAgent 正在执行")
        self._started = time.time()
        self._refresh_text()
        self._position()
        self._orb_panel.orderFrontRegardless()
        self._pill_panel.orderFrontRegardless()
        if self._timer is None:
            self._timer = AppKit.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                0.5, self, "tick:", None, True)

    @objc.python_method
    def update(self, kind: Optional[str] = None, task: Optional[str] = None, status_text: Optional[str] = None):
        AppHelper.callAfter(self._update_main, kind, task, status_text)

    @objc.python_method
    def _update_main(self, kind, task, status_text):
        if not self.visible:
            return
        if kind:
            self._kind = str(kind)
        if task is not None:
            self._task = str(task)
        if status_text:
            self._status_prefix = str(status_text)
        self._refresh_text()

    @objc.python_method
    def hide(self):
        AppHelper.callAfter(self._hide_main)

    @objc.python_method
    def _hide_main(self):
        self.visible = False
        if self._timer is not None:
            try:
                self._timer.invalidate()
            except Exception:
                pass
            self._timer = None
        for p in (self._orb_panel, self._pill_panel):
            if p is not None:
                try:
                    p.orderOut_(None)
                except Exception:
                    pass
