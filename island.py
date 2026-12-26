#!/usr/bin/env python3
"""Dynamic Island top-center overlay for Jarvis (GTK4 + gtk4-layer-shell)."""
from ctypes import CDLL
import json
import math
import os
import signal
import socket
import threading
import time

# Must load BEFORE importing gi / Gtk so layer-shell wraps libwayland-client correctly
CDLL("libgtk4-layer-shell.so")

import gi  # noqa: E402

gi.require_version("Gtk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
from gi.repository import Gdk, GLib, Gtk, Gtk4LayerShell as LayerShell  # noqa: E402

SOCK_PATH = os.environ.get("JARVIS_SOCK", "/tmp/jarvis_island.sock")

CSS = b"""
window, window.background {
    background-color: transparent;
}
.island {
    background-color: rgba(12, 12, 15, 0.94);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 999px;
    padding: 8px 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.55);
    min-width: 190px;
}
.island.listening {
    border-color: rgba(74, 222, 128, 0.55);
}
.island.thinking {
    border-color: rgba(96, 165, 250, 0.55);
}
.island.speaking {
    border-color: rgba(192, 132, 252, 0.55);
}
.island.done {
    border-color: rgba(250, 204, 21, 0.55);
}
.island.error {
    border-color: rgba(248, 113, 113, 0.65);
}
.island-label {
    color: #f4f4f5;
    font-family: "Inter", "JetBrains Mono", "Cantarell", sans-serif;
    font-size: 13px;
    font-weight: 600;
}
.island-dot {
    min-width: 8px;
    min-height: 8px;
    border-radius: 999px;
    background-color: #4ade80;
}
.island.thinking .island-dot { background-color: #60a5fa; }
.island.speaking .island-dot { background-color: #c084fc; }
.island.done .island-dot     { background-color: #facc15; }
.island.error .island-dot    { background-color: #f87171; }
"""

STATE_CLASSES = ("listening", "thinking", "speaking", "done", "error")
STATE_COLORS = {
    "listening": (0.29, 0.87, 0.50),
    "thinking": (0.38, 0.65, 0.98),
    "speaking": (0.75, 0.52, 0.99),
    "done": (0.98, 0.80, 0.08),
    "error": (0.97, 0.44, 0.44),
}


class JarvisIsland(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="dev.jarvis.island")
        self.state = "idle"
        self.target_level = 0.0
        self.bars = [0.16] * 5
        self.hide_timer_id = None
        self.anim_timer_id = None
        self.win = None
        self.srv = None
        self._stopping = False

    def do_activate(self):
        # Keep Gtk.Application alive even while the island window is hidden
        self.hold()

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(),
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

        self.win = Gtk.Window(application=self)
        self.win.set_default_size(1, 1)
        self.win.set_decorated(False)

        LayerShell.init_for_window(self.win)
        LayerShell.set_namespace(self.win, "jarvis-island")
        LayerShell.set_layer(self.win, LayerShell.Layer.OVERLAY)
        LayerShell.set_anchor(self.win, LayerShell.Edge.TOP, True)
        LayerShell.set_margin(self.win, LayerShell.Edge.TOP, 10)
        LayerShell.set_exclusive_zone(self.win, -1)
        LayerShell.set_keyboard_mode(self.win, LayerShell.KeyboardMode.NONE)

        self.revealer = Gtk.Revealer()
        self.revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
        self.revealer.set_transition_duration(200)
        self.revealer.set_reveal_child(False)

        self.pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.pill.add_css_class("island")
        self.pill.set_valign(Gtk.Align.CENTER)

        dot = Gtk.Box()
        dot.add_css_class("island-dot")
        dot.set_valign(Gtk.Align.CENTER)

        self.wave = Gtk.DrawingArea()
        self.wave.set_content_width(28)
        self.wave.set_content_height(18)
        self.wave.set_draw_func(self._draw_wave)

        self.label = Gtk.Label(label="Listening…")
        self.label.add_css_class("island-label")
        self.label.set_ellipsize(3)  # Pango.EllipsizeMode.END
        self.label.set_max_width_chars(48)

        self.pill.append(dot)
        self.pill.append(self.wave)
        self.pill.append(self.label)
        self.revealer.set_child(self.pill)
        self.win.set_child(self.revealer)

        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self._on_quit_signal)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self._on_quit_signal)

        threading.Thread(target=self._socket_server, daemon=True).start()

    def _on_quit_signal(self):
        self._cleanup_socket()
        self.release()
        self.quit()
        return GLib.SOURCE_REMOVE

    def _cleanup_socket(self):
        self._stopping = True
        if self.srv is not None:
            try:
                self.srv.close()
            except OSError:
                pass
            self.srv = None
        if os.path.exists(SOCK_PATH):
            try:
                os.remove(SOCK_PATH)
            except OSError:
                pass

    def _draw_wave(self, _area, cr, width, height):
        r, g, b = STATE_COLORS.get(self.state, (0.9, 0.9, 0.9))
        cr.set_source_rgb(r, g, b)
        cr.set_line_width(3.0)
        cr.set_line_cap(1)  # CAIRO_LINE_CAP_ROUND

        cy = height / 2.0
        gap = width / 5.0
        for i, level in enumerate(self.bars):
            x = gap * i + gap / 2.0
            half = max(2.0, level * (height * 0.42))
            cr.move_to(x, cy - half)
            cr.line_to(x, cy + half)
            cr.stroke()

    def _tick_animation(self):
        if self.state == "idle":
            self.anim_timer_id = None
            return GLib.SOURCE_REMOVE

        t = time.monotonic()
        for i in range(5):
            if self.state == "listening":
                wobble = 0.7 + 0.3 * math.sin(t * 9.0 + i * 1.1)
                target = max(0.16, min(1.0, self.target_level * 2.2 * wobble))
            elif self.state in ("thinking", "speaking"):
                speed = 7.0 if self.state == "thinking" else 11.0
                target = 0.25 + 0.55 * abs(math.sin(t * speed + i * 0.75))
            else:
                target = 0.18
            self.bars[i] += (target - self.bars[i]) * 0.35

        self.wave.queue_draw()
        return GLib.SOURCE_CONTINUE

    def _cancel_hide_timer(self):
        if self.hide_timer_id is not None:
            GLib.source_remove(self.hide_timer_id)
            self.hide_timer_id = None

    def _auto_hide(self):
        self.hide_timer_id = None
        self._apply_event({"state": "idle"})
        return GLib.SOURCE_REMOVE

    def _hide_window(self):
        self.hide_timer_id = None
        if self.state == "idle":
            self.win.set_visible(False)
        return GLib.SOURCE_REMOVE

    def _apply_event(self, payload):
        new_state = payload.get("state", "idle")
        text = payload.get("text")
        ttl_ms = payload.get("ttl_ms")

        if "level" in payload:
            self.target_level = float(payload["level"])
        if text is not None:
            self.label.set_text(str(text))

        # Fast path: level/text update without switching state
        if new_state == self.state:
            if ttl_ms:
                self._cancel_hide_timer()
                self.hide_timer_id = GLib.timeout_add(int(ttl_ms), self._auto_hide)
            return GLib.SOURCE_REMOVE

        self._cancel_hide_timer()
        for cls in STATE_CLASSES:
            self.pill.remove_css_class(cls)

        self.state = new_state
        if new_state == "idle":
            self.revealer.set_reveal_child(False)
            self.hide_timer_id = GLib.timeout_add(230, self._hide_window)
            return GLib.SOURCE_REMOVE

        self.pill.add_css_class(new_state)
        if not self.win.get_visible():
            self.win.present()
            GLib.idle_add(self.revealer.set_reveal_child, True)
        else:
            self.revealer.set_reveal_child(True)

        if self.anim_timer_id is None:
            self.anim_timer_id = GLib.timeout_add(33, self._tick_animation)

        if ttl_ms:
            self.hide_timer_id = GLib.timeout_add(int(ttl_ms), self._auto_hide)
        return GLib.SOURCE_REMOVE

    def _socket_server(self):
        if os.path.exists(SOCK_PATH):
            try:
                os.remove(SOCK_PATH)
            except OSError:
                pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(SOCK_PATH)
        os.chmod(SOCK_PATH, 0o600)
        srv.listen(8)
        self.srv = srv
        while not self._stopping:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                buf = b""
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        try:
                            data = json.loads(line.decode("utf-8"))
                            GLib.idle_add(self._apply_event, data)
                        except (ValueError, UnicodeDecodeError):
                            pass


if __name__ == "__main__":
    app = JarvisIsland()
    try:
        app.run(None)
    finally:
        app._cleanup_socket()
