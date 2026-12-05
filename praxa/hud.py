"""Shows the probe-force display in the Kit viewer.

The picture comes from :mod:`praxa.hud_render`; this module only puts it on screen, as an
overlay in the top-left corner of the viewport (so it is in the livestream next to the
probe), or in a small window of its own when there is no viewport to overlay.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from praxa.hud_render import HEIGHT, WIDTH, HudState, render_hud

logger = logging.getLogger("praxa.hud")

_OVERLAY_FRAME = "praxa_force_hud"
_MARGIN_LEFT = 16
_MARGIN_TOP = 44  # clears the viewport's own menu row


def capture_viewer(path: str | Path) -> bool:
    """Save a picture of the whole viewer, overlays included, when the next frame is drawn.

    Returns whether the capture was requested; the file appears a frame or two later.
    """
    try:
        import omni.kit.renderer.capture  # noqa: PLC0415 - needs a running Kit

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        omni.kit.renderer.capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(str(path))
        return True
    except Exception:  # noqa: BLE001 - a missing capture extension must not stop the scan
        logger.warning("could not capture the viewer", exc_info=True)
        return False


class ForceHud:
    """The force display. Call :meth:`show` whenever the state may have changed."""

    def __init__(self) -> None:
        from omni import ui  # noqa: PLC0415 - needs a running Kit

        self._ui = ui
        self._provider = ui.ByteImageProvider()
        self._last: HudState | None = None
        self._window: Any = None
        self._frame: Any = None
        self.placement = self._build()

    def _build(self) -> str:
        ui = self._ui
        viewport_window = None
        try:
            from omni.kit.viewport.utility import get_active_viewport_window  # noqa: PLC0415

            viewport_window = get_active_viewport_window()
        except Exception:  # noqa: BLE001 - fall back to a separate window
            logger.info("no viewport window to overlay; using a separate window", exc_info=True)
        if viewport_window is not None:
            self._frame = viewport_window.get_frame(_OVERLAY_FRAME)
            with self._frame, ui.VStack():
                ui.Spacer(height=_MARGIN_TOP)
                with ui.HStack(height=HEIGHT):
                    ui.Spacer(width=_MARGIN_LEFT)
                    ui.ImageWithProvider(self._provider, width=WIDTH, height=HEIGHT)
                    ui.Spacer()
                ui.Spacer()
            return "viewport overlay"
        self._window = ui.Window("Probe force", width=WIDTH + 30, height=HEIGHT + 50)
        with self._window.frame:
            ui.ImageWithProvider(self._provider, width=WIDTH, height=HEIGHT)
        return "window"

    def show(self, state: HudState) -> bool:
        """Draw ``state`` if it differs visibly from what is on screen. Returns whether it redrew."""
        state = state.quantized()
        if state == self._last:
            return False
        self._provider.set_data_array(render_hud(state), [WIDTH, HEIGHT])
        self._last = state
        return True

    def close(self) -> None:
        try:
            if self._frame is not None:
                self._frame.clear()
            if self._window is not None:
                self._window.visible = False
        except Exception:  # noqa: BLE001 - Kit may already be shutting down
            pass
        self._frame = None
        self._window = None
