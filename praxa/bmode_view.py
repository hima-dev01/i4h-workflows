"""Shows the B-mode panel in the Kit viewer.

The picture comes from :mod:`praxa.bmode_panel`; this module puts it in a window of its own,
docked beside the Stage panel on the right of the viewer so that it does not cover the scene.
The window is in the livestream like every other part of the viewer, and can be dragged out
and resized there.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from praxa.bmode_panel import HEIGHT, WIDTH

logger = logging.getLogger("praxa.bmode")

WINDOW_TITLE = "Ultrasound"
#: The viewer panel the window is docked with.
DOCK_WITH = "Stage"
_BACKGROUND = 0xFF191919  # the panel's surface colour, as omni.ui writes it (alpha, blue, green, red)


class BModeWindow:
    """The ultrasound image window. Call :meth:`show` with a new panel image whenever there is one."""

    def __init__(self) -> None:
        from omni import ui  # noqa: PLC0415 - needs a running Kit

        self._provider = ui.ByteImageProvider()
        self._window: Any = ui.Window(WINDOW_TITLE, width=WIDTH + 24, height=HEIGHT + 48)
        with self._window.frame, ui.ZStack():
            ui.Rectangle(style={"background_color": _BACKGROUND})
            ui.ImageWithProvider(self._provider, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
        self.placement = "a window of its own"
        try:
            self._window.deferred_dock_in(DOCK_WITH, ui.DockPolicy.CURRENT_WINDOW_IS_ACTIVE)
            self.placement = f"a window docked with the {DOCK_WITH} panel"
        except Exception:  # noqa: BLE001 - a viewer without that panel keeps the floating window
            logger.info("could not dock the ultrasound window", exc_info=True)

    def show(self, panel: np.ndarray) -> None:
        """Display ``panel``, an RGBA image of ``HEIGHT`` x ``WIDTH`` pixels."""
        self._provider.set_data_array(panel, [panel.shape[1], panel.shape[0]])

    def close(self) -> None:
        try:
            if self._window is not None:
                self._window.visible = False
        except Exception:  # noqa: BLE001 - Kit may already be shutting down
            pass
        self._window = None
