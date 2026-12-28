# meikipop/screenshot/screenmanager.py
import logging
import threading
import time

from PIL import Image

from meikipop.config.config import config, IS_WAYLAND
from meikipop.gui.region_selector import RegionSelector

if IS_WAYLAND:
    from . import wayland_mss_shim

    mss = wayland_mss_shim.MSSModuleShim()
else:
    import mss

logger = logging.getLogger(__name__)  # Get the logger


# todo doesnt work when monitors change
class ScreenManager(threading.Thread):
    def __init__(self, shared_state, input_loop):
        super().__init__(daemon=True, name="ScreenManager")
        self.shared_state = shared_state
        self.monitor = None
        self.last_ocr_put_time = 0.0
        self.last_screenshot = None
        self.last_mouse_pos = None
        self.input_loop = input_loop
        self._sct = None
        self._cursor_mode = False
        if config.scan_region == "cursor":
            self.set_scan_cursor()
        elif config.scan_region == "region":
            self.set_scan_region()
        else:
            try:
                screen_idx = int(config.scan_region)
                self.set_scan_screen(screen_idx)
            except (ValueError, IndexError):
                logger.warning(f"Invalid screen '{config.scan_region}' in config, defaulting to screen 1.")
                self.set_scan_screen(1)

    def run(self):
        logger.debug("Screenshot thread started.")
        try:
            while self.shared_state.running:
                try:
                    if config.auto_scan_mode and not config.is_enabled:
                        logger.debug(f"paused while auto mode")
                        self._sleep_and_handle_loop_exit(1)
                        continue
                    self.shared_state.screenshot_trigger_event.wait()
                    self.shared_state.screenshot_trigger_event.clear()
                    if not self.shared_state.running: break
                    logger.debug("Screenshot: Triggered!")

                    # prevent multiple ocr runs during auto_scan_interval_seconds
                    seconds_since_last_ocr = time.perf_counter() - self.last_ocr_put_time
                    if config.auto_scan_mode and seconds_since_last_ocr < config.auto_scan_interval_seconds:
                        logger.debug(
                            f"...{seconds_since_last_ocr:.2f}s since last ocr, sleeping for another {config.auto_scan_interval_seconds - seconds_since_last_ocr:.2f}s")
                        self._sleep_and_handle_loop_exit(config.auto_scan_interval_seconds - seconds_since_last_ocr)
                        continue

                    # prevent ocr runs without mouse movements for auto-on-mouse-move mode
                    if config.auto_scan_mode and config.auto_scan_on_mouse_move and self.last_mouse_pos == self.input_loop.get_mouse_pos():
                        continue
                    self.last_mouse_pos = self.input_loop.get_mouse_pos()

                    logger.debug("screenmanager acquiring lock...")
                    with self.shared_state.screen_lock:
                        logger.debug("...successfully acquired lock by screenmanager")
                        start_time = time.perf_counter()
                        screenshot = self.take_screenshot()
                    logger.debug("...successfully released lock by screenmanager")
                    processing_duration = time.perf_counter() - start_time
                    logger.debug(f"Screenshot {screenshot.size} complete in {processing_duration:.2f}s")

                    if self.last_screenshot and self.last_screenshot.raw == screenshot.raw:
                        logger.debug(f"Screen content didnt change... skipping ocr")
                        self._sleep_and_handle_loop_exit(max(0.25, config.auto_scan_interval_seconds))
                        continue

                    self.last_screenshot = screenshot
                    self.last_mouse_pos = self.input_loop.get_mouse_pos()
                    img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
                    if self.monitor:
                        img.info["scan_geometry"] = (
                            self.monitor["left"],
                            self.monitor["top"],
                            self.monitor["width"],
                            self.monitor["height"],
                        )
                    self.shared_state.ocr_queue.put(img)
                    self.last_ocr_put_time = time.perf_counter()
                except:
                    logger.exception("An unexpected error occurred in the screenshot loop. Continuing...")
                    self._close_sct()
                    self._sleep_and_handle_loop_exit(1)
        finally:
            self._close_sct()
        logger.debug("Screenshot thread stopped.")

    def _get_sct(self):
        if self._sct is None:
            self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        return self._sct

    def _close_sct(self):
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                logger.debug("Failed to close mss instance.", exc_info=True)
            finally:
                self._sct = None

    def _compute_cursor_monitor(self):
        sct = self._get_sct()
        mx, my = self.input_loop.get_mouse_pos()
        mon = None
        for m in sct.monitors[1:]:
            if m["left"] <= mx < m["left"] + m["width"] and m["top"] <= my < m["top"] + m["height"]:
                mon = m
                break
        if mon is None:
            mon = sct.monitors[0]
        w = min(config.cursor_scan_width, mon["width"])
        h = min(config.cursor_scan_height, mon["height"])
        anchor = str(getattr(config, "cursor_scan_anchor", "center")).strip().lower()
        margin = max(0, int(getattr(config, "cursor_scan_margin", 40)))
        if anchor == "top_right":
            left = int(mx - w + min(margin, w // 2))
            top = int(my - min(margin, h // 2))
        elif anchor == "top_left":
            left = int(mx - min(margin, w // 2))
            top = int(my - min(margin, h // 2))
        else:
            left = int(mx - w / 2)
            top = int(my - h / 2)
        left = max(mon["left"], min(left, mon["left"] + mon["width"] - w))
        top = max(mon["top"], min(top, mon["top"] + mon["height"] - h))
        return {"left": left, "top": top, "width": w, "height": h}

    def take_screenshot(self):
        if self._cursor_mode:
            self.monitor = self._compute_cursor_monitor()
        return self._get_sct().grab(self.monitor)

    def set_scan_cursor(self):
        logger.info("Set scan area to follow cursor.")
        self._cursor_mode = True
        self.monitor = self._compute_cursor_monitor()

    def set_scan_region(self):
        scan_rect = RegionSelector.get_region()
        if scan_rect:
            logger.info(f"Set scan area to region {scan_rect}")
            self._cursor_mode = False
            self.monitor = {"top": scan_rect.y(), "left": scan_rect.x(), "width": scan_rect.width(),
                            "height": scan_rect.height()}
            return True
        else:
            logger.info("Region selection cancelled.")
            return False

    def set_scan_screen(self, screen_index):
        logger.info(f"Set scan area to screen {screen_index}")
        with mss.mss() as sct:
            if screen_index < len(sct.monitors):
                logger.info(f"Set scan area to screen {screen_index}")
                self._cursor_mode = False
                self.monitor = sct.monitors[screen_index]
            else:
                logger.error(f"Cannot set scan screen: index {screen_index} is out of bounds.")

    def get_scan_geometry(self):
        if not self.monitor:
            return 0, 0, 0, 0
        return self.monitor["left"], self.monitor["top"], self.monitor["width"], self.monitor["height"]

    def force_screenshot_trigger(self):
        self.last_screenshot = None
        self.last_mouse_pos = None

    def _sleep_and_handle_loop_exit(self, interval):
        if config.auto_scan_mode:
            time.sleep(interval)
            self.shared_state.screenshot_trigger_event.set()
        else:
            self.shared_state.hit_scan_queue.trigger()

    @staticmethod
    def get_screens():
        with mss.mss() as sct:
            return sct.monitors