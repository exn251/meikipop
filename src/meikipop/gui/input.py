# meikipop/gui/input.py
import ctypes
import logging
import sys
import threading
import time

from pynput import mouse

from meikipop.config.config import config, IS_LINUX, IS_MACOS

if sys.platform == "win32":
    WM_MOUSEWHEEL = 0x020A
    VK_CONTROL = 0x11
    VK_MENU = 0x12
    VK_SHIFT = 0x10
    VK_LWIN = 0x5B
    VK_RWIN = 0x5C


def _are_win32_modifiers_pressed(modifiers) -> bool:
    get_async = ctypes.windll.user32.GetAsyncKeyState
    for mod in modifiers:
        if mod == 'ctrl':
            if not (get_async(VK_CONTROL) & 0x8000):
                return False
        elif mod == 'alt':
            if not (get_async(VK_MENU) & 0x8000):
                return False
        elif mod == 'shift':
            if not (get_async(VK_SHIFT) & 0x8000):
                return False
        elif mod in ('cmd', 'meta', 'win'):
            if not ((get_async(VK_LWIN) & 0x8000) or (get_async(VK_RWIN) & 0x8000)):
                return False
        else:
            return False
    return True

if IS_LINUX:
    from Xlib import display as xlib_display
    from Xlib.error import XError
    from Xlib import XK
elif IS_MACOS:
    import Quartz
    from AppKit import NSEvent
else:
    import keyboard


logger = logging.getLogger(__name__)

class LinuxX11KeyboardController:
    def __init__(self, hotkey_str):
        self.hotkey_str = hotkey_str.lower()
        try:
            self.display = xlib_display.Display()
            self._setup_keycodes()
        except (XError, Exception) as e:
            logger.critical("Could not connect to X server. Is DISPLAY environment variable set? Error: %s", e)
            logger.critical("Meikipop cannot run without a graphical session.")
            sys.exit(1)

    def _setup_keycodes(self):
        self.modifier_groups = []
        modifier_map = {
            'shift': ['Shift_L', 'Shift_R'],
            'ctrl': ['Control_L', 'Control_R'],
            'alt': ['Alt_L', 'Alt_R']
        }
        hotkeys = self.hotkey_str.split('+')

        for key in hotkeys:
            target_keysyms = modifier_map.get(key)
            if not target_keysyms:
                target_keysyms = [key]
            group_keycodes = set()
            for keysym_str in target_keysyms:
                keysym = XK.string_to_keysym(keysym_str)
                if keysym:
                    keycode = self.display.keysym_to_keycode(keysym)
                    if keycode:
                        group_keycodes.add(keycode)

            if not group_keycodes:
                logger.critical(f"Could not find keycodes for hotkey '{key}'.")
                sys.exit(1)

            self.modifier_groups.append(group_keycodes)

    def is_hotkey_pressed(self) -> bool:
        try:
            key_map = self.display.query_keymap()
            for group in self.modifier_groups:
                group_is_pressed = False
                for keycode in group:
                    if (key_map[keycode // 8] >> (keycode % 8)) & 1:
                        group_is_pressed = True
                        break
                if not group_is_pressed:
                    return False
            return True
        except XError:
            return False


class WindowsKeyboardController:
    def __init__(self, hotkey_str):
        self.hotkey_str = hotkey_str.lower()

    def is_hotkey_pressed(self) -> bool:
        try:
            return keyboard.is_pressed(self.hotkey_str)
        except ImportError:
            logger.critical("FATAL: The 'keyboard' library failed to import a backend. This often means it needs to be run with administrator/sudo privileges.")
            sys.exit(1)
        except Exception:
            return False


class MacOSKeyboardController:
    def __init__(self, hotkey_str):
        self.hotkey_str = hotkey_str.lower()
        self.modifiers = self.hotkey_str.split('+')

        # Map common hotkey strings to macOS key codes
        key_mapping = {
            'shift': [56, 60],  # Left and Right Shift
            'ctrl': [59, 62],   # Left and Right Control
            'alt': [58, 61],    # Left and Right Option/Alt
            'cmd': [55, 54],    # Left and Right Command
        }

        for mod in self.modifiers:
            self.keycodes_to_check = key_mapping.get(mod, [])
            if not self.keycodes_to_check:
                logger.critical(
                    f"Unsupported hotkey '{self.hotkey_str}' for macOS. Use 'shift', 'ctrl', 'alt', or 'cmd'.")
                sys.exit(1)

    def is_hotkey_pressed(self) -> bool:
        try:
            # Get current modifier flags
            flags = NSEvent.modifierFlags()

            # Iterate through all required modifiers in the combo
            for mod in self.modifiers:
                if mod == 'shift':
                    if not (flags & (1 << 17) or flags & (1 << 18)):
                        return False
                elif mod == 'ctrl':
                    if not (flags & (1 << 12)):
                        return False
                elif mod == 'alt':
                    if not (flags & (1 << 19)):
                        return False
                elif mod == 'cmd':
                    if not (flags & (1 << 20)):
                        return False
            return True
        except Exception as e:
            logger.warning(f"Error checking hotkey state: {e}")
            return False

def _create_keyboard_controller(hotkey_str):
    if IS_LINUX:
        return LinuxX11KeyboardController(hotkey_str)
    elif IS_MACOS:
        return MacOSKeyboardController(hotkey_str)
    else: # IS_WINDOWS
        return WindowsKeyboardController(hotkey_str)


def parse_scroll_hotkey(scroll_hotkey_str: str) -> tuple[str, bool]:
    """Parse a scroll hotkey string like 'ctrl+wheel' into (modifiers_str, uses_wheel)."""
    if not scroll_hotkey_str:
        return "", False
    parts = [p.strip().lower() for p in scroll_hotkey_str.split('+') if p.strip()]
    uses_wheel = 'wheel' in parts
    modifiers = [p for p in parts if p != 'wheel']
    return '+'.join(modifiers), uses_wheel


class InputLoop(threading.Thread):
    _mouse_controller = None

    def __init__(self, shared_state, scroll_callback=None, is_popup_visible_callback=None, toggle_pause_callback=None):
        super().__init__(daemon=True, name="InputLoop")
        self.shared_state = shared_state
        self.scroll_callback = scroll_callback
        self.is_popup_visible_callback = is_popup_visible_callback
        self.toggle_pause_callback = toggle_pause_callback

        self.hotkey_str = config.hotkey.lower()
        self.keyboard_controller = _create_keyboard_controller(self.hotkey_str)
        self._setup_scroll_hotkey()
        self._setup_pause_hotkey()
        self._mouse_listener = None

        self.started_auto_mode = False

    def set_scroll_callback(self, callback, is_visible_callback=None):
        self.scroll_callback = callback
        if is_visible_callback is not None:
            self.is_popup_visible_callback = is_visible_callback

    def set_toggle_pause_callback(self, callback):
        self.toggle_pause_callback = callback

    def _setup_scroll_hotkey(self):
        self.scroll_hotkey_str = (config.scroll_hotkey or "").strip().lower()
        self.scroll_modifiers_str, self.scroll_uses_wheel = parse_scroll_hotkey(self.scroll_hotkey_str)
        self.scroll_modifiers = [p for p in self.scroll_modifiers_str.split('+') if p]
        self.scroll_keyboard_controller = (
            _create_keyboard_controller(self.scroll_modifiers_str)
            if self.scroll_modifiers_str else None
        )

    def _setup_pause_hotkey(self):
        self.pause_hotkey_str = (config.pause_hotkey or "").strip().lower()
        if not self.pause_hotkey_str:
            self.pause_keyboard_controller = None
            return
        try:
            self.pause_keyboard_controller = _create_keyboard_controller(self.pause_hotkey_str)
        except SystemExit:
            logger.warning(f"Pause hotkey '{self.pause_hotkey_str}' is not supported on this platform and has been disabled.")
            self.pause_keyboard_controller = None

    def _win32_event_filter(self, msg, data):
        if msg != WM_MOUSEWHEEL:
            return True
        if not config.is_enabled or not self.scroll_hotkey_str or not self.scroll_uses_wheel:
            return True
        if self.scroll_callback is None or self.is_popup_visible_callback is None:
            return True
        if not self.is_popup_visible_callback():
            return True
        if not _are_win32_modifiers_pressed(self.scroll_modifiers):
            return True

        raw_delta = ctypes.c_short((data.mouseData >> 16) & 0xFFFF).value
        if raw_delta != 0:
            delta_y = int((-raw_delta / 120.0) * 40)
            if delta_y == 0:
                delta_y = -1 if raw_delta > 0 else 1
            self.scroll_callback(delta_y)

        if self._mouse_listener is not None:
            self._mouse_listener.suppress_event()
        return False

    def _on_mouse_scroll(self, x, y, dx, dy):
        if sys.platform == "win32":
            return
        if not config.is_enabled or not self.scroll_hotkey_str or not self.scroll_uses_wheel or dy == 0:
            return
        if self.scroll_callback is None:
            return
        if self.scroll_keyboard_controller is not None:
            try:
                if not self.scroll_keyboard_controller.is_hotkey_pressed():
                    return
            except Exception:
                return
        # Positive dy is wheel up (scroll toward top), negative dy is wheel down
        delta_y = int(-dy * 40)
        self.scroll_callback(delta_y)

    def run(self):
        logger.debug("Input thread started.")
        last_mouse_pos = (0, 0)
        hotkey_was_pressed = False
        pause_hotkey_was_pressed = False

        try:
            listener_kwargs = {}
            if sys.platform == "win32":
                listener_kwargs["win32_event_filter"] = self._win32_event_filter
            else:
                listener_kwargs["on_scroll"] = self._on_mouse_scroll
            self._mouse_listener = mouse.Listener(**listener_kwargs)
            self._mouse_listener.daemon = True
            self._mouse_listener.start()
        except Exception:
            logger.exception("Failed to start mouse scroll listener.")
            self._mouse_listener = None

        while self.shared_state.running:
            pause_hotkey_is_pressed = False
            if self.pause_keyboard_controller is not None:
                try:
                    pause_hotkey_is_pressed = self.pause_keyboard_controller.is_hotkey_pressed()
                except Exception:
                    pause_hotkey_is_pressed = False

            if pause_hotkey_is_pressed and not pause_hotkey_was_pressed and self.toggle_pause_callback is not None:
                logger.info(f"Input: Pause hotkey '{self.pause_hotkey_str}' pressed. Toggling pause state.")
                self.toggle_pause_callback()

            pause_hotkey_was_pressed = pause_hotkey_is_pressed

            if not config.is_enabled:
                hotkey_was_pressed = False
                self.hotkey_is_pressed = False
                time.sleep(0.02 if self.pause_keyboard_controller is not None else 0.1)
                continue
            try:
                current_mouse_pos = self.get_mouse_pos()
                try:
                    hotkey_is_pressed = self.keyboard_controller.is_hotkey_pressed()
                except Exception:
                    hotkey_is_pressed = False

                # trigger screenshots + ocr in manual mode
                if hotkey_is_pressed and not hotkey_was_pressed and not config.auto_scan_mode:
                    logger.info(f"Input: Hotkey '{config.hotkey}' pressed. Triggering screenshot.")
                    self.shared_state.screenshot_trigger_event.set()

                # trigger initial screenshots + ocr in auto mode
                if not self.started_auto_mode and config.auto_scan_mode:
                    self.shared_state.screenshot_trigger_event.set()
                self.started_auto_mode = config.auto_scan_mode

                # trigger screenshots + ocr in auto-on-mouse-move mode
                if config.auto_scan_mode and config.auto_scan_on_mouse_move and current_mouse_pos != last_mouse_pos:
                    self.shared_state.screenshot_trigger_event.set()

                # trigger hit_scans + lookups
                if current_mouse_pos != last_mouse_pos:
                    self.shared_state.hit_scan_queue.trigger()

                if hotkey_was_pressed and not hotkey_is_pressed:
                    logger.info(f"Input: Hotkey '{config.hotkey}' released.")

                last_mouse_pos = current_mouse_pos
                hotkey_was_pressed = hotkey_is_pressed
                self.hotkey_is_pressed = hotkey_is_pressed
            except:
                logger.exception("An unexpected error occurred in the input loop. Continuing...")
            finally:
                time.sleep(0.01)
        if self._mouse_listener is not None:
            self._mouse_listener.stop()
        logger.debug("Input thread stopped.")

    def is_virtual_hotkey_down(self):
        return self.keyboard_controller.is_hotkey_pressed() or (
                config.auto_scan_mode and config.auto_scan_mode_lookups_without_hotkey)

    def reapply_settings(self):
        logger.debug(
            f"InputLoop: Re-applying settings. New hotkey: '{config.hotkey}', "
            f"scroll hotkey: '{config.scroll_hotkey}', pause hotkey: '{config.pause_hotkey}'."
        )
        self.hotkey_str = config.hotkey.lower()
        self.keyboard_controller = _create_keyboard_controller(self.hotkey_str)
        self._setup_scroll_hotkey()
        self._setup_pause_hotkey()

    @staticmethod
    def get_mouse_pos():
        try:
            pos = InputLoop._mouse_controller.position
        except Exception:
            InputLoop._mouse_controller = mouse.Controller()
            pos = InputLoop._mouse_controller.position
        # Convert floats to integers for QPoint compatibility
        return int(pos[0]), int(pos[1])
