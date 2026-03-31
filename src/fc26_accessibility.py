"""
FC 26 Accessibility Mod — Vision AI Edition
Florence-2 on-device vision AI + EasyOCR for screen reading.
Everything runs locally — no cloud, no API key.

Shortcuts (while game is focused):
  F1 = Read menus (left panel)
  F2 = AI summary of current screen
  F3 = Read detail panel (emails/transfers/settings)
  F4 = Toggle auto-reader
  F5 = Read entire screen
"""
from __future__ import annotations

import os
import sys
import re
import time
import ctypes
import ctypes.wintypes as wt
import threading
import subprocess

import numpy as np
from PIL import Image, ImageOps
import mss
import easyocr
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from pynput import keyboard


# ─── Window Utilities ────────────────────────────────────────────────

GAME_TITLES = ["EA SPORTS FC", "FC 26", "FC26", "EA FC", "FC 25", "FC25"]
user32 = ctypes.windll.user32
kernel32 = ctypes.windll.kernel32


def find_game_window():
    """Find the FC game window, excluding our own console."""
    console_hwnd = kernel32.GetConsoleWindow()
    result = [None]

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum_cb(hwnd, _):
        if hwnd == console_hwnd:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        title = buf.value
        # Must match a game title pattern AND not contain common non-game words
        for pattern in GAME_TITLES:
            if pattern in title and "Accessibility" not in title and ".exe" not in title:
                result[0] = hwnd
                return False
        return True

    user32.EnumWindows(enum_cb, 0)
    return result[0]


def is_game_foreground():
    """Check if the FC game is the foreground window."""
    try:
        hwnd = user32.GetForegroundWindow()
        console_hwnd = kernel32.GetConsoleWindow()
        if hwnd == console_hwnd:
            return False
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        title = buf.value
        for pattern in GAME_TITLES:
            if pattern in title and "Accessibility" not in title and ".exe" not in title:
                return True
        return False
    except Exception:
        return False


# ─── Config: Ensure Borderless Windowed ──────────────────────────────

def ensure_borderless_windowed():
    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return False
    for game in ["EA SPORTS FC 26", "EA SPORTS FC 25"]:
        config_path = os.path.join(local, game, "fcsetup.ini")
        if not os.path.exists(config_path):
            continue
        with open(config_path, "r") as f:
            contents = f.read()
        changed = False
        new_lines = []
        for line in contents.split("\n"):
            if line.startswith("FULLSCREEN = ") and "FULLSCREEN_OUTPUT" not in line:
                if line != "FULLSCREEN = 0":
                    line = "FULLSCREEN = 0"
                    changed = True
            if line.startswith("WINDOWED_BORDERLESS = "):
                if line != "WINDOWED_BORDERLESS = 1":
                    line = "WINDOWED_BORDERLESS = 1"
                    changed = True
            new_lines.append(line)
        if changed:
            with open(config_path, "w") as f:
                f.write("\n".join(new_lines))
            print(f"[Config] Set {game} to Borderless Windowed.")
            print("[Config] Restart the game for this to take effect.")
            return True
        else:
            print(f"[Config] {game} already set to Borderless Windowed.")
            return True
    print("[Config] No FC config file found.")
    return False


# ─── NVDA Speech (threaded, with SAPI fallback) ─────────────────────

class Speech:
    def __init__(self):
        self._nvda = None
        self._sapi = None
        self._lock = threading.Lock()
        self._init_nvda()

    def _init_nvda(self):
        search_paths = []
        if getattr(sys, "frozen", False):
            search_paths.append(os.path.join(os.path.dirname(sys.executable), "nvdaControllerClient64.dll"))
        search_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvdaControllerClient64.dll"))
        search_paths.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nvdaControllerClient64.dll"))

        for path in search_paths:
            if os.path.isfile(path):
                try:
                    self._nvda = ctypes.windll.LoadLibrary(path)
                    if self._nvda.nvdaController_testIfRunning() == 0:
                        print(f"NVDA connected via {os.path.basename(path)}")
                        return
                    else:
                        print("NVDA DLL loaded but NVDA is not running.")
                        return
                except OSError:
                    continue
        print("NVDA DLL not found. Will use Windows SAPI fallback.")

    def _get_sapi(self):
        if self._sapi is None:
            try:
                import pyttsx3
                self._sapi = pyttsx3.init()
                self._sapi.setProperty("rate", 200)
                print("SAPI speech engine initialized as fallback.")
            except Exception as e:
                print(f"Failed to init SAPI: {e}")
        return self._sapi

    def speak(self, text):
        threading.Thread(target=self._speak_impl, args=(text,), daemon=True).start()

    def _speak_impl(self, text):
        with self._lock:
            if self._nvda is not None:
                try:
                    if self._nvda.nvdaController_testIfRunning() == 0:
                        self._nvda.nvdaController_cancelSpeech()
                        self._nvda.nvdaController_speakText(text)
                        return
                except Exception:
                    pass
            engine = self._get_sapi()
            if engine:
                try:
                    engine.stop()
                    engine.say(text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"Speech error: {e}")

    def cancel(self):
        if self._nvda is not None:
            try:
                self._nvda.nvdaController_cancelSpeech()
            except Exception:
                pass


# ─── Florence-2 Vision AI ───────────────────────────────────────────

class VisionAI:
    def __init__(self):
        self._model = None
        self._processor = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        model_id = "microsoft/Florence-2-base"
        cache_dir = os.path.join(
            os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")), "hub")
        is_first = not os.path.isdir(os.path.join(cache_dir, "models--microsoft--Florence-2-base"))
        if is_first:
            print(f"Downloading {model_id} (~460MB, one-time only)...")
        else:
            print(f"Loading {model_id} from cache...")

        self._processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.float32)
        self._model.eval()
        self._loaded = True
        device = "CPU"
        if torch.cuda.is_available():
            device = "GPU (CUDA)"
        print(f"Florence-2 ready on {device}.")

    def _run(self, task, img, max_tokens=100):
        if not self._loaded:
            self.load()
        inputs = self._processor(text=task, images=img, return_tensors="pt")
        with torch.no_grad():
            gen = self._model.generate(**inputs, max_new_tokens=max_tokens)
        result = self._processor.batch_decode(gen, skip_special_tokens=False)[0]
        match = re.search(r"<s>(.*?)</s>", result)
        return match.group(1).strip() if match else ""

    def read_text(self, img):
        return self._run("<OCR>", img)

    def caption(self, img):
        return self._run("<CAPTION>", img, max_tokens=50)


# ─── Screen Reader (mss + EasyOCR + Florence-2) ─────────────────────

# FC 26 menu layout zones as (left%, top%, width%, height%)
MENU_ZONES = {
    "menu_left":   (0.00, 0.12, 0.45, 0.73),
    "menu_right":  (0.45, 0.05, 0.55, 0.90),
    "menu_top":    (0.00, 0.00, 1.00, 0.12),
    "menu_bottom": (0.00, 0.82, 1.00, 0.18),
}

FULL_ZONE = (0.0, 0.0, 1.0, 1.0)


class ScreenReader:
    def __init__(self, vision: VisionAI):
        self._vision = vision
        self._easyocr = None
        with mss.mss() as sct:
            self._monitor = sct.monitors[1]
        self._w = self._monitor["width"]
        self._h = self._monitor["height"]
        print(f"Screen: {self._w}x{self._h}")

    def _get_reader(self):
        if self._easyocr is None:
            print("Loading EasyOCR model...")
            self._easyocr = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
            print("EasyOCR ready!")
        return self._easyocr

    def _grab_zone(self, zone):
        left_pct, top_pct, width_pct, height_pct = zone
        region = {
            "left": self._monitor["left"] + int(self._w * left_pct),
            "top": self._monitor["top"] + int(self._h * top_pct),
            "width": max(1, int(self._w * width_pct)),
            "height": max(1, int(self._h * height_pct)),
        }
        with mss.mss() as sct:
            shot = sct.grab(region)
            return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def _ocr_zone(self, zone):
        reader = self._get_reader()
        img = self._grab_zone(zone)
        img_np = np.array(img)
        h, w = img_np.shape[:2]
        if w < 200 or h < 50:
            scale = max(3, 200 // max(w, 1))
            img_np = np.array(Image.fromarray(img_np).resize((w * scale, h * scale), Image.LANCZOS))
        try:
            results = reader.readtext(img_np, detail=1, paragraph=False)
            texts = [text for (_, text, conf) in results if conf > 0.3 and len(text.strip()) > 0]
            return ", ".join(texts) if texts else ""
        except Exception:
            return ""

    @staticmethod
    def _is_real_text(text):
        """Check if text looks like a real menu item, not OCR garbage."""
        t = text.strip()
        if len(t) < 4:
            return False
        # Must be mostly letters/spaces/common punctuation
        alpha = sum(1 for c in t if c.isalpha() or c in " -'&/:,.")
        return alpha >= len(t) * 0.7

    def _ocr_with_highlight(self, zone):
        """OCR a zone and detect the highlighted/selected item by brightness."""
        reader = self._get_reader()
        img = self._grab_zone(zone)
        img_np = np.array(img)
        gray = np.array(ImageOps.grayscale(img))

        try:
            results = reader.readtext(img_np, detail=1, paragraph=False)
        except Exception:
            return [], ""

        all_texts = []
        best_text = ""
        best_brightness = -1

        for (bbox, text, conf) in results:
            t = text.strip()
            if conf < 0.25 or len(t) < 2:
                continue
            # Only add to all_texts if it's somewhat real
            if len(t) >= 3:
                all_texts.append(t)

            # Only consider as "selected" if it's a real menu item
            # (high confidence, real text, not short garbage)
            if conf < 0.5 or not self._is_real_text(t):
                continue

            pts = np.array(bbox, dtype=np.int32)
            y_min = max(0, pts[:, 1].min())
            y_max = min(gray.shape[0], pts[:, 1].max())
            x_min = max(0, pts[:, 0].min())
            x_max = min(gray.shape[1], pts[:, 0].max())
            if y_max <= y_min or x_max <= x_min:
                continue
            brightness = float(np.mean(gray[y_min:y_max, x_min:x_max]))
            if brightness > best_brightness:
                best_brightness = brightness
                best_text = t

        selected = best_text if best_brightness > 60 else ""
        return all_texts, selected

    def read_menus(self):
        """F1: Read menu panels with selected item detection."""
        # Try left panel first, then full center
        for zone in [MENU_ZONES["menu_left"], (0.05, 0.10, 0.90, 0.80)]:
            all_texts, selected = self._ocr_with_highlight(zone)
            if all_texts:
                parts = []
                if selected:
                    parts.append(f"Selected: {selected}")
                parts.append(", ".join(all_texts))
                return ". ".join(parts)
        return "No menu text found"

    def read_summary(self):
        """F2: Short AI summary + selected item if any."""
        _, selected = self._ocr_with_highlight(MENU_ZONES["menu_left"])
        caption = self._vision.caption(self._grab_zone(FULL_ZONE))
        parts = []
        if selected:
            parts.append(f"Selected: {selected}")
        if caption:
            parts.append(caption)
        return ". ".join(parts) if parts else "Could not read screen"

    def read_detail(self):
        """F3: Read right detail panel."""
        text = self._ocr_zone(MENU_ZONES["menu_right"])
        if text:
            return text
        # Fallback to AI
        img = self._grab_zone(MENU_ZONES["menu_right"])
        caption = self._vision.caption(img)
        return caption if caption else "No detail text found"

    def read_full_screen(self):
        """F5: Read everything on screen."""
        reader = self._get_reader()
        img = self._grab_zone(FULL_ZONE)
        img_np = np.array(img)
        try:
            results = reader.readtext(img_np, detail=1, paragraph=False)
            texts = [text for (_, text, conf) in results if conf > 0.3 and len(text.strip()) > 0]
        except Exception:
            texts = []
        if texts:
            return ". ".join(texts)
        return "No text detected on screen"

    def read_selected_item(self):
        """For auto-reader: detect which menu item is highlighted."""
        for zone_name in ["menu_left", "menu_right"]:
            _, selected = self._ocr_with_highlight(MENU_ZONES[zone_name])
            # Filter out short fragments and garbage
            if selected and len(selected) >= 3:
                # Check it's mostly real characters
                alpha = sum(1 for c in selected if c.isalnum() or c in " -'")
                if alpha * 2 >= len(selected):
                    return selected
        return ""

    def is_in_menu(self):
        """Detect if we're in a menu (dark backgrounds) vs gameplay/cutscene."""
        center_img = self._grab_zone((0.25, 0.25, 0.50, 0.50))
        center_arr = np.array(ImageOps.grayscale(center_img))
        center_mean = float(np.mean(center_arr))
        # FC menus are generally darker than gameplay
        return center_mean < 80


# ─── Auto-Reader ────────────────────────────────────────────────────

class AutoReader:
    SCAN_INTERVAL = 0.8
    MENU_CHECK_INTERVAL = 2.0

    def __init__(self, speech: Speech, reader: ScreenReader):
        self._speech = speech
        self._reader = reader
        self._running = False
        self._thread = None
        self._last_text = ""
        self._in_menu = False
        self._last_menu_check = 0.0
        self.busy = False  # set True during manual reads to pause auto

    @property
    def active(self):
        return self._running

    def start(self):
        if self._running:
            return
        self._running = True
        self._last_text = ""
        self._in_menu = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("Auto-reader started.")

    def stop(self):
        self._running = False
        print("Auto-reader stopped.")

    def toggle(self):
        if self._running:
            self.stop()
            return False
        else:
            self.start()
            return True

    def _loop(self):
        while self._running:
            try:
                # Pause while manual read is happening
                if self.busy:
                    time.sleep(0.5)
                    continue

                if not is_game_foreground():
                    self._last_text = ""
                    self._in_menu = False
                    time.sleep(1.0)
                    continue

                now = time.time()
                if now - self._last_menu_check > self.MENU_CHECK_INTERVAL:
                    self._in_menu = self._reader.is_in_menu()
                    self._last_menu_check = now
                    if not self._in_menu:
                        self._last_text = ""

                if not self._in_menu:
                    time.sleep(0.5)
                    continue

                text = self._reader.read_selected_item()
                if text and text != self._last_text:
                    print(f"  [auto] {text[:100]}")
                    self._speech.speak(text)
                    self._last_text = text

                time.sleep(self.SCAN_INTERVAL)

            except Exception as e:
                print(f"Auto-reader error: {e}")
                time.sleep(1.0)


# ─── Hotkey Listener (pynput) ───────────────────────────────────────

class HotkeyListener:
    def __init__(self, speech: Speech, reader: ScreenReader, auto: AutoReader):
        self._speech = speech
        self._reader = reader
        self._auto = auto
        self._listener = None

    def start(self):
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.daemon = True
        self._listener.start()

    def _do_read(self, label, read_fn):
        """Run a manual read in a background thread so hotkeys stay responsive."""
        def _worker():
            self._auto.busy = True
            try:
                text = read_fn()
                print(f"  [{label}] {text[:100]}")
                self._speech.speak(text)
            except Exception as e:
                print(f"  [{label}] Error: {e}")
            finally:
                self._auto.busy = False
        threading.Thread(target=_worker, daemon=True).start()

    def _on_press(self, key):
        try:
            if key in (keyboard.Key.f1, keyboard.Key.f2, keyboard.Key.f3,
                       keyboard.Key.f5) and not is_game_foreground():
                return

            if key == keyboard.Key.f1:
                self._speech.speak("Reading menus")
                self._do_read("F1", self._reader.read_menus)

            elif key == keyboard.Key.f2:
                self._speech.speak("Reading screen")
                self._do_read("F2", self._reader.read_summary)

            elif key == keyboard.Key.f3:
                self._speech.speak("Reading details")
                self._do_read("F3", self._reader.read_detail)

            elif key == keyboard.Key.f4:
                is_on = self._auto.toggle()
                if is_on:
                    self._speech.speak("Auto reader on")
                else:
                    self._speech.speak("Auto reader off")

            elif key == keyboard.Key.f5:
                self._speech.speak("Reading full screen")
                self._do_read("F5", self._reader.read_full_screen)
                self._speech.speak(text)

        except Exception as e:
            print(f"Hotkey error: {e}")

    def stop(self):
        self._auto.stop()
        if self._listener:
            self._listener.stop()


# ─── Entry Point ────────────────────────────────────────────────────

def main():
    print("=== FC 26 Accessibility Mod (Vision AI) ===")
    print("Powered by Florence-2 + EasyOCR (local — no cloud, no API key)")
    print()

    if ctypes.windll.shell32.IsUserAnAdmin():
        print("[Admin] Running with administrator privileges.")
    print()

    ensure_borderless_windowed()
    print()

    speech = Speech()

    speech.speak("Loading AI vision model. This may take a moment on first run.")
    vision = VisionAI()
    vision.load()
    speech.speak("AI model loaded. Ready.")
    print()

    reader = ScreenReader(vision)
    auto = AutoReader(speech, reader)
    hotkeys = HotkeyListener(speech, reader, auto)

    hotkeys.start()
    auto.start()

    print()
    print("Mod is running. Auto-reader is ON.")
    print()
    print("  F1 = Read Menus        (EasyOCR + highlight detection)")
    print("  F2 = AI Screen Summary  (Florence-2)")
    print("  F3 = Read Detail Panel  (EasyOCR)")
    print("  F4 = Toggle Auto-Reader")
    print("  F5 = Full Screen Read   (EasyOCR)")
    print()
    print("Waiting for FC 26...")
    print("Press Ctrl+C to exit.")
    print()

    speech.speak("Accessibility mod started. Waiting for FC 26.")

    try:
        while True:
            time.sleep(1)
    except (KeyboardInterrupt, EOFError):
        print("\nShutting down...")
        hotkeys.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
