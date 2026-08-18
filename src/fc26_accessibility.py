"""
FC 26 Accessibility Mod — Vision AI Edition (v1.1.0)
Florence-2 on-device vision AI + EasyOCR for screen reading.
Everything runs locally — no cloud, no API key.

v1.1.0 changes:
  - Match awareness: detects when you're in a match, reads the scoreboard
    and clock, and announces goals, half/full time, and key events.
  - Much faster: screen-change detection means OCR only runs when the
    screen actually changes; zones are scaled before OCR; one shared
    capture session instead of one per grab.
  - Smarter menu reading: proper highlight detection (bright selection
    bar), FC-aware text cleaning, numbered options instead of raw OCR
    noise.

Shortcuts (while game is focused):
  F1 = Read menus (selected item + options)
  F2 = AI summary of current screen
  F3 = Read detail panel (emails/transfers/settings)
  F4 = Toggle auto-reader (menus + match events)
  F5 = Read entire screen
  F6 = Read match state (score + clock)
"""
from __future__ import annotations

import os
import sys
import re
import time
import ctypes
import ctypes.wintypes as wt
import threading

import numpy as np
from PIL import Image, ImageOps
import mss
import easyocr
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from pynput import keyboard


# ─── Config ──────────────────────────────────────────────────────────

GAME_TITLES = ["EA SPORTS FC", "FC 26", "FC26", "EA FC", "FC 25", "FC25"]

# Performance knobs (tune if your machine is slow/fast)
OCR_MAX_WIDTH   = 1000   # panel scans are downscaled to this width before OCR
THUMB_SIZE      = 96     # change-detection thumbnail width (height ~54)
CHANGE_SENSITIVITY = 2.0 # higher = fewer OCR passes, may miss subtle changes
AUTO_SCAN_INTERVAL   = 0.7   # menu selected-item scan interval (when changed)
MATCH_SCAN_INTERVAL  = 2.5   # scoreboard/overlay scan interval during a match
STATE_CHECK_INTERVAL = 2.5   # how often we re-classify menu vs match

# Selected-item detection: FC highlights the current item with a bright bar
PILL_MIN_BRIGHTNESS = 110   # mean gray a selection pill must exceed
PILL_MIN_CONTRAST   = 12    # pill must differ from its own text by this much

# Center-screen overlay events announced automatically during a match
MATCH_EVENTS = {
    "GOAL":        "Goal",
    "GOOOL":       "Goal",
    "HALF TIME":   "Half time",
    "HALFTIME":    "Half time",
    "FULL TIME":   "Full time",
    "FULLTIME":    "Full time",
    "PENALTY":     "Penalty",
    "OFFSIDE":     "Offside",
    "CORNER":      "Corner",
    "KICK OFF":    "Kick off",
    "KICK-OFF":    "Kick off",
    "VAR":         "VAR check",
    "SUBSTITUTION": "Substitution",
    "RED CARD":    "Red card",
    "YELLOW CARD": "Yellow card",
    "INJURY":      "Injury",
    "EXTRA TIME":  "Extra time",
    "ET":          "Extra time",
}

# ─── Window Utilities ────────────────────────────────────────────────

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
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=dtype)
        self._model.eval()
        if torch.cuda.is_available():
            self._model.cuda()
        self._loaded = True
        print(f"Florence-2 ready on {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}.")

    def _run(self, task, img, max_tokens=100):
        if not self._loaded:
            self.load()
        # Keep the input small — big screenshots make generation slow
        img = self._fit(img, 768)
        inputs = self._processor(text=task, images=img, return_tensors="pt")
        device = next(self._model.parameters()).device
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.no_grad():
            gen = self._model.generate(**inputs, max_new_tokens=max_tokens)
        result = self._processor.batch_decode(gen, skip_special_tokens=False)[0]
        match = re.search(r"<s>(.*?)</s>", result)
        return match.group(1).strip() if match else ""

    @staticmethod
    def _fit(img, max_dim):
        """Downscale an image so its longest side is <= max_dim."""
        w, h = img.size
        if max(w, h) <= max_dim:
            return img
        scale = max_dim / max(w, h)
        return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

    def read_text(self, img):
        return self._run("<OCR>", img)

    def caption(self, img):
        return self._run("<DETAILED_CAPTION>", img, max_tokens=80)


# ─── Screen Reader (mss + EasyOCR + Florence-2) ─────────────────────

MENU_ZONES = {
    "menu_left":   (0.00, 0.12, 0.45, 0.73),
    "menu_right":  (0.45, 0.05, 0.55, 0.90),
    "menu_top":    (0.00, 0.00, 1.00, 0.12),
    "menu_bottom": (0.00, 0.82, 1.00, 0.18),
}
FULL_ZONE   = (0.0, 0.0, 1.0, 1.0)
TOP_STRIP   = (0.15, 0.01, 0.70, 0.08)   # scoreboard + clock during a match
CENTER_STRIP = (0.20, 0.30, 0.60, 0.30)  # overlay events (GOAL etc.)

# Fragments that EasyOCR reliably hallucinates on FC's UI chrome
_GARBAGE_WORDS = {
    "fc", "ea", "ea sports", "t1", "t2", "s1", "s2", "ultra", "fifa",
    "ut", "sbc", "fut", "x", "xbox", "playstation", "ps4", "ps5",
}


def _clean_text(t):
    """FC-aware text cleaning: strip OCR junk, keep real menu text."""
    t = re.sub(r"\s+", " ", t).strip(" \t.-_|,;:")
    if len(t) < 2:
        return ""
    low = t.lower()
    if low in _GARBAGE_WORDS or re.fullmatch(r"[\d\W]+", t):
        return ""
    # Reject strings that are mostly punctuation / symbols
    alpha = sum(1 for c in t if c.isalnum())
    if alpha < len(t) * 0.5:
        return ""
    return t


def _strip_ui_junk(t):
    """Light filter for scoreboard/overlay zones: keep numbers, clock, scores."""
    t = re.sub(r"\s+", " ", t).strip(" \t.-_|,;:")
    if len(t) < 2:
        return ""
    if re.fullmatch(r"[\W_]+", t):
        return ""
    low = t.lower()
    if low in _GARBAGE_WORDS:
        return ""
    return t


class ScreenReader:
    def __init__(self, vision: VisionAI):
        self._vision = vision
        self._easyocr = None
        self._sct = mss.mss()  # single session for the whole app
        self._monitor = self._sct.monitors[1]
        self._w = self._monitor["width"]
        self._h = self._monitor["height"]
        self._thumb = None      # last change-detection thumbnail
        self._thumb_gray = None
        print(f"Screen: {self._w}x{self._h}")

    # ── capture & change detection ──────────────────────────────────

    def _grab_zone(self, zone):
        left_pct, top_pct, width_pct, height_pct = zone
        region = {
            "left": self._monitor["left"] + int(self._w * left_pct),
            "top": self._monitor["top"] + int(self._h * top_pct),
            "width": max(1, int(self._w * width_pct)),
            "height": max(1, int(self._h * height_pct)),
        }
        shot = self._sct.grab(region)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    def _thumbnail(self):
        """Tiny grayscale thumbnail used for cheap change detection."""
        small = self._grab_zone(FULL_ZONE).resize((THUMB_SIZE, max(1, THUMB_SIZE * 9 // 16)), Image.BILINEAR)
        return np.array(ImageOps.grayscale(small), dtype=np.float32)

    def screen_changed(self):
        """True if the screen changed since the last call. Cheap (~2ms)."""
        thumb = self._thumbnail()
        if self._thumb is None:
            self._thumb = thumb
            return True
        diff = float(np.mean(np.abs(thumb - self._thumb)))
        self._thumb = thumb
        return diff > CHANGE_SENSITIVITY

    # ── EasyOCR ─────────────────────────────────────────────────────

    def _get_reader(self):
        if self._easyocr is None:
            print("Loading EasyOCR model...")
            self._easyocr = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
            print("EasyOCR ready!")
        return self._easyocr

    def _prep(self, img):
        """Scale a captured zone for OCR: downscale big, upscale tiny."""
        w, h = img.size
        if w > OCR_MAX_WIDTH:
            scale = OCR_MAX_WIDTH / w
            img = img.resize((int(w * scale), max(1, int(h * scale))), Image.LANCZOS)
        elif min(w, h) < 120:
            scale = 2
            img = img.resize((w * scale, h * scale), Image.LANCZOS)
        return np.array(img)

    def _ocr_zone(self, zone, paragraph=True, detail=False, clean=True):
        reader = self._get_reader()
        img = self._prep(self._grab_zone(zone))
        try:
            results = reader.readtext(img, detail=1 if detail else 0,
                                      paragraph=paragraph)
        except Exception:
            return []
        if detail:
            return results
        texts = []
        for item in results:
            t = item if isinstance(item, str) else item[1]
            if clean:
                t = _clean_text(t)
            else:
                t = _strip_ui_junk(t)
            if t and t not in texts:
                texts.append(t)
        return texts

    # ── selected-item detection ─────────────────────────────────────

    def _detect_selected(self, results, gray):
        """Pick the item sitting on a bright selection pill.

        EA FC highlights the selected menu row with a bright bar. We look
        for the OCR box whose surrounding band is brightest AND clearly
        lighter than the text strokes sitting on it (selected = bright pill
        with dark text; unselected = dark background with light text).
        """
        best = ("", 0.0)
        for (bbox, text, conf) in results:
            t = _clean_text(text)
            if not t or len(t) < 3 or conf < 0.35:
                continue
            pts = np.array(bbox, dtype=np.int32)
            y_min = max(0, pts[:, 1].min()); y_max = min(gray.shape[0], pts[:, 1].max())
            x_min = max(0, pts[:, 0].min()); x_max = min(gray.shape[1], pts[:, 0].max())
            if y_max <= y_min or x_max <= x_min:
                continue
            pad = 4
            py0 = max(0, y_min - pad); py1 = min(gray.shape[0], y_max + pad)
            px0 = max(0, x_min - pad); px1 = min(gray.shape[1], x_max + pad)
            pill = float(np.mean(gray[py0:py1, px0:px1]))
            if pill <= PILL_MIN_BRIGHTNESS:
                continue
            interior = gray[y_min:y_max, x_min:x_max]
            flat = np.sort(interior.ravel())
            dark = float(np.mean(flat[:max(1, flat.size // 4)]))
            above = gray[max(0, y_min - 8):max(0, y_min - 2), x_min:x_max]
            surround = float(np.mean(above)) if above.size else pill
            is_pill = (pill - dark > 40) or (pill - surround > 25)
            if is_pill and pill > best[1]:
                best = (t, pill)
        return best[0]

    # ── reads (hotkeys) ─────────────────────────────────────────────

    def read_menus(self):
        """F1: selected item first, then numbered options."""
        img = self._prep(self._grab_zone(MENU_ZONES["menu_left"]))
        gray = np.array(ImageOps.grayscale(Image.fromarray(img)))
        reader = self._get_reader()
        try:
            results = reader.readtext(img, detail=1, paragraph=False)
        except Exception:
            results = []
        selected = self._detect_selected(results, gray)
        items = []
        for (_, text, conf) in results:
            t = _clean_text(text)
            if t and conf >= 0.35 and t not in items:
                items.append(t)
        if not items:
            return "No menu text found"
        parts = []
        if selected:
            parts.append(f"Selected: {selected}")
        shown = items[:12]
        if len(shown) > 1 or not selected:
            numbered = ", ".join(f"{i} {t}" for i, t in enumerate(shown, 1))
            parts.append(f"Options: {numbered}")
        return ". ".join(parts)

    def read_summary(self):
        """F2: AI summary, aware of whether we're in menus or a match."""
        state = self.classify_state()
        parts = []
        if state == "match":
            parts.append("You are in a match.")
            parts.append(self.read_match_state())
            return ". ".join(p for p in parts if p)
        # Menu: summarize the left panel, and name the selected item
        img = self._grab_zone(MENU_ZONES["menu_left"])
        caption = self._vision.caption(img)
        if caption:
            parts.append(caption)
        selected = self.read_selected_item()
        if selected:
            parts.append(f"Selected: {selected}")
        return ". ".join(parts) if parts else "Could not read screen"

    def read_detail(self):
        """F3: right detail panel (OCR first, AI caption fallback)."""
        texts = self._ocr_zone(MENU_ZONES["menu_right"], paragraph=True)
        if texts:
            return ". ".join(texts[:20])
        img = self._grab_zone(MENU_ZONES["menu_right"])
        caption = self._vision.caption(img)
        return caption if caption else "No detail text found"

    def read_full_screen(self):
        """F5: everything on screen, fast path (no boxes, no paragraphs)."""
        texts = self._ocr_zone(FULL_ZONE, paragraph=False, detail=False)
        if texts:
            return ". ".join(texts[:40])
        return "No text detected on screen"

    def read_selected_item(self):
        """For auto-reader: just the highlighted menu item, if any."""
        img = self._prep(self._grab_zone(MENU_ZONES["menu_left"]))
        gray = np.array(ImageOps.grayscale(Image.fromarray(img)))
        reader = self._get_reader()
        try:
            results = reader.readtext(img, detail=1, paragraph=False)
        except Exception:
            return ""
        return self._detect_selected(results, gray)

    # ── match awareness ─────────────────────────────────────────────

    def read_match_state(self):
        """Score + clock from the top strip. Returns '' if none found."""
        texts = self._ocr_zone(TOP_STRIP, paragraph=False, detail=False, clean=False)
        joined = " ".join(texts)
        score = re.search(r"(\d{1,2})\s*[-–]\s*(\d{1,2})", joined)
        clock = re.search(r"\b(\d{1,2}:\d{2})\b", joined)
        parts = []
        if score:
            parts.append(f"Score: {score.group(1)} to {score.group(2)}")
        elif clock:
            parts.append(f"Score: 0 to 0")
        if clock:
            parts.append(f"Clock: {clock.group(1)}")
        return ". ".join(parts)

    def read_center_overlay(self):
        """Announce big overlay events (GOAL, HALF TIME, ...). Returns '' or event name."""
        texts = self._ocr_zone(CENTER_STRIP, paragraph=False, detail=False, clean=False)
        joined = " ".join(t.upper() for t in texts)
        for word, phrase in MATCH_EVENTS.items():
            if word in joined:
                return phrase
        return ""

    def classify_state(self):
        """'menu' | 'match' | 'loading' | 'unknown' — cheap heuristics."""
        texts = self._ocr_zone(TOP_STRIP, paragraph=False, detail=False, clean=False)
        joined = " ".join(texts)
        if re.search(r"\b\d{1,2}:\d{2}\b", joined) or re.search(r"\d\s*[-–]\s*\d", joined):
            return "match"
        center = self._grab_zone((0.30, 0.25, 0.40, 0.40))
        center_mean = float(np.mean(ImageOps.grayscale(center)))
        strip = self._grab_zone(TOP_STRIP)
        strip_mean = float(np.mean(ImageOps.grayscale(strip)))
        overlay = self.read_center_overlay()
        if overlay:
            return "match"
        if center_mean > 80:
            return "match"      # bright pitch = gameplay (80 = dim/night stadiums)
        if strip_mean > 60:
            return "match"      # bright scoreboard strip = in a match
        return "menu"


# ─── Auto-Reader (menus + match events) ─────────────────────────────

class AutoReader:
    def __init__(self, speech: Speech, reader: ScreenReader):
        self._speech = speech
        self._reader = reader
        self._running = False
        self._thread = None
        self._last_item = ""
        self._last_score = ""
        self._last_overlay = ""
        self._last_state = "menu"
        self._last_state_check = 0.0
        self._last_match_scan = 0.0
        self._last_ocr_at = 0.0
        self.busy = False  # set True during manual reads to pause auto

    @property
    def active(self):
        return self._running

    def start(self):
        if self._running:
            return
        self._running = True
        self._last_item = ""
        self._last_score = ""
        self._last_overlay = ""
        self._last_state = "menu"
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
                if self.busy:
                    time.sleep(0.4)
                    continue

                if not is_game_foreground():
                    self._last_item = ""
                    self._last_score = ""
                    self._last_overlay = ""
                    time.sleep(1.0)
                    continue

                # Skip OCR entirely when nothing on screen changed — this is
                # what keeps the game smooth.
                if not self._reader.screen_changed():
                    time.sleep(AUTO_SCAN_INTERVAL)
                    continue

                now = time.time()
                if now - self._last_state_check > STATE_CHECK_INTERVAL:
                    state = self._reader.classify_state()
                    self._last_state_check = now
                    if state == "match" and self._last_state != "match":
                        self._speech.speak("Match started")
                        self._last_item = ""
                    elif state != "match" and self._last_state == "match":
                        self._speech.speak("Back in the menus")
                    self._last_state = state

                if self._last_state == "match":
                    self._match_scan(now)
                else:
                    self._menu_scan()

                time.sleep(AUTO_SCAN_INTERVAL)

            except Exception as e:
                print(f"Auto-reader error: {e}")
                time.sleep(1.0)

    def _menu_scan(self):
        item = self._reader.read_selected_item()
        if item and item != self._last_item:
            print(f"  [auto] {item[:100]}")
            self._speech.speak(item)
            self._last_item = item
        elif not item:
            self._last_item = ""

    def _match_scan(self, now):
        if now - self._last_match_scan < MATCH_SCAN_INTERVAL:
            return
        self._last_match_scan = now

        overlay = self._reader.read_center_overlay()
        if overlay and overlay != self._last_overlay:
            print(f"  [event] {overlay}")
            self._speech.speak(overlay)
            self._last_overlay = overlay

        score = self._reader.read_match_state()
        if score:
            m = re.search(r"Score: (\d{1,2}) to (\d{1,2})", score)
            key = f"{m.group(1)}-{m.group(2)}" if m else score
            if key != self._last_score:
                print(f"  [score] {score}")
                self._speech.speak(score)
                self._last_score = key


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
                       keyboard.Key.f5, keyboard.Key.f6) and not is_game_foreground():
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
                self._speech.speak("Auto reader on" if is_on else "Auto reader off")

            elif key == keyboard.Key.f5:
                self._speech.speak("Reading full screen")
                self._do_read("F5", self._reader.read_full_screen)

            elif key == keyboard.Key.f6:
                self._speech.speak("Reading match state")
                self._do_read("F6", self._reader.read_match_state)

        except Exception as e:
            print(f"Hotkey error: {e}")

    def stop(self):
        self._auto.stop()
        if self._listener:
            self._listener.stop()


# ─── Entry Point ────────────────────────────────────────────────────

def main():
    print("=== FC 26 Accessibility Mod (Vision AI) v1.1.0 ===")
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
    print("  F1 = Read Menus        (selected item + options)")
    print("  F2 = AI Screen Summary  (Florence-2)")
    print("  F3 = Read Detail Panel  (EasyOCR)")
    print("  F4 = Toggle Auto-Reader")
    print("  F5 = Full Screen Read   (EasyOCR)")
    print("  F6 = Read Match State   (score + clock)")
    print()
    print("During a match the mod announces goals, half/full time,")
    print("and key events automatically.")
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