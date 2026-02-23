import glob
import os
import random
import threading
import time
from queue import Empty, Queue

try:
    import pygame
except Exception:
    pygame = None


class SoundManager:
    """Thread-safe FIFO voice queue manager (single playback, no overlap)."""

    def __init__(self, sounds_dir="sounds", default_cooldown=1.2):
        self.sounds_dir = sounds_dir
        self.default_cooldown = float(default_cooldown)
        self.enabled = False

        self._queue = Queue()
        self._stop_event = threading.Event()
        self._worker = None
        self._lock = threading.Lock()
        self._last_played_at = {}
        self._channel = None

        self.sound_variants = {
            "accept": self._resolve_variants("accepted"),
            "please_exit": self._resolve_variants("please_exit"),
            "waiting": self._resolve_variants("waiting"),
            "reject": self._resolve_variants("rejected"),
            "product_enter": self._resolve_variants("product_enter"),
        }

        self.cooldowns = {
            "waiting": 1.5,
            "accept": 0.7,
            "reject": 0.7,
            "product_enter": 0.8,
            "please_exit": 0.3,
        }

        self._init_mixer()

    def _resolve_variants(self, base_name):
        patterns = [
            os.path.join(self.sounds_dir, f"{base_name}.wav"),
            os.path.join(self.sounds_dir, f"{base_name}*.wav"),
        ]
        candidates = []
        for pattern in patterns:
            candidates.extend(glob.glob(pattern))
        return sorted({os.path.abspath(p) for p in candidates if os.path.isfile(p)})

    def _init_mixer(self):
        if pygame is None:
            return
        try:
            pygame.mixer.init()
            self._channel = pygame.mixer.Channel(0)
            self.enabled = True
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()
        except Exception:
            self.enabled = False

    def _is_on_cooldown(self, sound_type):
        now = time.time()
        last = self._last_played_at.get(sound_type, 0.0)
        cooldown = self.cooldowns.get(sound_type, self.default_cooldown)
        if now - last < cooldown:
            return True
        self._last_played_at[sound_type] = now
        return False

    def _pick_variant(self, sound_type):
        variants = self.sound_variants.get(sound_type, [])
        if not variants:
            return None
        return random.choice(variants)

    def enqueue_sound(self, sound_type, sequence):
        """Public FIFO enqueue API used by all play_* methods."""
        if not self.enabled:
            return
        with self._lock:
            if self._is_on_cooldown(sound_type):
                return
            self._queue.put((sound_type, list(sequence)))

    def _play_file_blocking(self, filepath):
        if not filepath or not os.path.exists(filepath) or not self.enabled:
            return
        try:
            sound = pygame.mixer.Sound(filepath)
            self._channel.play(sound)
            while self._channel.get_busy() and not self._stop_event.is_set():
                time.sleep(0.01)
        except Exception:
            pass

    def _worker_loop(self):
        while not self._stop_event.is_set():
            try:
                _, sequence = self._queue.get(timeout=0.1)
            except Empty:
                continue

            try:
                for path in sequence:
                    if self._stop_event.is_set():
                        break
                    self._play_file_blocking(path)
            finally:
                self._queue.task_done()

    def play_accept(self):
        accepted = self._pick_variant("accept")
        please_exit = self._pick_variant("please_exit")
        sequence = [path for path in [accepted, please_exit] if path]
        if sequence:
            self.enqueue_sound("accept", sequence)

    def play_waiting(self):
        waiting = self._pick_variant("waiting")
        if waiting:
            self.enqueue_sound("waiting", [waiting])

    def play_reject(self, parts=None):
        _ = parts
        reject = self._pick_variant("reject")
        if reject:
            self.enqueue_sound("reject", [reject])

    def play_product_enter(self):
        product_enter = self._pick_variant("product_enter")
        if product_enter:
            self.enqueue_sound("product_enter", [product_enter])

    def stop(self):
        self._stop_event.set()
        if self.enabled and pygame is not None:
            try:
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except Exception:
                        break
                pygame.mixer.stop()
                pygame.mixer.quit()
            except Exception:
                pass
