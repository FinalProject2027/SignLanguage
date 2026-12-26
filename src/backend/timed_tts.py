"""AsynchronousTTSEngine with real timestamps (Member 4, Person B).

A subclass of Member 3's engine: speak_async() works exactly the same, but
the worker thread records times (time.perf_counter) into the metadata dict
that was passed to speak_async():

  t_dequeued           the worker picked the text up
  t_started_utterance  pyttsx3's 'started-utterance' event. On Windows (SAPI5)
                       this fires when pyttsx3 BEGINS the speak call, before
                       any audio exists, so it is NOT the start of sound.
  t_playback           the FIRST 'started-word' event: the speech engine
                       reports that it is now speaking the first word.
                       This is our best measure of the start of audio.
  t_finished           the speech engine reported the utterance FINISHED

The original engine never wrote any times, so a latency taken right after
speak_async() returns only measures how fast the text was put in a queue.
"""
import queue
import time

import pyttsx3

from .tts_engine import AsynchronousTTSEngine


class TimedTTSEngine(AsynchronousTTSEngine):
    def speak_async(self, text: str, metadata: dict = None) -> None:
        # The original writes "metadata or {}", which replaces an EMPTY dict
        # with a new one, so the caller never sees the times. Keep the caller's dict.
        if text:
            with self.queue.mutex:
                self.queue.queue.clear()
            self.queue.put((text, metadata if metadata is not None else {}))

    def _tts_worker_loop(self) -> None:
        engine = pyttsx3.init()          # created inside the thread (Windows COM)
        engine.setProperty("rate", self.voice_speed)
        engine.setProperty("volume", self.volume)
        current = {"meta": None}

        def on_utterance_started(name):
            meta = current["meta"]
            if meta is not None and "t_started_utterance" not in meta:
                meta["t_started_utterance"] = time.perf_counter()

        def on_word(name, location, length):
            meta = current["meta"]
            if meta is not None and "t_playback" not in meta:
                meta["t_playback"] = time.perf_counter()

        def on_finished(name, completed):
            meta = current["meta"]
            if meta is not None:
                meta["t_finished"] = time.perf_counter()

        engine.connect("started-utterance", on_utterance_started)
        engine.connect("started-word", on_word)
        engine.connect("finished-utterance", on_finished)

        while self.is_running:
            try:
                text, metadata = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            current["meta"] = metadata
            metadata["t_dequeued"] = time.perf_counter()
            engine.say(text)
            engine.runAndWait()
            self.queue.task_done()