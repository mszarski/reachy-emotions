"""Ratings in the loop: every voice turn gets an id, and a thumbs up / down on it is logged for training.

The server remembers the last ``MAX_TURNS`` turns (what it heard, the answer, the recipe, which responder answered)
in memory. ``POST /api/feedback {"turn", "rating": 1 | -1}`` appends the turn and its rating to
``<dir>/ratings.jsonl``; with ``"save_audio": true`` (the viewer's opt-in) the recording is kept too, as
``<dir>/audio/<turn>.wav``. Nothing is written for turns nobody rated.

With ``repo`` (a private Hugging Face dataset, env ``FEEDBACK_REPO`` on the live Space, whose disk does not
persist), a ``huggingface_hub.CommitScheduler`` pushes the folder every ``every`` minutes. These ratings feed the
reward model and preference tuning (scripts/dpo_from_ratings.py, docs/ROADMAP.md).

Puppeteered clips (visualizer/puppet.html, ``POST /api/clips``) are saved the same way, as
``<dir>/clips/<id>.json`` (a move with its feeling word): new real motion for training the generator.
"""
import json
import os
import threading
import time
import uuid
from collections import OrderedDict

MAX_TURNS = 500
MAX_AUDIO_BYTES = 64_000_000


class Turns:
    """The last ``MAX_TURNS`` voice turns, by id, with raw audio capped at ``MAX_AUDIO_BYTES``."""

    def __init__(self, max_turns=MAX_TURNS, max_audio_bytes=MAX_AUDIO_BYTES):
        self.max_turns, self.max_audio_bytes = max_turns, max_audio_bytes
        self.turns, self.audio_bytes, self.lock = OrderedDict(), 0, threading.Lock()

    def new(self, session, audio):
        tid = uuid.uuid4().hex[:12]
        n = len(audio) if audio else 0
        with self.lock:
            self.turns[tid] = {"turn": tid, "session": session or "", "time": time.time(), "_audio": audio}
            self.audio_bytes += n
            while len(self.turns) > self.max_turns:
                _, old = self.turns.popitem(last=False)
                self.audio_bytes -= len(old.get("_audio") or b"")
            if self.audio_bytes > self.max_audio_bytes:
                for k, old in self.turns.items():
                    if k == tid or not old.get("_audio"):
                        continue
                    self.audio_bytes -= len(old.pop("_audio"))
                    if self.audio_bytes <= self.max_audio_bytes:
                        break
        return tid

    def update(self, tid, **kw):
        with self.lock:
            if tid in self.turns:
                self.turns[tid].update(kw)

    def drop_audio(self, tid):
        with self.lock:
            if tid in self.turns and self.turns[tid].get("_audio"):
                self.audio_bytes -= len(self.turns[tid].pop("_audio"))

    def get(self, tid):
        with self.lock:
            return dict(self.turns[tid]) if tid in self.turns else None


class FeedbackLog:
    def __init__(self, folder, repo=None, every=5):
        self.folder, self.lock = folder, threading.Lock()
        os.makedirs(os.path.join(folder, "audio"), exist_ok=True)
        os.makedirs(os.path.join(folder, "clips"), exist_ok=True)
        self.scheduler = None
        if repo:
            from huggingface_hub import CommitScheduler

            self.scheduler = CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=folder, every=every,
                                             private=True, path_in_repo="live")

    def add(self, turn, rating, save_audio=False, note="", turns=None):
        audio = turn.pop("_audio", None)
        rec = {**turn, "rating": int(rating), "note": note[:500], "rated_at": time.time(), "audio": None}
        lock = self.scheduler.lock if self.scheduler else self.lock
        with lock:
            if save_audio:
                rel = f"audio/{turn['turn']}.wav"
                dst = os.path.join(self.folder, rel)
                if audio:
                    with open(dst, "wb") as f:
                        f.write(audio)
                    if turns is not None:
                        turns.drop_audio(turn["turn"])
                if audio or os.path.exists(dst):
                    rec["audio"] = rel
            with open(os.path.join(self.folder, "ratings.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def add_clip(self, label, description, move, mirror=True):
        cid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        rec = {"id": cid, "label": label, "description": description, "mirror": bool(mirror), "time": time.time(),
               "move": move}
        lock = self.scheduler.lock if self.scheduler else self.lock
        with lock:
            with open(os.path.join(self.folder, "clips", cid + ".json"), "w") as f:
                json.dump(rec, f)
        return cid

    def add_page_ratings(self, collection, rater, votes):
        rec = {"collection": collection, "rater": rater, "updated": time.time(), "votes": votes}
        lock = self.scheduler.lock if self.scheduler else self.lock
        with lock:
            with open(os.path.join(self.folder, "page_ratings.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec
