"""Run the voice loop on a Reachy Mini (or its simulator): listen, nod along, answer with a generated move.

  # the brain: the server with a voice model (a laptop, or the Space)
  python -m rmr.server --voice-model mszarski/reachy-voice:student/v8-dpo --ckpt hf://mszarski/reachy-motion-generator/generator_v2.pt
  # the body: on the robot, or any machine that reaches its daemon
  python -m rmr.robot --server http://localhost:7860                       # robot microphone, hands-free
  python -m rmr.robot --server http://localhost:7860 --wav talk.wav        # a recording instead of the mic
  python -m rmr.robot --play move.json                                     # just play a move

Every 1/25 s the loop reads the microphone, steps ``rmr.listen.Listener`` and, unless it is answering, sends the
listening pose with ``ReachyMini.set_target``. When a turn ends (0.7 s of silence after 0.6 s of speech) it posts the
turn to ``/api/respond?stream=1`` and plays the first move as soon as the server sends it, frame by frame at 25 Hz,
then eases back into listening. Turns that end while it is answering are dropped, like the viewer's hands-free mode.

The robot client needs only ``reachy_mini`` and numpy; the models stay on the server. A simulated robot for testing:
``reachy-mini-daemon --sim --headless --no-media`` (MuJoCo), then ``--wav``.
"""
import io
import json
import random
import threading
import time
import urllib.request

import numpy as np

from .listen import Listener, mood_style
from .motion import FPS
from .reach import se3_interp

SR = 16000
PREROLL = 0.3     # s of audio kept before the turn's first speech frame
BLEND_S = 0.4     # s to ease between listening and a move, matching visualizer/src/Player.js
SESSION = f"robot{int(time.time())}"   # one conversation per run: the server keeps its last lines as context


def wav_bytes(x, sr=SR):
    import soundfile as sf

    b = io.BytesIO()
    sf.write(b, np.asarray(x, np.float32), sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def respond_stream(server, wav, n=1, headers=None):
    """POST a turn to the server; yield its stages (heard, [react,] motion, done)."""
    req = urllib.request.Request(f"{server.rstrip('/')}/api/respond?stream=1&session={SESSION}&n={n}"
                                 f"&seed={int(time.time()) % 100000}",
                                 wav, {"content-type": "audio/wav", **(headers or {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            if line.strip():
                part = json.loads(line)
                if part.get("stage") == "error":
                    raise RuntimeError(part["detail"])
                yield part


def idle_move(server, silence, headers=None):
    """GET an idle move (rmr.idle via /api/idle) for after ``silence`` seconds of quiet, biased by session mood."""
    url = (f"{server.rstrip('/')}/api/idle?silence={int(silence)}&seed={int(time.time() * 1000) % 1000000}"
           f"&session={SESSION}")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60) as r:
        return json.load(r)["moves"][0]


def listening_target(state):
    """``Listener.step`` output (9-DoF) -> ``(head 4x4, antennas)`` for ``set_target``."""
    from .motion import traj_to_move

    f = traj_to_move(np.asarray([state]))["set_target_data"][0]
    return np.asarray(f["head"]), np.asarray(f["antennas"])


def _ease(u):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0.0, 1.0))


class Body:
    """Sends poses to the robot at 25 Hz: the listening pose, or a move when one is playing, with smooth 0.4 s blends."""

    def __init__(self, mini, blend_s=BLEND_S):
        self.mini, self.move, self.i, self.lock = mini, None, 0, threading.Lock()
        self.idle = False
        self.blend_n = max(0, int(round(blend_s * FPS)))
        self.last = None                 # (head 4x4, antennas (2,), body_yaw)
        self.last_listen_head = np.eye(4)
        self.return_step = 0
        try:
            from .reach import Reach
            self.reach = Reach()
        except Exception:
            self.reach = None

    def _ramp(self, src, dst):
        H0, a0, y0 = src
        H1, a1, y1 = np.asarray(dst["head"], float), np.asarray(dst["antennas"], float), float(dst.get("body_yaw", 0.0))
        if self.blend_n <= 0 or (np.allclose(H0, H1, atol=1e-4) and np.allclose(a0, a1, atol=1e-4) and abs(y0 - y1) < 1e-4):
            return []
        ramp = []
        for k in range(1, self.blend_n):
            w = float(_ease(k / self.blend_n))
            H = se3_interp(H0, H1, w)
            yaw = (1.0 - w) * y0 + w * y1
            if self.reach is not None and not self.reach.reachable(H, yaw):
                H, yaw = H0, y0
            ramp.append({"head": H.tolist(), "antennas": ((1.0 - w) * a0 + w * a1).tolist(), "body_yaw": yaw})
        return ramp

    def play(self, move, idle=False):
        frames = list(move["set_target_data"])
        with self.lock:
            ramp = self._ramp(self.last, frames[0]) if (self.last is not None and frames) else []
            self.move, self.i, self.idle, self.return_step = ramp + frames, 0, idle, 0

    def stop_idle(self):
        """Someone spoke: drop an idle move at once (an answer keeps playing) and ease back to listening."""
        with self.lock:
            if self.move is not None and self.idle:
                self.move, self.return_step = None, self.blend_n

    @property
    def busy(self):
        return self.move is not None

    def _send(self, head, antennas, body_yaw):
        H = np.asarray(head, float)
        ant = np.asarray(antennas, float)
        yaw = float(body_yaw)
        self.last = (H, ant, yaw)
        self.mini.set_target(head=H, antennas=ant.tolist(), body_yaw=yaw)

    def tick(self, listening_state):
        with self.lock:
            if self.move is not None:
                f = self.move[self.i]
                self.i += 1
                if self.i >= len(self.move):
                    self.move, self.return_step = None, self.blend_n
                self._send(f["head"], f["antennas"], f.get("body_yaw", 0.0))
                return
            if listening_state is None:
                return
            head, ant = listening_target(listening_state)
            if self.reach is not None:
                if self.reach.reachable(head, 0.0):
                    self.last_listen_head = head
                else:
                    head = self.last_listen_head
            yaw = 0.0
            if self.return_step > 0 and self.last is not None and self.blend_n > 0:
                w = float(_ease(1.0 - self.return_step / (self.blend_n + 1)))
                self.return_step -= 1
                H0, a0, y0 = self.last
                cand, cyaw = se3_interp(H0, head, w), (1.0 - w) * y0
                if self.reach is None or self.reach.reachable(cand, cyaw):
                    head, yaw = cand, cyaw
                ant = (1.0 - w) * a0 + w * ant
            self._send(head, ant, yaw)


def mic_frames(mini=None, wav=None, tail=4.0):
    """Yield 1/25 s frames of 16 kHz mono audio, in real time: from a file (then ``tail`` s of silence) or the robot."""
    hop = SR // FPS
    if wav is not None:
        from .voice import load_audio

        x = np.concatenate([load_audio(wav), np.zeros(int(tail * SR), np.float32)])
        t0 = time.monotonic()
        for i in range(len(x) // hop):
            time.sleep(max(0.0, t0 + i / FPS - time.monotonic()))
            yield x[i * hop:(i + 1) * hop]
        return
    from scipy.signal import butter, sosfilt, sosfilt_zi

    mini.media.start_recording()
    try:
        rate = int(mini.media.get_input_audio_samplerate())
        sos = butter(4, min(7200.0, 0.45 * min(rate, SR)) / (rate / 2), output="sos") if rate > SR else None
        zi = sosfilt_zi(sos) * 0.0 if sos is not None else None
        step, phase, prev, buf = rate / SR, 0.0, 0.0, np.zeros(0, np.float32)
        while True:
            s = mini.media.get_audio_sample()
            if s is None:
                time.sleep(0.005)
                continue
            s = (s.mean(1) if s.ndim == 2 else s).astype(np.float32)
            if not len(s):
                continue
            if sos is not None:
                s, zi = sosfilt(sos, s, zi=zi)
                s = s.astype(np.float32)
            if rate != SR:
                ext = np.concatenate([[prev], s])
                pos = np.arange(phase, len(s), step)
                idx = np.floor(pos).astype(int)
                frac = pos - idx
                prev = float(s[-1])
                phase = float(pos[-1] + step - len(s)) if len(pos) else phase - len(s)
                s = ((1.0 - frac) * ext[idx] + frac * ext[idx + 1]).astype(np.float32)
            buf = np.concatenate([buf, s])
            while len(buf) >= hop:
                yield buf[:hop]
                buf = buf[hop:]
    finally:
        mini.media.stop_recording()


def run(mini, server, frames, n=1, headers=None, log=print, head=None, idle=True):
    """The voice loop. Returns the list of ``(t, event)`` it went through (for tests and logs).
    ``head``: an optional ``rmr.listen_model.LearnedHead`` for the head motion while listening. ``idle``: when the
    room has been quiet (``rmr.idle.QUIET_S``), now and then play an idle move from the server."""
    from .idle import GAP_S, QUIET_S
    lis, body, ring, events = Listener(head=head), Body(mini), [], []

    def answer(audio, t):
        t0 = time.monotonic()
        try:
            for part in respond_stream(server, wav_bytes(audio), n, headers):
                waited = f"+{time.monotonic() - t0:.1f}s"
                if part["stage"] == "heard":
                    log(f"  {waited:>7} heard: {part['heard'].get('text')!r} (voice: {part['heard'].get('emotion')})")
                elif part["stage"] == "react":          # the feeling, read: react at once (rmr.react)
                    body.play(part["moves"][0])
                    log(f"  {waited:>7} reacting: {part.get('feeling')}")
                elif part["stage"] == "motion":
                    body.play(part["moves"][0])
                    events.append((round(lis.t, 2), "answer"))
                    log(f"  {waited:>7} moving: {part.get('idea') or part['recipe']}")
                elif part["stage"] == "done":
                    if part.get("mood"):
                        lis.style = mood_style(part["mood"])
                    if part.get("reading"):
                        log(f"  {waited:>7} reading: {part['reading']}")
        except Exception as e:
            log(f"[{t:5.1f}s] response failed: {type(e).__name__}: {e}")
        finally:
            pending.clear()

    pending, next_idle = [], QUIET_S

    def fetch_idle(silence):
        try:
            move = idle_move(server, silence, headers)
            if lis.since_voice >= QUIET_S and not body.busy:
                body.play(move, idle=True)
                events.append((round(lis.t, 2), "idle"))
        except Exception as e:
            log(f"  idle failed: {type(e).__name__}: {e}")
        finally:
            pending.clear()

    for x in frames:
        ring.append(x)
        del ring[:-30 * FPS]
        state = lis.step(float(10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-10)))
        if lis.since_voice == 0:
            body.stop_idle()
        body.tick(state)
        if (idle and not pending and not body.busy and lis.since_voice >= QUIET_S and lis.t >= next_idle):
            next_idle = lis.t + random.uniform(*GAP_S)
            pending.append(threading.Thread(target=fetch_idle, args=(min(lis.since_voice, lis.t),), daemon=True))
            pending[0].start()
        if lis.turn_end and not pending and (not body.busy or body.idle):
            start, end = lis.turn_end
            k = int(round((end - start + PREROLL) * FPS))
            audio = np.concatenate(ring[-k:])
            events.append((round(lis.t, 2), "turn"))
            log(f"[{lis.t:5.1f}s] your turn ended ({len(audio) / SR:.1f} s), thinking…")
            pending.append(threading.Thread(target=answer, args=(audio, lis.t), daemon=True))
            pending[0].start()
    while pending or body.busy:            # let the last answer finish
        body.tick(lis.step(-100.0))
        time.sleep(1 / FPS)
    events += [e for e in lis.events if e[1] in ("nod", "nod2", "perk")]
    return sorted(events)


def main():
    import argparse

    ap = argparse.ArgumentParser(prog="python -m rmr.robot", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://localhost:7860", help="rmr.server (with --voice-model) or the Space")
    ap.add_argument("--wav", help="use a recording instead of the robot's microphone")
    ap.add_argument("--play", help="just play this move JSON and exit")
    ap.add_argument("--host", default="reachy-mini.local")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--listener-model", help="learned listener weights (JSON, CC-BY-NC) instead of the rule-based nods")
    ap.add_argument("--no-idle", action="store_true", help="stay still between conversations")
    a = ap.parse_args()
    from reachy_mini import ReachyMini

    with ReachyMini(host=a.host, media_backend="no_media" if (a.wav or a.play) else "default") as mini:
        _main(a, mini)


def _main(a, mini):
    import os

    if a.play:
        with open(a.play) as f:
            move = json.load(f)
        body = Body(mini)
        body.play(move)
        while body.busy:
            body.tick(None)
            time.sleep(1 / FPS)
        return
    headers = {"authorization": f"Bearer {os.environ['HF_TOKEN']}"} if "hf.space" in a.server else None
    head = None
    if a.listener_model:
        from .listen_model import LearnedHead
        with open(a.listener_model) as f:
            head = LearnedHead(json.load(f))
    run(mini, a.server, mic_frames(mini, a.wav), a.n, headers, head=head, idle=not a.no_idle)


if __name__ == "__main__":
    main()
