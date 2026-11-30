"""Voice in: audio -> transcript + how the speaker sounds, with openly licensed models that run locally on CPU.

  from rmr.voice import Listener
  heard = Listener().hear("clip.wav")     # {"text", "emotion", "probs", "arousal", "valence", "dominance", ...}

- Speech to text: Whisper (``openai/whisper-large-v3-turbo`` on a GPU, ``openai/whisper-small`` on a CPU; MIT).
- Emotion: ``3loi/SER-Odyssey-Baseline-WavLM-Categorical`` (MIT) and ``...-Multi-Attributes`` (MIT), the Odyssey 2024
  challenge baselines, trained on MSP-Podcast (natural podcast speech) by the lab that built it. Other candidates are
  wired in for ``scripts/eval_voice_emotion.py``.

These read how someone *sounds* (expressed emotion), not what they feel, and are often wrong on natural speech
(see docs/results/voice.md): treat them as a soft cue next to the words.
"""
import io

import numpy as np

SR = 16000
CANON = ["neutral", "happy", "sad", "angry"]          # the four every candidate model can say

# model id -> (labels in model order, mapping to CANON or None)
MODELS = {
    "msp": "3loi/SER-Odyssey-Baseline-WavLM-Categorical",
    "msp-dims": "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes",
    "speechbrain": "speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    "acted": "Dpngtm/wav2vec2-emotion-recognition",
}
TO_CANON = {"neutral": "neutral", "neu": "neutral", "calm": "neutral", "happy": "happy", "hap": "happy", "joy": "happy",
            "sad": "sad", "sadness": "sad", "angry": "angry", "ang": "angry", "anger": "angry"}


def load_audio(src):
    """Path, bytes or (array, rate) -> float32 mono at 16 kHz."""
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(src, tuple):
        x, sr = src
    else:
        x, sr = sf.read(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src, dtype="float32", always_2d=True)
        x = x.mean(1)
    x = np.asarray(x, np.float32)
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
    return x


def _msp_model(repo):
    """The Odyssey 2024 baseline (WavLM-large + attentive statistics pooling + MLP head), rebuilt here so that
    loading it needs no remote code; the weights load strictly from the repo's safetensors."""
    import json

    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    d = cfg["hidden_size"]

    class Pool(nn.Module):           # attentive statistics pooling (Okabe et al. 2018), as in the repo's code
        def __init__(self):
            super().__init__()
            self.sap_linear = nn.Linear(d, d)
            self.attention = nn.Parameter(torch.zeros(d, 1))

        def forward(self, x):
            w = torch.softmax((torch.tanh(self.sap_linear(x)) @ self.attention).squeeze(-1), dim=1).unsqueeze(-1)
            mu = (x * w).sum(1)
            return torch.cat([mu, ((x ** 2 * w).sum(1) - mu ** 2).clamp(min=1e-5).sqrt()], -1)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.ModuleList([nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.ReLU(), nn.Dropout(0.5))])
            self.out = nn.Sequential(nn.Linear(d, cfg["num_classes"]))

        def forward(self, x):
            for f in self.fc:
                x = f(x)
            return self.out(x)

    class SER(nn.Module):
        def __init__(self):
            super().__init__()
            self.ssl_model = AutoModel.from_config(AutoConfig.from_pretrained(cfg["ssl_type"]))
            self.pool_model, self.ser_model = Pool(), Head()

        def forward(self, wav):
            return self.ser_model(self.pool_model(self.ssl_model(wav).last_hidden_state))

    m = SER()
    sd = load_file(hf_hub_download(repo, "model.safetensors"))
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "masked_spec_embed" not in k]
    if missing or unexpected:
        raise RuntimeError(f"{repo}: weights do not fit (missing {missing[:3]}, unexpected {unexpected[:3]})")
    m.eval()
    m.mean, m.std = cfg["mean"], cfg["std"]
    m.labels = [cfg["id2label"][str(i)].lower() for i in range(cfg["num_classes"])]
    return m


class EmotionModel:
    """``predict(wav16k)`` -> ``{label: probability}`` in the model's own labels (lower-case)."""

    def __init__(self, name="msp", device="cpu"):
        import torch

        self.name, self.torch, self.device = name, torch, device
        self.dt = torch.float16 if str(device).startswith("cuda") else torch.float32
        if name in ("msp", "msp-dims"):
            self.m = _msp_model(MODELS[name]).to(device=device, dtype=self.dt)
            self.labels = self.m.labels
        elif name == "speechbrain":
            from speechbrain.inference.interfaces import foreign_class

            self.m = foreign_class(source=MODELS[name], pymodule_file="custom_interface.py",
                                   classname="CustomEncoderWav2vec2Classifier")
            self.labels = [self.m.hparams.label_encoder.decode_ndim(i) for i in range(4)]
        elif name == "acted":
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            self.fe = AutoFeatureExtractor.from_pretrained(MODELS[name])
            self.m = AutoModelForAudioClassification.from_pretrained(MODELS[name]).eval()
            self.labels = [self.m.config.id2label[i].lower() for i in range(len(self.m.config.id2label))]
        else:
            raise ValueError(f"unknown emotion model {name!r}: {list(MODELS)}")

    def predict(self, wav):
        torch = self.torch
        with torch.no_grad():
            if self.name in ("msp", "msp-dims"):
                x = torch.as_tensor((wav - self.m.mean) / (self.m.std + 1e-6), dtype=self.dt,
                                    device=self.device).unsqueeze(0)
                out = self.m(x)[0].float().cpu()
                if self.name == "msp-dims":       # attributes, roughly 0..1
                    return {k: float(v) for k, v in zip(self.labels, out)}
                p = torch.softmax(out, -1)
            elif self.name == "speechbrain":
                out_prob = self.m.classify_batch(torch.tensor(wav).unsqueeze(0))[0][0]
                p = out_prob.exp() if out_prob.max() <= 0 else out_prob      # log-probabilities or probabilities
                p = p / p.sum()
            else:
                inp = self.fe(wav, sampling_rate=SR, return_tensors="pt")
                p = torch.softmax(self.m(**inp).logits[0], -1)
        return {k: float(v) for k, v in zip(self.labels, p)}

    def canon(self, probs):
        """Probabilities restricted to ``CANON`` and renormalised."""
        q = {c: 0.0 for c in CANON}
        for k, v in probs.items():
            if k in TO_CANON:
                q[TO_CANON[k]] += v
        s = sum(q.values()) or 1.0
        return {k: v / s for k, v in q.items()}


DIMS = ("arousal", "dominance", "valence")
# Mean attributes of the tone bank (scripts/tone_bank.py: the voice model on all of CREMA-D), the level the
# licence-clean students were trained at. Conversational speech on a headset (AMI) reads close to it; TV dialogue
# (MELD) reads about 0.2 higher on every attribute.
REFERENCE = {"arousal": 0.404, "dominance": 0.446, "valence": 0.376}
# ... and its mean category probabilities: the voice model hardly ever says "happy" on CREMA-D (5%), but on TV
# dialogue it says it for 40% of clips (laugh tracks, loud delivery), on meeting talk for 16%.
REFERENCE_PROBS = {"angry": 0.1516, "sad": 0.3086, "happy": 0.0451, "surprise": 0.0964, "fear": 0.069,
                   "disgust": 0.027, "contempt": 0.0347, "neutral": 0.2676}


class Calibration:
    """Per-device level correction of arousal / dominance / valence.

    The attributes depend on the microphone, the room and the speaker as much as on the feeling, so an absolute
    0.55 valence means "happy" on one device and "flat" on another. This keeps a running mean of the readings coming
    from one device (or conversation) and shifts each reading so that mean sits at ``REFERENCE``. ``prior_n`` pseudo
    readings at the reference keep the first few utterances from swinging it. ``fixed`` (a dict of means) calibrates a
    whole recorded set at once instead (evaluation on another corpus).

    With ``probs=True`` the category probabilities get the same treatment (a prior-shift correction): each is scaled
    by ``REFERENCE_PROBS[k] / device mean[k]`` and renormalised, and the top emotion and its confidence are recomputed.
    A device that says "happy" for everyone stops sounding like a room full of happy people.
    """

    def __init__(self, prior_n=20, ref=REFERENCE, fixed=None, probs=False, ref_probs=REFERENCE_PROBS, fixed_probs=None):
        self.ref, self.fixed = dict(ref), fixed
        self.n, self.sum = prior_n, {k: ref[k] * prior_n for k in DIMS}
        self.probs, self.ref_probs, self.fixed_probs = probs, dict(ref_probs), fixed_probs
        self.psum = {k: v * prior_n for k, v in ref_probs.items()}

    def mean(self):
        return self.fixed or {k: self.sum[k] / self.n for k in DIMS}

    def mean_probs(self):
        return self.fixed_probs or {k: v / self.n for k, v in self.psum.items()}

    def __call__(self, heard, update=True):
        if not all(k in heard for k in DIMS):
            return heard
        if update and not self.fixed:
            self.n += 1
            for k in DIMS:
                self.sum[k] += heard[k]
            for k in self.psum:
                self.psum[k] += heard.get("probs", {}).get(k, 0.0)
        m = self.mean()
        out = dict(heard, raw={k: heard[k] for k in DIMS})
        for k in DIMS:
            out[k] = float(min(1.0, max(0.0, heard[k] - m[k] + self.ref[k])))
        if self.probs and heard.get("probs"):
            mp = self.mean_probs()
            q = {k: v * self.ref_probs.get(k, 0.0) / max(mp.get(k, 0.0), 1e-4) for k, v in heard["probs"].items()}
            z = sum(q.values()) or 1.0
            q = {k: v / z for k, v in q.items()}
            top = max(q, key=q.get)
            out.update(probs=q, emotion=top, confidence=q[top])
            out["raw"].update(probs=heard["probs"], emotion=heard.get("emotion"), confidence=heard.get("confidence"))
        return out


ASR_GPU, ASR_CPU = "openai/whisper-large-v3-turbo", "openai/whisper-small"     # both MIT


class Listener:
    """Transcript + categorical emotion + arousal / valence / dominance for one utterance."""

    def __init__(self, asr=None, emotion="msp", dims=True, device="cpu"):
        """``asr``: the speech-to-text model; by default Whisper-large-v3-turbo in fp16 on a GPU (more accurate than
        Whisper-small and about twice as fast there: 7.3 vs 8.4% WER, 0.14 vs 0.23 s per clip on an L4,
        scripts/asr_bench.py) and Whisper-small on a CPU."""
        import threading

        import torch
        from transformers import pipeline

        gpu = str(device).startswith("cuda")
        asr = asr or (ASR_GPU if gpu else ASR_CPU)
        self.asr = pipeline("automatic-speech-recognition", model=asr, device=device,
                            dtype=torch.float16 if gpu else torch.float32)
        self.emo = EmotionModel(emotion, device=device)
        self.dims = EmotionModel("msp-dims", device=device) if dims else None
        self._asr_lock, self._tone_lock = threading.Lock(), threading.Lock()

    def transcribe(self, wav):
        with self._asr_lock:
            return self.asr({"raw": wav, "sampling_rate": SR},
                            generate_kwargs={"language": "en", "task": "transcribe"})["text"].strip()

    def tone(self, wav):
        with self._tone_lock:
            probs = self.emo.predict(wav)
            top = max(probs, key=probs.get)
            out = {"emotion": top, "confidence": probs[top], "probs": probs, "seconds": len(wav) / SR}
            if self.dims:
                out.update(self.dims.predict(wav))
            return out

    def hear(self, src):
        wav = load_audio(src)
        return {"text": self.transcribe(wav), **self.tone(wav)}
