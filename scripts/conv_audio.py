"""Real licence-clean conversational speech for the responder: DailyTalk (CC BY-SA 4.0) + AMI (CC BY 4.0).

  # 1. build conversational train + held-out eval manifests (GPU adds Whisper + WavLM readings with --hear)
  python scripts/conv_audio.py build --out runs/conv --per-feeling 400 --ami 600 --hear
  # 2. teacher-label the training split with Kimi-K3 (same pipeline as synth_heard)
  python scripts/label_respond.py --heard runs/conv/heard_train.jsonl --teacher moonshotai/Kimi-K3 --hinted --out runs/conv_sft
  # 3. combine with the v8 SFT set and train the audio responder
  python scripts/audio_llm.py build --sft runs/respond_sft_v8 runs/conv_sft --heard heard_v5.jsonl runs/conv/heard_train.jsonl \\
      --voiced voiced/ --out runs/audio_v4_manifest

Why: audio responder v2 reaches 91% on real acted CREMA-D voices (flat sentences) but 68% on cloned lines, because
zero-shot voice cloning flattens natural prosody (especially neutral and surprised). Both sources here are real human
conversational recordings under commercial-permissive open licences (no MELD, no CC-BY-NC):

* **DailyTalk** (Lee et al., 2023; ``eustlb/dailytalk`` audio + ``keonlee9420/DailyTalk`` turn labels, CC BY-SA 4.0):
  23,759 spoken English dialogue turns across 2,541 multi-turn conversations, annotated with human emotion labels
  covering all six feelings (neutral, happy, sad, angry, anxious, surprised) and paired with the preceding two turns
  of the conversation as ``context``. Every fifth dialogue (``conversation_id % 5 == 0``) is strictly held out for
  evaluation (``heard_eval.jsonl``) and never enters training.
* **AMI Meeting Corpus** (``edinburghcstr/ami``, individual headset mics ``ihm/``, CC BY 4.0): spontaneous multi-party
  English dialogue across 150+ diverse speakers and accents. ``ihm/train-*`` supplies training turns, ``ihm/test-*``
  evaluation turns (excluding any meetings already in ``listen_rating``), with preceding turns in the same meeting as
  ``context``.

Audio stays on the public Hub repos and is fetched by key (``dailytalk:<conv>_<turn>_<spk>``,
``ami:<shard>:<audio_id>``) in ``scripts/audio_llm.py``, so no duplicate WAV copies bloat private Hub storage.
"""
import argparse
import collections
import json
import os
import random
import re
import urllib.request

DAILYTALK_REPO = "eustlb/dailytalk"
DAILYTALK_META_BASE = "https://raw.githubusercontent.com/keonlee9420/DailyTalk/main/preprocessed_data/DailyTalk"
DAILYTALK_FEELING = {"none": "neutral", "happiness": "happy", "sadness": "sad", "anger": "angry",
                     "disgust": "angry", "fear": "anxious", "surprise": "surprised"}
AMI_REPO = "edinburghcstr/ami"
BACKCHANNEL = re.compile(r"^(yeah|yep|yes|no|mm-?hmm|uh-?huh|um+|uh+|oh|okay|ok|right|sure|well|hmm+)[\s.,?!]*$", re.I)
VOICE_TO_FEELING = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry", "contempt": "angry",
                    "disgust": "angry", "fear": "anxious", "surprise": "surprised"}


def held_out_dialog(conversation_id):
    """Every fifth DailyTalk conversation (~20%) is evaluation-only, mirroring tone_bank.held_out."""
    return int(conversation_id) % 5 == 0


def dailytalk_labels(meta_dir=None):
    """``{(conversation_id, turn_id, speaker_id): feeling}`` from DailyTalk's ``train_frame.txt`` + ``val_frame.txt``."""
    out = {}
    for fn in ("train_frame.txt", "val_frame.txt"):
        if meta_dir and os.path.exists(os.path.join(meta_dir, fn)):
            lines = open(os.path.join(meta_dir, fn), encoding="utf-8").read().splitlines()
        else:
            url = f"{DAILYTALK_META_BASE}/{fn}"
            lines = urllib.request.urlopen(url, timeout=60).read().decode("utf-8").splitlines()
        for line in lines:
            parts = line.split("|")
            if len(parts) < 5:
                continue
            tid, spk, conv = parts[0].split("_")
            emo = parts[4].strip()
            if emo in DAILYTALK_FEELING:
                out[(int(conv[1:]), int(tid), int(spk))] = DAILYTALK_FEELING[emo]
    return out


def _clean_text(text):
    return re.sub(r"\s+", " ", (text or "").strip())


def scan_dailytalk(labels=None, shards=None):
    """Read DailyTalk metadata columns (without decoding audio) and attach each turn's preceding two dialogue lines."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    labels = dailytalk_labels() if labels is None else labels
    files = shards or sorted(s.rfilename for s in HfApi().dataset_info(DAILYTALK_REPO).siblings
                             if s.rfilename.endswith(".parquet"))
    dialogs = collections.defaultdict(list)
    for rel in files:
        pf = pq.ParquetFile(hf_hub_download(DAILYTALK_REPO, rel, repo_type="dataset"))
        cols = ["conversation_id", "turn_id", "speaker_id", "text"]
        for r in pf.read(columns=cols).to_pylist():
            key = (int(r["conversation_id"]), int(r["turn_id"]), int(r["speaker_id"]))
            if key in labels:
                dialogs[key[0]].append((key[1], key[2], _clean_text(r["text"]), labels[key], rel))
    rows = []
    for conv_id, turns in sorted(dialogs.items()):
        turns.sort(key=lambda x: x[0])
        for idx, (tid, spk, text, feeling, shard) in enumerate(turns):
            if len(text) < 2:
                continue
            ctx = [t[2] for t in turns[max(0, idx - 2):idx] if t[2]]
            k = f"{conv_id}_{tid}_{spk}"
            rows.append({"clip": f"dt_{k}", "audio": f"dailytalk:{shard}:{k}", "source": "dailytalk",
                         "speaker": f"dt_{spk}", "conversation_id": conv_id, "feeling": feeling, "label": feeling,
                         "text": text, "context": ctx, "eval": held_out_dialog(conv_id)})
    return rows


def select_dailytalk(rows, per_feeling=400, eval_per_feeling=50, seed=0):
    """Balanced train and held-out eval subsets across the six feelings."""
    rng = random.Random(seed)
    train_by, eval_by = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        (eval_by if r["eval"] else train_by)[r["feeling"]].append(r)
    train, ev = [], []
    for f in sorted(set(train_by) | set(eval_by)):
        tr_pool, ev_pool = list(train_by[f]), list(eval_by[f])
        rng.shuffle(tr_pool)
        rng.shuffle(ev_pool)
        train.extend({k: v for k, v in r.items() if k != "eval"} for r in tr_pool[:per_feeling])
        ev.extend({k: v for k, v in r.items() if k != "eval"} for r in ev_pool[:eval_per_feeling])
    rng.shuffle(train)
    rng.shuffle(ev)
    return train, ev


def scan_ami(n_train=600, n_eval=100, train_shards=4, eval_shards=2, seed=0, exclude_meetings=()):
    """Sample spontaneous multi-speaker conversational turns (with preceding meeting context) from AMI ``ihm/``."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    rng = random.Random(seed)
    all_files = sorted(s.rfilename for s in HfApi().dataset_info(AMI_REPO).siblings
                       if s.rfilename.startswith("ihm/") and s.rfilename.endswith(".parquet"))
    tr_files = [f for f in all_files if "/train-" in f][:train_shards]
    ev_files = [f for f in all_files if "/test-" in f][:eval_shards]

    def harvest(files, limit):
        if limit <= 0 or not files:
            return []
        cands = []
        for rel in files:
            shard = os.path.basename(rel)[:-8]          # e.g. train-00000-of-00042
            pf = pq.ParquetFile(hf_hub_download(AMI_REPO, rel, repo_type="dataset"))
            cols = ["meeting_id", "audio_id", "speaker_id", "begin_time", "end_time", "text"]
            by_meeting = collections.defaultdict(list)
            for r in pf.read(columns=cols).to_pylist():
                if r["meeting_id"] not in exclude_meetings:
                    by_meeting[r["meeting_id"]].append(r)
            for mid, utts in by_meeting.items():
                utts.sort(key=lambda u: float(u["begin_time"]))
                for i, u in enumerate(utts):
                    dur = float(u["end_time"]) - float(u["begin_time"])
                    txt = _clean_text(u["text"]).capitalize()
                    if not (1.5 <= dur <= 12.0) or len(txt.split()) < 4 or BACKCHANNEL.match(txt):
                        continue
                    ctx = []
                    for prev in utts[max(0, i - 3):i]:
                        if float(u["begin_time"]) - float(prev["end_time"]) <= 15.0:
                            pt = _clean_text(prev["text"]).capitalize()
                            if len(pt.split()) >= 2 and not BACKCHANNEL.match(pt):
                                ctx.append(pt)
                    cands.append({"clip": f"ami_{u['audio_id']}", "audio": f"ami:{shard}:{u['audio_id']}",
                                  "source": "ami", "speaker": u["speaker_id"], "meeting": mid,
                                  "feeling": None, "label": None, "text": txt, "context": ctx[-2:]})
        rng.shuffle(cands)
        by_spk, picked = collections.Counter(), []
        cap = max(3, limit // 40)
        for c in cands:
            if by_spk[c["speaker"]] < cap:
                by_spk[c["speaker"]] += 1
                picked.append(c)
                if len(picked) >= limit:
                    break
        return picked

    return harvest(tr_files, n_train), harvest(ev_files, n_eval)


def dailytalk_audio(specs):
    """Resolve ``dailytalk:<shard>:<conv>_<turn>_<spk>`` -> 16 kHz float32 waveform."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from rmr.voice import load_audio

    by_shard = collections.defaultdict(set)
    for sp in specs:
        _, shard, key = sp.split(":", 2)
        by_shard[shard].add(key)
    out = {}
    for shard, keys in by_shard.items():
        pf = pq.ParquetFile(hf_hub_download(DAILYTALK_REPO, shard, repo_type="dataset"))
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["conversation_id", "turn_id", "speaker_id", "audio"]).to_pylist():
                k = f"{int(r['conversation_id'])}_{int(r['turn_id'])}_{int(r['speaker_id'])}"
                if k in keys:
                    a = r["audio"]
                    wav = load_audio(a["bytes"]) if a.get("bytes") else load_audio((a["array"], a["sampling_rate"]))
                    out[f"dailytalk:{shard}:{k}"] = wav
    return out


def ami_audio(specs):
    """Resolve ``ami:<shard_stem>:<audio_id>`` -> 16 kHz float32 waveform."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from rmr.voice import load_audio

    by_shard = collections.defaultdict(set)
    for sp in specs:
        _, shard, aid = sp.split(":", 2)
        by_shard[shard].add(aid)
    out = {}
    for shard, aids in by_shard.items():
        rel = shard if shard.endswith(".parquet") else f"ihm/{shard}.parquet"
        pf = pq.ParquetFile(hf_hub_download(AMI_REPO, rel, repo_type="dataset"))
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["audio_id", "audio"]).to_pylist():
                if r["audio_id"] in aids:
                    a = r["audio"]
                    wav = load_audio(a["bytes"]) if a.get("bytes") else load_audio((a["array"], a["sampling_rate"]))
                    out[f"ami:{shard}:{r['audio_id']}"] = wav
    return out


def add_voice_readings(rows, device="cuda"):
    """Run Whisper + calibrated WavLM tone models on conversational rows so ``label_respond.py`` sees tone too."""
    from rmr.voice import Calibration, Listener

    if not rows:
        return rows
    dt_specs = [r["audio"] for r in rows if r["audio"].startswith("dailytalk:")]
    ami_specs = [r["audio"] for r in rows if r["audio"].startswith("ami:")]
    wavs = {**dailytalk_audio(dt_specs), **ami_audio(ami_specs)}
    lis = Listener(device=device)
    cals = collections.defaultdict(lambda: Calibration(probs=True))
    out = []
    for i, r in enumerate(rows):
        wav = wavs[r["audio"]]
        tone = cals[r.get("source", "")](lis.tone(wav))
        whisper_txt = lis.transcribe(wav)
        feeling = r.get("feeling") or VOICE_TO_FEELING.get(tone["emotion"], "neutral")
        out.append({**r, "text": whisper_txt or r["text"], "ref_text": r["text"], "feeling": feeling,
                    "label": r.get("label") or feeling,
                    **{k: tone[k] for k in ("emotion", "confidence", "arousal", "valence", "dominance") if k in tone}})
        if (i + 1) % 100 == 0:
            print(f"  heard {i + 1}/{len(rows)}", flush=True)
    return out


def build(a):
    os.makedirs(a.out, exist_ok=True)
    dt_rows = scan_dailytalk(shards=a.dt_shards) if a.per_feeling or a.eval_per_feeling else []
    dt_tr, dt_ev = select_dailytalk(dt_rows, a.per_feeling, a.eval_per_feeling, seed=a.seed) if dt_rows else ([], [])
    ami_tr, ami_ev = scan_ami(a.ami, a.ami_eval, a.ami_train_shards, a.ami_eval_shards, seed=a.seed) if (a.ami or a.ami_eval) else ([], [])
    train, ev = dt_tr + ami_tr, dt_ev + ami_ev
    if a.hear:
        import torch
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        train = add_voice_readings(train, device=dev)
        ev = add_voice_readings(ev, device=dev)
    for name, rows in (("heard_train", train), ("heard_eval", ev)):
        p = os.path.join(a.out, f"{name}.jsonl")
        with open(p, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        counts = dict(collections.Counter(r.get("feeling") or "unlabelled" for r in rows))
        srcs = dict(collections.Counter(r["source"] for r in rows))
        print(f"{name}: {len(rows)} rows {srcs} feelings={counts} -> {p}", flush=True)


ANXIOUS_RE = re.compile(
    r"\b(worr(?:y|ied|ying)|nervous|afraid|scared|anxious|stress(?:ed|ful)?|panic|terrified|uneasy|"
    r"dread|overwhelm(?:ed|ing)?|what if|not sure|unsure|hesitant|risky|trouble|deadline|uh[- ]oh)\b", re.I
)


def mine_anxious(a):
    """Mine candidate worried/uncertain training turns (held-out dialogues/meetings strictly excluded) with ``feeling=None``
    so unhinted Kimi-K3 keeps only genuine ``anxious`` conversational examples."""
    exclude = set()
    for p in a.exclude:
        if os.path.exists(p):
            exclude |= {json.loads(x)["clip"] for x in open(p)}
    dt_all = [{k: v for k, v in r.items() if k != "eval"}
              for r in scan_dailytalk() if not held_out_dialog(r["conversation_id"]) and r["clip"] not in exclude
              and ANXIOUS_RE.search(r["text"])]
    for r in dt_all:
        r["feeling"], r["label"] = None, None
    ami_tr, _ = scan_ami(n_train=a.ami_scan, n_eval=0, train_shards=a.ami_shards, eval_shards=0, seed=a.seed)
    ami_cand = [r for r in ami_tr if r["clip"] not in exclude and ANXIOUS_RE.search(r["text"])]
    rng = random.Random(a.seed)
    rng.shuffle(dt_all)
    rng.shuffle(ami_cand)
    rows = (dt_all[:a.max_dt] + ami_cand[:a.max_ami])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"anxious candidates: {len(rows)} ({min(len(dt_all), a.max_dt)} dailytalk, "
          f"{min(len(ami_cand), a.max_ami)} ami) -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--per-feeling", type=int, default=400, help="max DailyTalk train turns per feeling")
    b.add_argument("--eval-per-feeling", type=int, default=50, help="max held-out DailyTalk eval turns per feeling")
    b.add_argument("--dt-shards", nargs="*", default=None, help="optional subset of DailyTalk parquet paths (smoke tests)")
    b.add_argument("--ami", type=int, default=600, help="spontaneous AMI headset turns for training (0 = skip)")
    b.add_argument("--ami-eval", type=int, default=100, help="spontaneous AMI test turns for eval (0 = skip)")
    b.add_argument("--ami-train-shards", type=int, default=4)
    b.add_argument("--ami-eval-shards", type=int, default=2)
    b.add_argument("--hear", action="store_true", help="run Whisper + calibrated WavLM tone models on each clip")
    b.add_argument("--device", default=None)
    b.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("anxious")
    m.add_argument("--out", required=True)
    m.add_argument("--exclude", nargs="*", default=[])
    m.add_argument("--max-dt", type=int, default=450)
    m.add_argument("--max-ami", type=int, default=250)
    m.add_argument("--ami-scan", type=int, default=6000)
    m.add_argument("--ami-shards", type=int, default=16)
    m.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    {"build": build, "anxious": mine_anxious}[a.cmd](a)


if __name__ == "__main__":
    main()
