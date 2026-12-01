"""Audio-native responder: open audio LLMs that hear the voice itself instead of the tone models' one-line reading.

  # zero-shot: how well does each model read feeling from the voice alone? (GPU job)
  python scripts/audio_llm.py bakeoff --heard /work/eval/tone.jsonl --out /work/out/bakeoff.json \
      --models Qwen/Qwen2-Audio-7B-Instruct mistralai/Voxtral-Mini-3B-2507 microsoft/Phi-4-multimodal-instruct

The responder (rmr.respond.Student) gets the tone as text from two small tone models (rmr.voice), and on the tone test
(eval_clean: CREMA-D actors held out of training, flat sentences, so the words say nothing) it reads the feeling 42%
of the time: the tone models' readings are the ceiling. An audio LLM hears pitch, energy, hesitation and voice quality
directly. ``bakeoff`` asks each candidate (open licences only) for the feeling of each held-out clip, with the real
audio, and reports unweighted accuracy (UA) and confusions.

Training the audio-native responder (Qwen2-Audio-7B-Instruct, Apache-2.0, won the bake-off):

  python scripts/audio_llm.py build --sft runs/respond_sft_v8 --heard heard_v5.jsonl --voiced voiced/ --out manifest/
  python scripts/audio_llm.py train --data manifest/ --voiced voiced/ --out /work/out          # GPU job (A100)
  python scripts/audio_llm.py answer --model /work/out/merged --heard eval/tone.jsonl --out ans_tone.jsonl

``build`` pairs every training example of the text responder (the same lines, the same teacher answers) with audio:
the real CREMA-D clip for the tone-only examples, the cloned voicing (scripts/clone_speech.py) for the written lines;
voicings that Whisper could not understand (word error rate above ``--max-wer``) are dropped. ``train`` LoRA-tunes
the language model on (audio + transcript + earlier lines) -> the same JSON answer, the audio encoder frozen.
``answer`` writes answers in the shape scripts/eval_clean.py scores.

Audio comes from CREMA-D (mteb/crema-d, Open Database License) by file name.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter

FEELINGS5 = ["neutral", "happy", "sad", "angry", "anxious"]
ASK = ("Listen to how this person sounds: their tone of voice, not the words. Which one word best describes how "
       "they feel: neutral, happy, sad, angry, or anxious? Answer with that one word.")
SYNONYMS = {"fear": "anxious", "fearful": "anxious", "scared": "anxious", "afraid": "anxious", "nervous": "anxious",
            "worried": "anxious", "anxiety": "anxious", "anger": "angry", "annoyed": "angry", "frustrated": "angry",
            "disgust": "angry", "disgusted": "angry", "joy": "happy", "excited": "happy", "cheerful": "happy",
            "sadness": "sad", "upset": "sad", "calm": "neutral", "neutrality": "neutral"}


def crema_audio(names):
    """CREMA-D clip name (e.g. 1001_IEO_ANG_HI.wav) -> 16 kHz float32 waveform, for the requested names."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from rmr.voice import load_audio

    want, out = set(names), {}
    for i in range(2):
        pf = pq.ParquetFile(hf_hub_download("mteb/crema-d", f"data/train-0000{i}-of-00002.parquet", repo_type="dataset"))
        for g in range(pf.num_row_groups):
            for r in pf.read_row_group(g, columns=["audio"]).to_pylist():
                if r["audio"]["path"] in want:
                    out[r["audio"]["path"]] = load_audio(r["audio"]["bytes"])
    return out


def parse_feeling(text):
    words = re.findall(r"[a-z]+", text.lower())
    for w in words:
        if w in FEELINGS5:
            return w
        if w in SYNONYMS:
            return SYNONYMS[w]
    return "neutral"


class AudioLM:
    """One audio LLM behind transformers' chat template: ``ask(wav, prompt) -> text``."""

    def __init__(self, repo, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoModelForSeq2SeqLM, AutoProcessor  # noqa: F401
        import transformers

        self.repo, self.torch, self.device = repo, torch, device
        self.proc = AutoProcessor.from_pretrained(repo)
        cfg = transformers.AutoConfig.from_pretrained(repo)
        arch = (cfg.architectures or [""])[0]
        cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
        self.m = cls.from_pretrained(repo, dtype=torch.bfloat16).to(device).eval()

    def inputs(self, wav, prompt):
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, wav, 16000)
            path = f.name
        conv = [{"role": "user", "content": [{"type": "audio", "path": path}, {"type": "text", "text": prompt}]}]
        try:
            enc = self.proc.apply_chat_template(conv, tokenize=True, return_dict=True, return_tensors="pt",
                                                add_generation_prompt=True)
        finally:
            os.unlink(path)
        return enc

    def ask(self, wav, prompt, max_new_tokens=8):
        enc = self.inputs(wav, prompt).to(self.device)
        for k, v in enc.items():
            if hasattr(v, "dtype") and v.dtype.is_floating_point:
                enc[k] = v.to(self.torch.bfloat16)
        with self.torch.no_grad():
            out = self.m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def bakeoff(a):
    rows = [json.loads(x) for x in open(a.heard)]
    if a.voiced:                       # cloned voicings (scripts/clone_speech.py): <voiced>/<clip>.wav
        from rmr.voice import load_audio

        rows = [{**r, "label": r.get("label") or r["feeling"], "tone": r["clip"]} for r in rows
                if r.get("label", r.get("feeling")) in FEELINGS5 and os.path.exists(os.path.join(a.voiced, r["clip"] + ".wav"))]
        audio = {r["clip"]: load_audio(open(os.path.join(a.voiced, r["clip"] + ".wav"), "rb").read()) for r in rows}
    else:
        audio = crema_audio([r["tone"] for r in rows])
    print(f"{len(audio)} of {len(rows)} clips found", flush=True)
    results = {}
    for repo in a.models:
        t0 = time.time()
        try:
            lm = AudioLM(repo)
        except Exception as e:
            print(f"{repo}: could not load: {type(e).__name__}: {e}", flush=True)
            results[repo] = {"error": f"{type(e).__name__}: {e}"}
            continue
        got, raw = [], []
        for i, r in enumerate(rows):
            try:
                text = lm.ask(audio[r["tone"]], ASK)
            except Exception as e:
                print(f"{repo} {r['tone']}: {type(e).__name__}: {e}", flush=True)
                text = ""
                if i == 0:
                    break
            raw.append(text)
            got.append((r["label"], parse_feeling(text)))
            if i % 50 == 0:
                print(f"{repo} {i}: {r['label']} -> {text!r}", flush=True)
        acc = {c: [p == c for l, p in got if l == c] for c in FEELINGS5}
        ua = sum(sum(v) / len(v) for v in acc.values() if v) / max(1, sum(1 for v in acc.values() if v))
        res = {"ua": ua, "per_class": {c: sum(v) / len(v) for c, v in acc.items() if v}, "n": len(got),
               "confusions": {c: dict(Counter(p for l, p in got if l == c)) for c in FEELINGS5},
               "raw_examples": raw[:20], "seconds": round(time.time() - t0)}
        results[repo] = res
        print(f"== {repo}: UA {ua:.1%} " + " ".join(f"{c[:3]} {v:.0%}" for c, v in res["per_class"].items()), flush=True)
        del lm
        import torch
        torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=1)


from rmr.audio_responder import AUDIO_SYSTEM, conversation, user_text  # noqa: E402,F401  (shared with serving)


def resolve_audio_map(specs, voiced=""):
    """Map audio spec strings (``crema:<file>``, ``dailytalk:<shard>:<k>``, ``ami:<shard>:<id>``, or ``<clip>.wav``)
    to 16 kHz mono float32 waveforms."""
    from rmr.voice import load_audio

    sys.path.insert(0, os.path.dirname(__file__))
    from conv_audio import ami_audio, dailytalk_audio

    out = {}
    crema_names = [s[6:] for s in specs if s.startswith("crema:")]
    if crema_names:
        for k, v in crema_audio(crema_names).items():
            out["crema:" + k] = v
    dt_specs = [s for s in specs if s.startswith("dailytalk:")]
    if dt_specs:
        out.update(dailytalk_audio(dt_specs))
    ami_specs = [s for s in specs if s.startswith("ami:")]
    if ami_specs:
        out.update(ami_audio(ami_specs))
    for s in specs:
        if s not in out and not s.startswith(("crema:", "dailytalk:", "ami:")):
            p = s if os.path.isabs(s) and os.path.exists(s) else os.path.join(voiced, s)
            out[s] = load_audio(open(p, "rb").read())
    return out


def _audio_spec_for_row(r, voiced=""):
    if r.get("audio") and str(r["audio"]).startswith(("crema:", "dailytalk:", "ami:")):
        return r["audio"]
    if voiced and os.path.exists(os.path.join(voiced, r["clip"] + ".wav")):
        return r["clip"] + ".wav"
    if r.get("tone"):
        return "crema:" + r["tone"]
    raise KeyError(f"no audio source for row {r.get('clip')!r}")


def build(a):
    import random

    sft_dirs = a.sft if isinstance(a.sft, list) else [a.sft]
    heard_files = a.heard if isinstance(a.heard, list) else [a.heard]
    heard = {}
    for hp in heard_files:
        for x in open(hp):
            d = json.loads(x)
            heard[d["clip"]] = d
    order = a.order.split(",")
    rng = random.Random(0)
    bad, whisper_map = set(), {}
    if a.voiced:
        check = os.path.join(a.voiced, "check.jsonl")
        if os.path.exists(check):
            for cr in map(json.loads, open(check)):
                if cr["wer"] > a.max_wer:
                    bad.add(cr["clip"])
                elif cr.get("heard"):
                    whisper_map[cr["clip"]] = cr["heard"]

    def row_text(cid, h):
        if getattr(a, "prefer_whisper", False):
            return h.get("whisper_text") or whisper_map.get(cid) or h["text"]
        return h["text"]

    pool = [row_text(cid, h) for cid, h in heard.items() if not cid.startswith("t_") and h.get("text")]
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "val"):
        rows, skipped = [], Counter()
        for sdir in sft_dirs:
            sp_path = os.path.join(sdir, f"{split}.jsonl")
            if not os.path.exists(sp_path):
                continue
            for r in map(json.loads, open(sp_path)):
                h = heard.get(r["clip"])
                if not h:
                    skipped["missing_heard"] += 1
                    continue
                if h.get("audio") and str(h["audio"]).startswith(("crema:", "dailytalk:", "ami:")):
                    audio = h["audio"]
                elif r["clip"].startswith("t_"):
                    audio = "crema:" + h["tone"]
                elif a.voiced and os.path.exists(os.path.join(a.voiced, r["clip"] + ".wav")) and r["clip"] not in bad:
                    audio = r["clip"] + ".wav"
                else:
                    skipped["unvoiced" if r["clip"] not in bad else "garbled"] += 1
                    continue
                ans = json.loads(r["messages"][-1]["content"])
                context = h.get("context") or []
                if not context and split == "train" and pool and rng.random() < a.distract:
                    context = rng.sample(pool, min(len(pool), rng.choice([1, 2])))
                rows.append({"clip": r["clip"], "label": r["label"], "audio": audio, "text": row_text(r["clip"], h),
                             "context": context, "answer": json.dumps({k: ans[k] for k in order}),
                             **({"no_transcript": True} if a.no_transcript else {})})
        if split == "train":
            rng.shuffle(rows)
        with open(os.path.join(a.out, f"{split}.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rows)
        real_n = sum(x["audio"].startswith(("crema:", "dailytalk:", "ami:")) for x in rows)
        print(f"{split}: {len(rows)} examples ({real_n} real human audio), skipped {dict(skipped)}")


class AudioRows:
    """Manifest rows with their waveforms (CREMA-D, DailyTalk, AMI, or voicings from ``voiced``), at 16 kHz."""

    def __init__(self, path, voiced=""):
        self.rows = [json.loads(x) for x in open(path)]
        wav_map = resolve_audio_map([r["audio"] for r in self.rows], voiced=voiced)
        self.wav = [wav_map[r["audio"]] for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return {**self.rows[i], "wav": self.wav[i][:16000 * 30]}


def collate_voxtral(proc):
    """Prompt via mistral-common (rmr.audio_responder.voxtral_inputs) + the answer's tokens + EOS; loss on the answer."""
    import torch

    from rmr.audio_responder import voxtral_inputs

    tok = proc.tokenizer
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def collate(batch):
        ids, labels, feats = [], [], []
        for ex in batch:
            enc = voxtral_inputs(proc, ex, ex["wav"])
            p = enc["input_ids"][0].tolist()
            ans = tok.encode(ex["answer"], add_special_tokens=False) + [tok.eos_token_id]
            ids.append(p + ans)
            labels.append([-100] * len(p) + ans)
            feats.append(enc["input_features"])
        n = max(map(len, ids))
        return {"input_ids": torch.tensor([x + [pad] * (n - len(x)) for x in ids]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in ids]),
                "labels": torch.tensor([x + [-100] * (n - len(x)) for x in labels]),
                "input_features": torch.cat(feats)}
    return collate


def collate_fn(proc, transcript_dropout=0.0, seed=0):
    import random
    import torch

    rng = random.Random(seed)

    def collate(batch):
        exs = [({**ex, "no_transcript": True}
                if transcript_dropout > 0 and not ex.get("_eval") and rng.random() < transcript_dropout else ex)
               for ex in batch]
        prompts = [proc.apply_chat_template(conversation(ex), add_generation_prompt=True, tokenize=False) for ex in exs]
        fulls = [p + ex["answer"] + "<|im_end|>\n" for p, ex in zip(prompts, exs)]
        wavs = [ex["wav"] for ex in exs]
        enc = proc(text=fulls, audio=wavs, sampling_rate=16000, return_tensors="pt", padding=True)
        n_prompt = [int(proc(text=[p], audio=[w], sampling_rate=16000, return_tensors="pt")["attention_mask"].sum())
                    for p, w in zip(prompts, wavs)]
        labels = torch.full_like(enc["input_ids"], -100)
        for i, n in enumerate(n_prompt):
            pos = enc["attention_mask"][i].nonzero().flatten()
            ans = pos[n:]                                       # the answer: every real token after the prompt
            labels[i, ans] = enc["input_ids"][i, ans]
        enc["labels"] = labels
        return enc
    return collate


def _save_adapter_and_cleanup(model, proc, out_dir, merge_out=True):
    import glob
    import shutil

    model.save_pretrained(os.path.join(out_dir, "adapter"))
    proc.save_pretrained(os.path.join(out_dir, "adapter"))
    for ck in glob.glob(os.path.join(out_dir, "checkpoint-*")):
        shutil.rmtree(ck, ignore_errors=True)
    if merge_out:
        merged = model.merge_and_unload()
        merged.save_pretrained(os.path.join(out_dir, "merged"))
        proc.save_pretrained(os.path.join(out_dir, "merged"))


def train(a):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration, Trainer, TrainingArguments

    from rmr.audio_responder import family
    from rmr.planner.finetune import resolve

    model_path = resolve(a.model) if ":" in a.model else a.model
    proc = AutoProcessor.from_pretrained(model_path)
    gpu = torch.cuda.is_available()
    fam = family(model_path)
    if fam == "voxtral":
        from transformers import VoxtralForConditionalGeneration as cls
    else:
        cls = Qwen2AudioForConditionalGeneration
    model = cls.from_pretrained(model_path, dtype=torch.bfloat16 if gpu else torch.float32)
    model.config.use_cache = False
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    top_n = getattr(a, "encoder_top_layers", 0)
    if a.encoder_lora:           # adapt every audio_tower layer
        targets = (r".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                   r"|audio_tower.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2))$")
    elif top_n > 0:              # adapt only the top N prosodic/semantic layers of audio_tower
        n_enc = model.config.audio_config.encoder_layers
        lre = "|".join(str(i) for i in range(max(0, n_enc - top_n), n_enc))
        targets = (rf".*(language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                   rf"|audio_tower\.layers\.({lre})\..*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2))$")
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.r, lora_dropout=0.0, target_modules=targets,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    tr, va = AudioRows(os.path.join(a.data, "train.jsonl"), a.voiced), AudioRows(os.path.join(a.data, "val.jsonl"), a.voiced)
    va.rows = [{**r, "_eval": True} for r in va.rows]
    if a.max_rows:
        tr.rows, tr.wav = tr.rows[:a.max_rows], tr.wav[:a.max_rows]
    enc_lr = getattr(a, "encoder_lr", None)
    optimizers = (None, None)
    if (a.encoder_lora or top_n > 0) and enc_lr and enc_lr != a.lr:
        enc_params = [p for n, p in model.named_parameters() if p.requires_grad and "audio_tower" in n]
        llm_params = [p for n, p in model.named_parameters() if p.requires_grad and "audio_tower" not in n]
        print(f"Differential LR: {len(llm_params)} LLM tensors @ {a.lr:g}, {len(enc_params)} audio_tower tensors @ {enc_lr:g}",
              flush=True)
        optimizers = (torch.optim.AdamW([{"params": llm_params, "lr": a.lr},
                                         {"params": enc_params, "lr": enc_lr}], weight_decay=0.01), None)
    args = TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.bs, per_device_eval_batch_size=a.bs,
                             gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs, max_steps=a.max_steps,
                             learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=8, bf16=gpu, use_cpu=not gpu,
                             logging_steps=5, eval_strategy="steps", eval_steps=a.eval_steps, save_strategy="steps",
                             save_steps=a.eval_steps, save_total_limit=1, load_best_model_at_end=True,
                             metric_for_best_model="eval_loss", greater_is_better=False, remove_unused_columns=False,
                             gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                             dataloader_num_workers=0, report_to=[])
    t0 = time.time()
    tdrop = getattr(a, "transcript_dropout", 0.0)
    coll = collate_voxtral(proc) if fam == "voxtral" else collate_fn(proc, transcript_dropout=tdrop)
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va, data_collator=coll,
                      optimizers=optimizers)
    trainer.train()
    print(f"best checkpoint {trainer.state.best_model_checkpoint} (eval_loss {trainer.state.best_metric:.4f}) in "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    _save_adapter_and_cleanup(model, proc, a.out, merge_out=not a.no_merge)


def seq_logp(logits, labels):
    """Sum of token log-probabilities over non-masked (``labels != -100``) completion tokens -> ``(B,)``."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    safe = shift_labels.clamp(min=0)
    tok_lp = F.log_softmax(shift_logits, dim=-1).gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * mask).sum(dim=-1)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=0.1):
    """Rafailov et al. DPO objective + implicit reward accuracy."""
    import torch.nn.functional as F

    margins = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(margins).mean(), (margins > 0).float().mean()


def dpo_pairs(a):
    """Pair text preference rows (from ``scripts/dpo_from_ratings.py pairs``) with their audio for multimodal DPO."""
    heard = {}
    for hp in (a.heard if isinstance(a.heard, list) else [a.heard]):
        for line in open(hp):
            d = json.loads(line)
            heard[d["clip"]] = d
    bad = set()
    if a.voiced:
        check = os.path.join(a.voiced, "check.jsonl")
        if os.path.exists(check):
            bad = {r["clip"] for r in map(json.loads, open(check)) if r["wer"] > a.max_wer}
    order = a.order.split(",")
    out, skipped = [], Counter()
    for line in open(a.dpo):
        r = json.loads(line)
        cid = r["clip"]
        h = heard.get(cid)
        if not h:
            skipped["missing_heard"] += 1
            continue
        if h.get("audio") and str(h["audio"]).startswith(("crema:", "dailytalk:", "ami:")):
            audio = h["audio"]
        elif cid.startswith("t_"):
            audio = "crema:" + h["tone"]
        elif a.voiced and os.path.exists(os.path.join(a.voiced, cid + ".wav")) and cid not in bad:
            audio = cid + ".wav"
        else:
            skipped["unvoiced" if cid not in bad else "garbled"] += 1
            continue
        ch = json.loads(r["chosen"][-1]["content"])
        rj = json.loads(r["rejected"][-1]["content"])
        out.append({"clip": cid, "audio": audio, "text": h["text"], "context": h.get("context") or [],
                    "chosen": json.dumps({k: ch[k] for k in order}),
                    "rejected": json.dumps({k: rj[k] for k in order})})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)
    print(f"{len(out)} audio preference pairs (skipped {dict(skipped)}) -> {a.out}", flush=True)


def dpo(a):
    """Preference-tune Qwen2-Audio on audio preference pairs using adapter-toggled reference log-probs (fits 1x L4)."""
    import random

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration, get_cosine_schedule_with_warmup

    from rmr.planner.finetune import resolve

    path = resolve(a.model) if (":" in a.model or not os.path.isdir(a.model)) else a.model
    gpu = torch.cuda.is_available()
    dev = "cuda" if gpu else "cpu"
    dt = torch.bfloat16 if gpu else torch.float32
    proc = AutoProcessor.from_pretrained(path)
    base = Qwen2AudioForConditionalGeneration.from_pretrained(path, dtype=dt).to(dev)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, target_modules=targets,
                                            task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    ds = AudioRows(a.data, a.voiced)
    collate = collate_fn(proc)
    indices = list(range(len(ds)))
    rng = random.Random(0)
    steps_per_epoch = max(1, (len(ds) + a.bs - 1) // a.bs)
    total_opt_steps = max(1, int(round(a.epochs * steps_per_epoch / a.grad_accum)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * total_opt_steps)),
                                            num_training_steps=total_opt_steps)

    def batch_enc(items, field):
        enc = collate([{**it, "answer": it[field]} for it in items]).to(dev)
        enc["input_features"] = enc["input_features"].to(dt)
        return enc

    os.makedirs(a.out, exist_ok=True)
    step, opt_step, losses, accs = 0, 0, [], []
    model.train()
    for ep in range(int(round(a.epochs))):
        rng.shuffle(indices)
        for i in range(0, len(indices), a.bs):
            items = [ds[j] for j in indices[i:i + a.bs]]
            enc_w, enc_l = batch_enc(items, "chosen"), batch_enc(items, "rejected")
            lab_w, lab_l = enc_w.pop("labels"), enc_l.pop("labels")
            with model.disable_adapter(), torch.no_grad():
                ref_w = seq_logp(model(**enc_w).logits, lab_w)
                ref_l = seq_logp(model(**enc_l).logits, lab_l)
            pi_w = seq_logp(model(**enc_w).logits, lab_w)
            pi_l = seq_logp(model(**enc_l).logits, lab_l)
            loss, acc = dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=a.beta)
            (loss / a.grad_accum).backward()
            losses.append(float(loss.detach()))
            accs.append(float(acc.detach()))
            step += 1
            if step % a.grad_accum == 0 or i + a.bs >= len(indices):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 5 == 0 or opt_step == total_opt_steps:
                    print(f"ep {ep + 1} step {opt_step}/{total_opt_steps} loss {sum(losses[-5:]) / len(losses[-5:]):.4f} "
                          f"pref_acc {sum(accs[-5:]) / len(accs[-5:]):.1%}", flush=True)
    _save_adapter_and_cleanup(model, proc, a.out, merge_out=not a.no_merge)
    print(f"saved DPO model -> {a.out}", flush=True)


def answer(a):
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from rmr.audio_responder import family, voxtral_inputs
    from rmr.planner.finetune import resolve
    from rmr.planner.llm import parse_json

    rows = [json.loads(x) for x in open(a.heard)]
    if a.no_transcript:
        rows = [{**r, "no_transcript": True} for r in rows]
    if a.context_noise:          # two unrelated earlier lines (from other rows): a robust answer does not change
        import random
        rng = random.Random(1)
        rows = [{**r, "context": rng.sample([x["text"] for x in rows if x["clip"] != r["clip"]], 2)} for r in rows]
    specs = [_audio_spec_for_row(r, a.voiced) for r in rows]
    wav_map = resolve_audio_map(specs, a.voiced)
    wavs = [wav_map[s] for s in specs]

    model_path = resolve(a.model) if ":" in a.model else a.model
    proc = AutoProcessor.from_pretrained(model_path)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    fam = family(model_path)
    if fam == "voxtral":
        from transformers import VoxtralForConditionalGeneration as cls
    else:
        cls = Qwen2AudioForConditionalGeneration
    model = cls.from_pretrained(model_path, dtype=dt).to(dev).eval()
    out, t0 = [], time.time()
    if fam == "voxtral":                 # one at a time (mistral-common builds one prompt per call)
        for r, w in zip(rows, wavs):
            enc = voxtral_inputs(proc, r, w).to(dev)
            enc["input_features"] = enc["input_features"].to(dt)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=400, do_sample=False)
            g = proc.tokenizer.decode(gen[0, enc["input_ids"].shape[1]:].tolist(), skip_special_tokens=True)
            try:
                d = parse_json(g)
            except Exception:
                d = {}
            out.append({"clip": r["clip"], "label": r["label"], "raw": g, "recipe": d.get("recipe"),
                        "both": {k: d.get(k, "") for k in ("feeling", "reading", "response")}})
            if len(out) % 25 == 0:
                print(f"{len(out)}/{len(rows)} answered ({(time.time() - t0) / len(out):.2f} s each)", flush=True)
        rows = []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        texts = [proc.apply_chat_template(conversation(r), add_generation_prompt=True, tokenize=False) for r in batch]
        proc.tokenizer.padding_side = "left"
        enc = proc(text=texts, audio=[w[:16000 * 30] for w in wavs[i:i + a.batch]], sampling_rate=16000,
                   return_tensors="pt", padding=True).to(dev)
        enc["input_features"] = enc["input_features"].to(dt)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=400, do_sample=False)
        for r, g in zip(batch, proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            try:
                d = parse_json(g)
            except Exception:
                d = {}
            out.append({"clip": r["clip"], "label": r["label"], "raw": g, "recipe": d.get("recipe"),
                        "both": {k: d.get(k, "") for k in ("feeling", "reading", "response")}})
        print(f"{len(out)}/{len(rows)} answered ({(time.time() - t0) / len(out):.2f} s each, batched)", flush=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)


def text_baseline(a):
    """The current pipeline on the same audio: Whisper + the tone models (rmr.voice) -> the text responder."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from rmr.respond import Student
    from rmr.voice import Listener

    rows = [json.loads(x) for x in open(a.heard)]
    lis, st = Listener(device="cuda"), Student(a.model)
    specs = [_audio_spec_for_row(r, a.voiced) for r in rows
             if not a.voiced or os.path.exists(os.path.join(a.voiced, r["clip"] + ".wav")) or r.get("audio") or r.get("tone")]
    wav_map = resolve_audio_map(specs, a.voiced)
    out = []
    for i, r in enumerate(rows):
        try:
            sp = _audio_spec_for_row(r, a.voiced)
        except KeyError:
            continue
        if sp not in wav_map:
            continue
        h = lis.hear((wav_map[sp], 16000))
        h["context"] = r.get("context") or []
        try:
            d = st(h)
        except Exception as e:
            d = {"feeling": "", "reading": "", "response": "", "recipe": None, "error": str(e)}
        out.append({"clip": r["clip"], "label": r["label"], "heard_text": h["text"], "emotion": h["emotion"],
                    "recipe": d.get("recipe"), "both": {k: d.get(k, "") for k in ("feeling", "reading", "response")}})
        if i % 25 == 0:
            print(f"{i}/{len(rows)} {r['label']} -> {d.get('feeling')}", flush=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)


def bench(a):
    """Latency and answers of an AudioStudent (in-process or a vLLM URL), one request at a time as when serving."""
    from rmr.audio_responder import AudioStudent

    rows = [json.loads(x) for x in open(a.heard)][:a.limit or None]
    specs = [_audio_spec_for_row(r, a.voiced) for r in rows]
    wav_map = resolve_audio_map(specs, a.voiced)
    wavs = [wav_map[s] for s in specs]
    st = AudioStudent(a.model)
    out, first, total = [], [], []
    for r, w in zip(rows, wavs):
        t0, t_early, d = time.time(), None, {}
        try:
            for early, ans in st.answers(r, w):
                if early and t_early is None:
                    t_early = time.time() - t0
                d = ans
        except Exception as e:
            print(r["clip"], type(e).__name__, e, flush=True)
        total.append(time.time() - t0)
        first.append(t_early or total[-1])
        out.append({"clip": r["clip"], "label": r["label"], "recipe": d.get("recipe"),
                    "both": {k: d.get(k, "") for k in ("feeling", "reading", "response")}})
    import numpy as np
    print(f"{len(out)} answers: recipe ready median {np.median(first[1:]):.2f} s (p90 {np.percentile(first[1:], 90):.2f}), "
          f"full answer median {np.median(total[1:]):.2f} s  (first request excluded: warm-up)", flush=True)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bakeoff")
    b.add_argument("--heard", required=True, help="eval_clean tone.jsonl (CREMA-D file names in 'tone')")
    b.add_argument("--models", nargs="+", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--voiced", default="", help="score cloned voicings (<dir>/<clip>.wav) instead of CREMA-D clips")
    bu = sub.add_parser("build")
    bu.add_argument("--sft", action="extend", nargs="+", required=True, help="one or more SFT folders (train.jsonl, val.jsonl)")
    bu.add_argument("--heard", action="extend", nargs="+", required=True, help="one or more heard.jsonl files")
    bu.add_argument("--voiced", default="", help="folder of cloned <clip>.wav voicings (for written lines)")
    bu.add_argument("--out", required=True)
    bu.add_argument("--max-wer", type=float, default=0.35)
    bu.add_argument("--order", default="feeling,recipe,response,reading",
                    help="answer field order; recipe right after feeling starts the motion sooner (v2 default)")
    bu.add_argument("--no-transcript", action="store_true", help="the model hears the words itself (v3)")
    bu.add_argument("--prefer-whisper", action="store_true",
                    help="use Whisper transcripts (whisper_text / check.jsonl heard) so prompts match live serving")
    bu.add_argument("--distract", type=float, default=0.2,
                    help="share of context-free training examples given unrelated earlier lines (v2 default: 0.2)")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--voiced", default="")
    t.add_argument("--out", required=True)
    t.add_argument("--model", default="Qwen/Qwen2-Audio-7B-Instruct")
    t.add_argument("--epochs", type=float, default=2)
    t.add_argument("--max-steps", type=int, default=-1)
    t.add_argument("--max-rows", type=int, default=0)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--r", type=int, default=32)
    t.add_argument("--bs", type=int, default=4)
    t.add_argument("--grad-accum", type=int, default=8)
    t.add_argument("--eval-steps", type=int, default=25)
    t.add_argument("--encoder-lora", action="store_true", help="LoRA on the entire audio encoder")
    t.add_argument("--encoder-top-layers", type=int, default=0,
                   help="adapt only the top N layers of audio_tower (e.g. 6 for natural conversational prosody)")
    t.add_argument("--encoder-lr", type=float, default=2e-5,
                   help="learning rate for audio_tower LoRA params (default 2e-5, 5x below LLM --lr)")
    t.add_argument("--transcript-dropout", type=float, default=0.0,
                   help="randomly mask the transcript on this share of training steps (e.g. 0.15)")
    t.add_argument("--no-merge", action="store_true", help="save only adapter/ (~0.2 GB) instead of merged/ (~17 GB)")
    dp = sub.add_parser("dpo_pairs")
    dp.add_argument("--dpo", required=True, help="dpo.jsonl from scripts/dpo_from_ratings.py pairs")
    dp.add_argument("--heard", action="extend", nargs="+", required=True)
    dp.add_argument("--voiced", default="")
    dp.add_argument("--out", required=True)
    dp.add_argument("--max-wer", type=float, default=0.35)
    dp.add_argument("--order", default="feeling,recipe,response,reading")
    dt = sub.add_parser("dpo")
    dt.add_argument("--data", required=True, help="audio DPO pairs from dpo_pairs")
    dt.add_argument("--voiced", default="")
    dt.add_argument("--model", default="mszarski/reachy-voice:audio/student/v2")
    dt.add_argument("--out", required=True)
    dt.add_argument("--epochs", type=float, default=3)
    dt.add_argument("--lr", type=float, default=1e-5)
    dt.add_argument("--beta", type=float, default=0.1)
    dt.add_argument("--r", type=int, default=16)
    dt.add_argument("--bs", type=int, default=2)
    dt.add_argument("--grad-accum", type=int, default=4)
    dt.add_argument("--no-merge", action="store_true")
    an = sub.add_parser("answer")
    an.add_argument("--model", required=True)
    an.add_argument("--heard", required=True, help="eval rows (crema:, dailytalk:, ami:, or --voiced)")
    an.add_argument("--voiced", default="", help="folder of <clip>.wav (cloned voicings of written lines)")
    an.add_argument("--out", required=True)
    an.add_argument("--batch", type=int, default=8)
    an.add_argument("--context-noise", action="store_true", help="give every row two unrelated earlier lines")
    an.add_argument("--no-transcript", action="store_true", help="for a model trained without the transcript")
    be = sub.add_parser("bench")
    be.add_argument("--model", required=True, help="merged model or vLLM URL http://host:port/v1#name")
    be.add_argument("--heard", required=True)
    be.add_argument("--voiced", default="")
    be.add_argument("--limit", type=int, default=0)
    be.add_argument("--out", required=True)
    tb = sub.add_parser("text_baseline")
    tb.add_argument("--model", default="mszarski/reachy-voice:student/v8-dpo")
    tb.add_argument("--heard", required=True)
    tb.add_argument("--voiced", default="")
    tb.add_argument("--out", required=True)
    a = ap.parse_args()
    {"bakeoff": bakeoff, "build": build, "train": train, "dpo_pairs": dpo_pairs, "dpo": dpo,
     "answer": answer, "text_baseline": text_baseline, "bench": bench}[a.cmd](a)


if __name__ == "__main__":
    main()
