"""Teacher-label MELD training clips (or synthetic lines, scripts/synth_heard.py) for the distilled responder, keeping only answers the human labels agree with.

  python scripts/label_respond.py --heard runs/listen_train/heard.jsonl --teacher Qwen/Qwen3-Next-80B-A3B-Instruct \
      --out runs/respond_sft

For each clip (from scripts/listen_meld.py) the teacher writes {feeling, reading, response} (rmr.respond) and a recipe
for the response (zero-shot planner, same model). Kept when the teacher's feeling matches MELD's label and, for
neutral / happy / sad / angry, the recipe passes the physical check of scripts/eval_respond.py. Writes
labels.jsonl (everything, resumable), train.jsonl / val.jsonl (chat messages for rmr.planner.finetune train).
"""
import argparse
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from eval_respond import physical_ok  # noqa: E402

MELD = {"neutral": "neutral", "joy": "happy", "sadness": "sad", "anger": "angry", "disgust": "angry",
        "fear": "anxious", "surprise": "surprised"}


def label_of(r):
    """The human label: MELD's, DailyTalk's, or the feeling a synthetic line was written with; ``None`` if unlabelled."""
    if r.get("feeling"):
        return r["feeling"]
    return MELD[r["meld_emotion"]] if "meld_emotion" in r else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heard", required=True)
    ap.add_argument("--teacher", default="moonshotai/Kimi-K3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--recipe-batch", type=int, default=8)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--cap", type=int, default=0,
                    help="at most this many examples per feeling, answers the teacher got right first (0 = no cap)")
    ap.add_argument("--hinted", action="store_true",
                    help="also re-ask the teacher, with the human label as a hint, on clips it misread (labels_hinted.jsonl)")
    a = ap.parse_args()
    from concurrent.futures import as_completed

    from rmr.planner.write import write_recipes
    from rmr.respond import respond, student_messages

    os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.heard)]
    lab_path = os.path.join(a.out, "labels.jsonl")
    done = {json.loads(l)["clip"] for l in open(lab_path)} if os.path.exists(lab_path) else set()

    def label_one(r, hint=None):
        try:
            t = respond(r, model=a.teacher, temperature=0.4, hint=hint)
            return {"clip": r["clip"], "ok": True, **t}
        except Exception as e:
            return {"clip": r["clip"], "ok": False, "error": f"{type(e).__name__}: {e}"}

    todo = [r for r in rows if r["clip"] not in done]
    if todo:
        with ThreadPoolExecutor(a.workers) as ex, open(lab_path, "a") as f:
            futs = [ex.submit(label_one, r) for r in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                f.write(json.dumps(fut.result()) + "\n")
                f.flush()
                if i % 200 == 0 or i == len(todo):
                    print(f"labelled {i}/{len(todo)}", flush=True)
    labels = {json.loads(l)["clip"]: json.loads(l) for l in open(lab_path)}
    hinted = {}
    if a.hinted:
        hint_path = os.path.join(a.out, "labels_hinted.jsonl")
        hdone = {json.loads(l)["clip"] for l in open(hint_path)} if os.path.exists(hint_path) else set()
        wrong = [r for r in rows if label_of(r) and r["clip"] not in hdone and not (labels.get(r["clip"], {}).get("ok")
                 and labels[r["clip"]].get("feeling") == label_of(r))]
        if wrong:
            with ThreadPoolExecutor(a.workers) as ex, open(hint_path, "a") as f:
                futs = [ex.submit(label_one, r, label_of(r)) for r in wrong]
                for i, fut in enumerate(as_completed(futs), 1):
                    f.write(json.dumps(fut.result()) + "\n")
                    f.flush()
                    if i % 200 == 0 or i == len(wrong):
                        print(f"hinted {i}/{len(wrong)}", flush=True)
        if os.path.exists(hint_path):
            hinted = {json.loads(l)["clip"]: json.loads(l) for l in open(hint_path)}

    # Collect all usable teacher responses first, then write recipes in batches of --recipe-batch (resumable).
    chosen, need_recipes = {}, set()
    for r in rows:
        t, want = labels.get(r["clip"]), label_of(r)
        if want is None and t and t.get("ok") and t.get("feeling"):
            want = t["feeling"]
        if not want:
            continue
        was_hinted = False
        if not (t and t.get("ok")) or t.get("feeling") != want:
            was_hinted = True
            t = hinted.get(r["clip"])
            if not (t and t.get("ok")) or t.get("feeling") != want:
                continue
        chosen[r["clip"]] = (t, want, was_hinted)
        if not t.get("recipe") and t.get("response"):
            need_recipes.add(t["response"])
    rec_map = {}
    rec_path = os.path.join(a.out, "recipes.json")
    if need_recipes or os.path.exists(rec_path):
        rec_map = write_recipes(sorted(need_recipes), out_path=rec_path, model=a.teacher,
                                batch=a.recipe_batch, workers=max(1, a.workers // 2))

    keep, stats = [], {}
    for r in rows:
        t0, want = labels.get(r["clip"]), label_of(r)
        if want is None and t0 and t0.get("ok") and t0.get("feeling"):
            want = t0["feeling"]
        if not want:
            continue
        s = stats.setdefault(want, [0, 0, 0])
        s[0] += 1
        if r["clip"] not in chosen:
            continue
        t, want, was_hinted = chosen[r["clip"]]
        t = dict(t)
        if not t.get("recipe"):
            t["recipe"] = rec_map.get(t.get("response", ""))
        if not t.get("recipe"):
            continue
        s[1] += 1
        if want in ("neutral", "happy", "sad", "angry") and not physical_ok(want, t["recipe"]):
            continue
        s[2] += 1
        keep.append({"messages": student_messages(r, t), "label": want, "clip": r["clip"], "hinted": was_hinted})
    random.Random(0).shuffle(keep)
    if a.cap:      # hinting every misread clip over-represents the feelings the teacher found hardest (v2: angry)
        keep.sort(key=lambda x: x["hinted"])          # stable: unhinted first, shuffled within each group
        n = {}
        keep = [x for x in keep if n.setdefault(x["label"], 0) < a.cap and not n.update({x["label"]: n[x["label"]] + 1})]
        random.Random(1).shuffle(keep)
        print("after the cap:", dict(sorted(n.items())))
    val, train = keep[:a.val], keep[a.val:]
    for name, rs in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in rs)
    print("per feeling: clips / usable answer (agrees with the label" + (", or hinted" if a.hinted else "") +
          ") / also passes the physical check")
    for k, (n, agree, ok) in sorted(stats.items()):
        print(f"  {k:10s} {n:5d} {agree:5d} ({agree / max(n, 1):.0%}) {ok:5d}")
    print(f"train {len(train)} | val {len(val)} -> {a.out}")


if __name__ == "__main__":
    main()
