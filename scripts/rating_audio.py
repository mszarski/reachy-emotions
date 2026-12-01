"""Give the rating page's real-voice items their audio: the CREMA-D clip each one was read from.

  python scripts/rating_audio.py --items runs/rating_clean/set/items.json --out runs/rating_clean/set/audio

Items on the tone test and the tone-only training clips come from real CREMA-D recordings (ODbL / Database Contents
License, CheyneyComputerScience/CREMA-D); hearing them lets a rater judge whether Reachy read the tone right, not
just its words. Writes ``<out>/<clip>.mp4`` (AAC audio, 48 kbps) and adds ``"audio": "<clip>.mp4"`` to those items.
Synthetic lines have no audio and stay text only.
"""
import argparse
import json
import os
import subprocess
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heard", nargs="*", default=[], help="optional heard.jsonl manifests for dailytalk:/ami:/crema: specs")
    ap.add_argument("--voiced", default="", help="optional folder of cloned <clip>.wav voicings")
    a = ap.parse_args()
    import imageio_ffmpeg
    import soundfile as sf

    from audio_llm import _audio_spec_for_row, resolve_audio_map

    items = json.load(open(a.items))
    heard_map = {}
    for hp in a.heard:
        for line in open(hp):
            r = json.loads(line)
            heard_map[r["clip"]] = r
    spec_by_id, specs = {}, []
    for it in items:
        cid = it["clip"]
        row = heard_map.get(cid, {"clip": cid, **({"tone": cid.removeprefix("t_")} if cid.endswith(".wav") else {})})
        try:
            sp = _audio_spec_for_row(row, a.voiced)
            spec_by_id[it["id"]] = sp
            specs.append(sp)
        except KeyError:
            pass
    wav_map = resolve_audio_map(specs, voiced=a.voiced) if specs else {}
    os.makedirs(a.out, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    for it in items:
        sp = spec_by_id.get(it["id"])
        if not sp or sp not in wav_map:
            continue
        safe = it["clip"].replace("/", "_").removesuffix(".wav")
        dst = os.path.join(a.out, safe + ".mp4")
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, wav_map[sp], 16000)
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", tmp.name, "-vn", "-c:a", "aac",
                            "-b:a", "48k", dst], check=True)
        it["audio"] = os.path.basename(dst)
    with open(a.items, "w") as f:
        json.dump(items, f, indent=1)
    print(f"{sum('audio' in it for it in items)} of {len(items)} items have audio -> {a.out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    main()
