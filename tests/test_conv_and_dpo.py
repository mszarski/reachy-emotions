import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import conv_audio  # noqa: E402


def test_dailytalk_labels_and_held_out_split_never_leak(tmp_path):
    (tmp_path / "train_frame.txt").write_text(
        "0_0_d10|0|ph|what happened?|surprise\n"
        "1_1_d10|1|ph|my flight got cancelled.|anger\n"
        "0_0_d11|0|ph|good morning!|happiness\n"
        "1_1_d11|1|ph|morning, how are you?|none\n"
        "2_0_d11|0|ph|a bit worried about the exam.|fear\n"
    )
    (tmp_path / "val_frame.txt").write_text("0_0_d12|0|ph|i miss home.|sadness\n")
    labels = conv_audio.dailytalk_labels(str(tmp_path))
    assert labels[(10, 0, 0)] == "surprised" and labels[(10, 1, 1)] == "angry"
    assert labels[(11, 0, 0)] == "happy" and labels[(11, 1, 1)] == "neutral" and labels[(11, 2, 0)] == "anxious"
    assert labels[(12, 0, 0)] == "sad"

    rows = [
        {"clip": f"dt_{c}_{t}_0", "audio": f"dailytalk:s:{c}_{t}_0", "source": "dailytalk", "speaker": "dt_0",
         "conversation_id": c, "feeling": f, "label": f, "text": f"line {c} {t}", "context": ["prev"] if t else [],
         "eval": conv_audio.held_out_dialog(c)}
        for c, f in ((10, "angry"), (11, "happy"), (12, "sad"), (15, "happy"))
        for t in (0, 1)
    ]
    tr, ev = conv_audio.select_dailytalk(rows, per_feeling=10, eval_per_feeling=10)
    tr_convs = {r["conversation_id"] for r in tr}
    ev_convs = {r["conversation_id"] for r in ev}
    assert tr_convs == {11, 12} and ev_convs == {10, 15} and not (tr_convs & ev_convs)
    assert all(not conv_audio.held_out_dialog(c) for c in tr_convs)
    assert all(conv_audio.held_out_dialog(c) for c in ev_convs)
    assert not conv_audio.BACKCHANNEL.match("That sounds like a great plan")
    assert conv_audio.BACKCHANNEL.match("Mm-hmm.")


def test_audio_llm_build_merges_conversational_and_dpo_pairs(tmp_path):
    import audio_llm

    sft1, sft2 = tmp_path / "sft_v8", tmp_path / "sft_conv"
    sft1.mkdir()
    sft2.mkdir()
    ans = {"feeling": "happy", "response": "joy. You perk up.", "recipe": "go .3 e=-5 z=8 E=2 | hold .8",
           "reading": "Cheerful."}
    ans_bad = {"feeling": "neutral", "response": "still. You wait.", "recipe": "hold 1 E=0.5", "reading": "Flat."}

    (tmp_path / "heard1.jsonl").write_text(
        json.dumps({"clip": "t_01", "tone": "1001_IEO_HAP_HI.wav", "text": "It's eleven o'clock.", "context": []}) + "\n"
    )
    (tmp_path / "heard2.jsonl").write_text(
        json.dumps({"clip": "dt_11_2_0", "audio": "dailytalk:data/train-00000-of-00009.parquet:11_2_0",
                    "text": "I got the job!", "context": ["How did the interview go?"]}) + "\n"
    )
    (sft1 / "train.jsonl").write_text(json.dumps({"clip": "t_01", "label": "happy",
                                                  "messages": [{"role": "assistant", "content": json.dumps(ans)}]}) + "\n")
    (sft1 / "val.jsonl").write_text("")
    (sft2 / "train.jsonl").write_text(json.dumps({"clip": "dt_11_2_0", "label": "happy",
                                                  "messages": [{"role": "assistant", "content": json.dumps(ans)}]}) + "\n")
    (sft2 / "val.jsonl").write_text("")

    out_dir = tmp_path / "manifest"
    audio_llm.build(argparse.Namespace(
        sft=[str(sft1), str(sft2)], heard=[str(tmp_path / "heard1.jsonl"), str(tmp_path / "heard2.jsonl")],
        voiced="", out=str(out_dir), max_wer=0.35, order="feeling,recipe,response,reading",
        no_transcript=False, distract=0.0,
    ))
    built = [json.loads(x) for x in (out_dir / "train.jsonl").read_text().splitlines()]
    assert len(built) == 2
    by_clip = {r["clip"]: r for r in built}
    assert by_clip["t_01"]["audio"] == "crema:1001_IEO_HAP_HI.wav"
    assert by_clip["dt_11_2_0"]["audio"].startswith("dailytalk:")
    assert by_clip["dt_11_2_0"]["context"] == ["How did the interview go?"]
    assert list(json.loads(by_clip["dt_11_2_0"]["answer"]).keys()) == ["feeling", "recipe", "response", "reading"]

    dpo_in = tmp_path / "dpo_text.jsonl"
    dpo_in.write_text(json.dumps({
        "clip": "dt_11_2_0",
        "chosen": [{"role": "assistant", "content": json.dumps(ans)}],
        "rejected": [{"role": "assistant", "content": json.dumps(ans_bad)}],
    }) + "\n")
    dpo_out = tmp_path / "dpo_audio.jsonl"
    audio_llm.dpo_pairs(argparse.Namespace(
        dpo=str(dpo_in), heard=[str(tmp_path / "heard2.jsonl")], voiced="", out=str(dpo_out),
        max_wer=0.35, order="feeling,recipe,response,reading",
    ))
    pairs = [json.loads(x) for x in dpo_out.read_text().splitlines()]
    assert len(pairs) == 1 and pairs[0]["audio"].startswith("dailytalk:")
    assert list(json.loads(pairs[0]["chosen"]).keys()) == ["feeling", "recipe", "response", "reading"]


def test_multimodal_dpo_loss_and_gradient_step_prefer_chosen():
    torch = pytest.importorskip("torch")
    import audio_llm

    torch.manual_seed(0)
    vocab = 16
    emb = torch.nn.Linear(vocab, vocab, bias=False)
    # Prompt tokens [1, 2] masked with -100; completion tokens [3, 4] (chosen) vs [5, 6] (rejected)
    x_w = torch.nn.functional.one_hot(torch.tensor([[1, 2, 3, 4]]), vocab).float()
    x_l = torch.nn.functional.one_hot(torch.tensor([[1, 2, 5, 6]]), vocab).float()
    lab_w = torch.tensor([[-100, -100, 3, 4]])
    lab_l = torch.tensor([[-100, -100, 5, 6]])
    with torch.no_grad():
        ref_w = audio_llm.seq_logp(emb(x_w), lab_w)
        ref_l = audio_llm.seq_logp(emb(x_l), lab_l)
        #Changing prompt logits cannot change masked seq_logp
        logits_mod = emb(x_w).clone()
        logits_mod[:, 0, :] += 50.0
        assert torch.allclose(audio_llm.seq_logp(logits_mod, lab_w), ref_w)

    opt = torch.optim.SGD(emb.parameters(), lr=0.5)
    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss, acc = audio_llm.dpo_loss(audio_llm.seq_logp(emb(x_w), lab_w), audio_llm.seq_logp(emb(x_l), lab_l),
                                       ref_w, ref_l, beta=0.2)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0] and float(acc.detach()) == 1.0


def test_generator_cli_projects_puppet_clips_and_defaults_to_v2_simplify(tmp_path):
    from rmr.generator.__main__ import _moves
    from rmr.reach import Reach

    # An out-of-range pose (z = +0.20 m) must be projected onto Reach.reachable when loaded via --clips
    H_bad = np.eye(4)
    H_bad[2, 3] = 0.20
    move = {"time": [0.0, 0.04], "set_target_data": [{"head": H_bad.tolist(), "antennas": [0.0, 0.0], "body_yaw": 0.0}] * 2}
    (tmp_path / "wrapped.json").write_text(json.dumps({"id": "c1", "label": "sheepish", "move": move}))
    (tmp_path / "bare.json").write_text(json.dumps(move))
    got, _ = _moves(argparse.Namespace(emotions_dir=None, hub=False, dances=False, clips=str(tmp_path)))
    R = Reach()
    assert len(got) == 2
    for _, m in got:
        for f in m["set_target_data"]:
            assert R.reachable(np.array(f["head"]), f.get("body_yaw", 0.0))


def test_prefer_whisper_transcript_dropout_and_repeated_sft_flags(tmp_path, monkeypatch):
    import soundfile as sf

    import audio_llm

    voiced = tmp_path / "voiced"
    voiced.mkdir()
    sf.write(voiced / "s1.wav", np.zeros(8000, np.float32), 16000)
    (voiced / "check.jsonl").write_text(json.dumps({"clip": "s1", "wer": 0.05, "heard": "Whisper heard s1"}) + "\n")

    heard = tmp_path / "heard.jsonl"
    heard.write_text(
        json.dumps({"clip": "s1", "text": "Script s1!"}) + "\n"
        + json.dumps({"clip": "dt_1_0_0", "audio": "dailytalk:data/train.parquet:1_0_0",
                      "text": "Script dt!", "whisper_text": "Whisper heard dt"}) + "\n"
    )
    ans = json.dumps({"feeling": "happy", "response": "Warm nod.", "recipe": "go .5 p=-5 E=1", "reading": "Cheerful."})
    sft1, sft2 = tmp_path / "sft1", tmp_path / "sft2"
    sft1.mkdir(); sft2.mkdir()
    (sft1 / "train.jsonl").write_text(json.dumps({"clip": "s1", "label": "happy", "messages": [{"role": "assistant", "content": ans}]}) + "\n")
    (sft1 / "val.jsonl").write_text("")
    (sft2 / "train.jsonl").write_text(json.dumps({"clip": "dt_1_0_0", "label": "happy", "messages": [{"role": "assistant", "content": ans}]}) + "\n")
    (sft2 / "val.jsonl").write_text("")

    out = tmp_path / "built"
    monkeypatch.setattr("sys.argv", [
        "audio_llm.py", "build", "--sft", str(sft1), "--sft", str(sft2),
        "--heard", str(heard), "--voiced", str(voiced), "--prefer-whisper", "--distract", "0.0", "--out", str(out),
    ])
    audio_llm.main()
    by_clip = {r["clip"]: r for r in map(json.loads, (out / "train.jsonl").read_text().splitlines())}
    assert set(by_clip) == {"s1", "dt_1_0_0"}
    assert by_clip["s1"]["text"] == "Whisper heard s1"
    assert by_clip["dt_1_0_0"]["text"] == "Whisper heard dt"

