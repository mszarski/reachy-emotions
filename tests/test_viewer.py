import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from rmr.motion import rpy_to_mat, traj_to_move
from rmr.reach import Reach
from rmr.viewer import entries

ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_ik_matches_the_sdk_ik():
    rng = np.random.default_rng(0)
    R, cases = Reach(), []
    while len(cases) < 200:
        H = np.eye(4)
        H[:3, :3] = rpy_to_mat(np.radians(rng.uniform([-20, -25, -40], [20, 25, 40]))[None])[0]
        H[:3, 3] = rng.uniform([-0.01, -0.01, -0.015], [0.01, 0.01, 0.02])
        yaw = float(np.radians(rng.uniform(-60, 60)))
        q = R.ik(H, yaw)
        if np.all(np.isfinite(q)):
            cases.append((H.tolist(), yaw, q.tolist()))
    script = ("import { headJoints } from './visualizer/src/StewartIK.js';"
              "const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "console.log(JSON.stringify(cases.map(([H, y]) => headJoints(H, y))));")
    script = script.replace("require('fs')", "(await import('fs'))")
    out = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(cases), cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    js = np.array(json.loads(out))
    py = np.array([c[2] for c in cases])
    assert js.shape == py.shape == (200, 7)
    assert np.abs(js - py).max() < 1e-9


def test_gallery_groups_variants_and_keeps_recipes(tmp_path):
    os.makedirs(tmp_path / "motions")
    A = np.zeros((5, 9))
    for i in range(2):
        json.dump(traj_to_move(A + 0.1234567 * i, "sneezing. Ah choo."), open(tmp_path / "motions" / f"s__{i}.json", "w"))
    json.dump(traj_to_move(A, "brave."), open(tmp_path / "motions" / "b__0.json", "w"))
    json.dump({"sneezing. Ah choo.": "hold 1"}, open(tmp_path / "recipes.json", "w"))
    e = entries(str(tmp_path), "demo")
    assert [(x["prompt"], len(x["moves"]), x["recipe"], x["source"]) for x in e] == \
        [("brave.", 1, "", "demo"), ("sneezing. Ah choo.", 2, "hold 1", "demo")]
    assert e[1]["moves"][1]["set_target_data"][0]["antennas"][0] == 0.12346


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_feasible_and_blend_pose_match_python():
    from rmr.reach import se3_interp

    rng = np.random.default_rng(7)
    R = Reach()
    poses = []
    for _ in range(150):
        H = np.eye(4)
        H[:3, :3] = rpy_to_mat(np.radians(rng.uniform([-45, -45, -60], [45, 45, 60]))[None])[0]
        H[:3, 3] = rng.uniform([-0.025, -0.025, -0.03], [0.025, 0.025, 0.035])
        yaw = float(np.radians(rng.uniform(-70, 70)))
        poses.append((H.tolist(), yaw, R.reachable(H, yaw)))
    blends = []
    for _ in range(40):
        H0, H1 = np.eye(4), np.eye(4)
        H0[:3, :3] = rpy_to_mat(np.radians(rng.uniform(-30, 30, 3))[None])[0]
        H1[:3, :3] = rpy_to_mat(np.radians(rng.uniform(-30, 30, 3))[None])[0]
        H0[:3, 3], H1[:3, 3] = rng.uniform(-0.02, 0.02, 3), rng.uniform(-0.02, 0.02, 3)
        w = float(rng.uniform(0.0, 1.0))
        blends.append((H0.reshape(-1).tolist(), H1.reshape(-1).tolist(), w, se3_interp(H0, H1, w).tolist()))
    script = (
        "import { feasible, headJoints } from './visualizer/src/StewartIK.js';"
        "import { blendPose } from './visualizer/src/Player.js';"
        "import { downsample16k } from './visualizer/src/Listen.js';"
        "const fs = await import('fs');"
        "const { poses, blends } = JSON.parse(fs.readFileSync(0, 'utf8'));"
        "const f = poses.map(([H, y]) => feasible(headJoints(H, y)));"
        "const b = blends.map(([A, B, w]) => blendPose(A, B, w));"
        "const n = 48000;"
        "const voice = Float32Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 400 * i / 48000));"
        "const alias = Float32Array.from({ length: n }, (_, i) => Math.sin(2 * Math.PI * 12000 * i / 48000));"
        "const rms = (a) => Math.sqrt(a.slice(200, -200).reduce((s, x) => s + x * x, 0) / (a.length - 400));"
        "console.log(JSON.stringify({ f, b, voiceRms: rms(downsample16k(voice, 48000)), aliasRms: rms(downsample16k(alias, 48000)) }));"
    )
    out = json.loads(subprocess.run(["node", "--input-type=module", "-e", script],
                                    input=json.dumps({"poses": poses, "blends": blends}),
                                    cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert out["f"] == [p[2] for p in poses]
    for got, (_, _, _, want) in zip(out["b"], blends):
        assert np.abs(np.array(got) - np.array(want)).max() < 1e-6
    assert out["voiceRms"] > 0.68 and out["aliasRms"] < 0.02    # 400 Hz kept, 12 kHz alias rejected >30 dB
