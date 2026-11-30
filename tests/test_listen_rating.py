import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from listen_rating import bradley_terry  # noqa: E402


def test_bradley_terry_recovers_the_order():
    true = {"a": 4.0, "b": 2.0, "c": 1.0, "d": 0.5}
    rng = random.Random(0)
    games = []
    for _ in range(30):
        for x, y in itertools.combinations(true, 2):
            win = x if rng.random() < true[x] / (true[x] + true[y]) else y
            games.append((win, y if win == x else x, 1.0))
    s = bradley_terry(list(true), games)
    assert sorted(s, key=lambda n: -s[n]) == ["a", "b", "c", "d"]
    assert 2.5 < s["a"] / s["c"] < 6.5          # true ratio 4


def test_ties_and_unbeaten_styles_stay_finite():
    s = bradley_terry(["a", "b"], [("a", "b", 1.0), ("a", "b", 1.0), ("a", "b", 0.5), ("b", "a", 0.5)])
    assert s["a"] > s["b"] > 0


def test_adaptive_duels_beat_random_pairs():
    import re
    import shutil
    import subprocess

    import pytest
    if not shutil.which("node"):
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(["node", str(root / "tests" / "duel_sim.mjs"), str(root / "deploy" / "listen_duel_page.html"),
                          "40", "150"], capture_output=True, text=True, check=True).stdout
    regret = {m.group(1): float(m.group(2)) for m in re.finditer(r"(random|adaptive)\s+40 votes:.*regret ([\d.]+)", out)}
    assert regret["adaptive"] < regret["random"] - 0.1, out


def test_duel_page_never_repeats_clips_or_pairs_and_rating_page_shuffles_candidates():
    import json
    import shutil
    import subprocess

    import pytest
    if not shutil.which("node"):
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[1]
    script = r"""
const fs = require('fs');
const duel = fs.readFileSync(process.argv[1], 'utf8');
const code = duel.split('// <duel>')[1].split('\n').slice(1).join('\n').split('// </duel>')[0];
const { nextDuel } = new Function(code + '; return { nextDuel };')();
let s = 42;
const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
const S = Array.from({ length: 12 }, (_, i) => 's' + i);
const clips = Array.from({ length: 20 }, (_, i) => 'c' + i);
const votes = [];
for (let i = 0; i < 20; i++) {
  const d = nextDuel(S, votes, clips, rnd);
  if (d.repeat) throw new Error('unexpected repeat flag');
  votes.push({ ...d, choice: i % 2 ? 'left' : 'right' });
}
const uniqueClips = new Set(votes.map((v) => v.clip));
const uniquePairs = new Set(votes.map((v) => [v.l, v.r].sort().join(':')));
if (uniqueClips.size !== 20) throw new Error('clip repeated: ' + uniqueClips.size);
if (uniquePairs.size !== 20) throw new Error('pair repeated: ' + uniquePairs.size);

// Also verify rating_page.html shuffled(seed, k) permutes k=4 candidates even when ITEMS has only 1 item
const rpage = fs.readFileSync(process.argv[2], 'utf8');
const m = rpage.match(/function shuffled\(seed, n = ITEMS\.length\)\s*\{[\s\S]*?\n\}/);
if (!m) throw new Error('shuffled(seed, n) not found');
const shuffled = new Function('const ITEMS = [{id:"only"}]; ' + m[0] + '; return shuffled;')();
const seenOrders = new Set();
for (let r = 0; r < 20; r++) {
  const disp = shuffled('rater' + r + ':only', 4);
  if (disp.length !== 4 || [...disp].sort().join(',') !== '0,1,2,3') throw new Error('bad permutation: ' + disp);
  seenOrders.add(disp.join(','));
}
if (seenOrders.size < 4) throw new Error('candidates not shuffled when ITEMS.length < k');
console.log(JSON.stringify({ uniqueClips: uniqueClips.size, uniquePairs: uniquePairs.size, orders: seenOrders.size }));
"""
    res = subprocess.run(["node", "-e", script, str(root / "deploy" / "listen_duel_page.html"),
                          str(root / "deploy" / "rating_page.html")], capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    assert info["uniqueClips"] == 20 and info["uniquePairs"] == 20 and info["orders"] >= 4

