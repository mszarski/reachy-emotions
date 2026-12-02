# Responding to how people sound

Hold to talk in the viewer (or `python -m rmr.converse clip.wav`): speech → transcript and tone → an LLM decides how
Reachy responds → the motion pipeline. Every model is openly licensed and runs locally.

| stage | model | licence |
|---|---|---|
| speech to text | `openai/whisper-small` | Apache-2.0 |
| emotion from the voice | `3loi/SER-Odyssey-Baseline-WavLM-Categorical` + `...-Multi-Attributes` (Goncalves et al., Odyssey 2024; trained on MSP-Podcast) | MIT |
| deciding the response, and the zero-shot planner | Qwen3 instruct models, e.g. `Qwen/Qwen3-4B-Instruct-2507` (local), `Qwen/Qwen3-Next-80B-A3B-Instruct` (live Space) | Apache-2.0 |
| fine-tuned planner (optional) | `mszarski/reachy-mini-planner-4b` (Qwen3.5-4B + LoRA) | Apache-2.0 base |
| motion | `generator_v2.pt` (this repo, trained on Pollen's Apache-2.0 clips) | |

The MSP-Podcast models are rebuilt in `rmr/voice.py` and load their weights strictly, so no remote code runs.

## How often the voice reading is right

`scripts/eval_voice_emotion.py`: four emotions every candidate can name, 100 clips each (chance 25%), unweighted
accuracy. MELD is conversation from *Friends* (closest to what Reachy hears); CREMA-D is acted.

| model | licence | MELD (conversation) | CREMA-D (acted) |
|---|---|---|---|
| **MSP-Podcast WavLM** (used) | MIT | **46%** | 59% |
| SpeechBrain wav2vec2 IEMOCAP | Apache-2.0 | 43% | 53% |
| wav2vec2 trained on acted sets (Dpngtm) | MIT | 30% | 90% |

- The model trained on acted speech is near chance on conversation (it most likely saw CREMA-D in training); acted
  benchmarks say little about real use.
- Even the best model is wrong more often than right on natural speech. MSP's main confusion is neutral heard as happy;
  it catches sadness 30% of the time. So the responder is told that the voice reading is often wrong and that the
  words win when they disagree, and responses stay gentle.

## End to end (MELD test clips)

With `Qwen/Qwen3-Next-80B-A3B-Instruct` (HF Inference) as responder and zero-shot planner:

| clip (MELD label) | heard | voice reading | Reachy's response |
|---|---|---|---|
| sadness | "…It's really bad. The only thing there that isn't burned is an axe…" | happy 69% (wrong) | notices "devastating news with an oddly cheerful tone"; tilts slowly, ears drooping a little |
| anger | "Look, I fell asleep before I could take a shower. Now I don't have time." | angry 79% | a slow, calm forward tilt and one gentle nod |
| joy | "Well, that makes me feel so good." | happy 87% | perks up, antennas up, light bounce |
| neutral | "Yeah, I really like his glasses." | happy 81% (wrong) | a soft perk-up |

About 6-7 s per response on a 4-core CPU (listening 3.5-4.5 s, planning 1-2 s, generation < 1 s).

Fully offline (`HF_HUB_OFFLINE=1`, `PLANNER_BASE_URL=local`, `Qwen/Qwen3-4B-Instruct-2507` in-process for both the
responder and the planner) works on the same clips, at 60-75 s per response on that CPU (mostly the 4B model writing
the recipe in plain transformers, unquantised). The small model judges worse: it handled anger well but read the
sad clip as cheerful and shared the joy. For local use, a quantised model in Ollama or llama.cpp is much faster, and a
larger instruct model (or the fine-tuned planner for the recipe) responds better.

## End-to-end evaluation (200 MELD test clips)

`scripts/eval_respond.py`: 50 clips each of neutral, joy, sadness and anger from MELD's test split (real dialogue).
Reading = the responder's `feeling` against MELD's human label (4-class unweighted accuracy, chance 25%). Response =
physical checks on the motion recipe against how the person actually felt (sad → gentle, angry → calm, happy →
joyful, neutral → attentive), with a missing recipe counted as a failure. With the two previous lines of the dialogue
as context.

| responder | reads tone only | words only | words + tone | appropriate response | valid recipe | LLM calls |
|---|---|---|---|---|---|---|
| voice model alone | 33% | | | | | |
| Qwen3-Next-80B-A3B-Instruct (hosted) | | 45% | 48% | 66% | 97% | 2 |
| Qwen3-4B-Instruct-2507 (local, off the shelf) | | 48% | 37% | 58% | 78% | 2 |
| student v1: Qwen3-4B distilled (local) | | | 46% | 64% | **100%** | **1** |
| student v2: + hinted relabelling (local) | | | 49% | 74% | **100%** | **1** |
| **student v3**: + per-feeling cap, recipe first (local) | | | **50%** | **73%** | **100%** | **1** |
| student v3 small: same data on Qwen3-1.7B (local) | | | 45% | 71% | **100%** | **1** |

- The voice reading adds little: nothing for the 80B (45% → 48% is within noise for 200 clips), and it misleads the
  off-the-shelf 4B (48% → 37%), which over-trusts it.
- Context (the previous two lines) changed little for either model.
- The most common error for the 80B and student v1 is anger read as happiness (16-18 of 50 angry clips): MELD's
  anger is often sarcastic, and the voice model hears it as happy. Student v2 fixes most of it (3 of 50).

## The distilled student

One local model does the responder's and the planner's job in one call: heard → `{feeling, reading, response,
recipe}` (`rmr.respond.Student`, `--voice-model mszarski/reachy-voice:student/v3`).

- Data: 4,898 MELD *training* clips, listened to on a GPU job (`scripts/listen_meld.py`, $0.57); the 80B teacher
  labelled each (`scripts/label_respond.py`); kept only answers whose `feeling` matches MELD's human label and whose
  recipe passes the physical check: 1,870 examples (teacher agreement by label: happy 62%, sad 47%, angry 35%,
  surprised 30%, neutral 26%, anxious 24%).
- Training: LoRA on Qwen3-4B-Instruct-2507 (Apache-2.0), 2 epochs, one A10G, 26 min ($0.55); val loss 1.37 → 0.44.
- Result: reads people about as well as the 80B (46% vs 48%), always writes a valid recipe (100% vs 78% for the base
  4B), responds appropriately 64% of the time (base 4B 58%, 80B 66%), in one call instead of two. On the "bad news
  told as a joke" clip the voice model hears *happy*; the base 4B shared the joy, the student read "overwhelmed by
  loss, despite a happy tone in their voice" and gave three slow, comforting nods.
- Speed: 0.65 s per answer batched on an A10G. On a 4-core CPU, unquantised in transformers, a cold process takes
  about 70 s (model loading included).

### Student v2: learning from the teacher's mistakes

v1 only learned from clips the teacher read right, so it never saw the hard ones: the teacher agreed with the human
label on just 35% of angry clips, and the angry clips it got right were the obvious ones. For v2 the teacher answered
each of the 2,971 clips it had misread again, this time told the human label and asked to find the cues for it in the
words, the conversation and the voice, and to write its reading as if it had noticed them itself (rationalisation, as
in STaR). The student is trained on that answer without the hint, so at test time it has to find the cues itself.
4,609 training examples (v1: 1,770; angry 1,155 vs about 400), same training recipe, 69 min of training on an A10G (about $1.25 for the job).

Reading per true feeling, out of 50 clips each (rows: MELD label; columns: the model's reading):

| | v1 → neutral | happy | sad | angry | other | v2 → neutral | happy | sad | angry | other |
|---|---|---|---|---|---|---|---|---|---|---|
| neutral | 16 | 15 | 8 | 2 | 9 | **24** | 5 | 6 | 5 | 10 |
| happy | 7 | **34** | 2 | 1 | 6 | 8 | 27 | 1 | 8 | 6 |
| sad | 2 | 10 | **25** | 4 | 9 | 7 | 5 | 20 | 12 | 6 |
| angry | 3 | 16 | 4 | 18 | 9 | 6 | 3 | 3 | **27** | 11 |

- Anger read as happiness: 16 → 3; angry recall 36% → 54%; neutral read as happy 15 → 5.
- The cost: v2 now reads some sad (12) and happy (8) clips as angry; it over-learned anger a little. Hinting
  every misread clip shifted the label balance toward the classes the teacher found hardest; rebalancing the
  hinted set is the obvious next tweak.
- Responses improve more than readings (64% → 74%, above the 80B teacher's 66%): reading sadness as anger still
  gets a calm, slow response, which suits both, while reading anger as joy got a bouncy one.

### Student v3: balanced, and the recipe first

v2 over-learned anger, because hinting every misread clip gave it 1,155 angry examples to 541 sad ones. For v3,
`scripts/label_respond.py --cap 700` keeps at most 700 examples per feeling, preferring answers the teacher got right
unaided (3,460 examples). The answer also changed order to feeling, response, recipe, reading, so a streaming client
can start the motion before the reading is written (`rmr.respond.ANSWER_ORDER`).

| reading, of 50 clips each | v2: sad → angry | happy → angry | angry → angry | angry → happy |
|---|---|---|---|---|
| v2 | 12 | 8 | 27 | 3 |
| v3 | **5** | **4** | 23 | 6 |
| v3 small (1.7B) | 5 | 6 | 21 | 7 |

The cap removes most of v2's false anger at a small cost in angry recall, with overall reading (50%) and responses
(73%) unchanged. Training cost about $1.20 (4B) and $0.50 (1.7B) on an A10G.

**Speed with streaming** (Q4_K_M behind `llama-server`, 4-vCPU cloud VM, CPU only, median over 10 clips):

| | first motion | full answer |
|---|---|---|
| v3 (4B, 2.5 GB) | 15.0 s | 19.4 s |
| v3 small (1.7B, 1.1 GB) | **5.8 s** | 7.5 s |

`/api/respond?stream=1` sends the motion as soon as the recipe is complete; on this CPU the 1.7B student starts
moving in under 6 s. On a GPU both are well under a second. Pick v3 for the best reading, v3 small for a CPU-only
laptop. The small model is a hybrid thinking model: start `llama-server` with
`--chat-template-kwargs '{"enable_thinking":false}'`, as it was trained.

### Quantised for laptops (GGUF)

`scripts/gguf_student.sh` (a CPU job, $0.02) converts the merged student with llama.cpp to
`mszarski/reachy-voice/gguf/{v1,v2,v3}` and `gguf/v3-1.7b` (1.1 GB; same file name): `reachy-voice-4b-Q4_K_M.gguf` (2.5 GB) and `Q8_0` (4.3 GB). On a balanced 60-clip
subset of the evaluation, Q4_K_M behind `llama-server` vs the full-precision student:

| student v1 | reads people (UA) | appropriate response | valid recipe | same feeling as bf16 | seconds per answer |
|---|---|---|---|---|---|
| bf16, transformers | 40% | 57% | 100% | | 0.65 batched (A10G GPU) |
| Q4_K_M, llama.cpp | 35% | 63% | 100% | 55 / 60 | 15.5 median, 24 max (4 vCPU, CPU only) |

The differences are within noise for 60 clips (3-4 clips each way). 15 s is on a small 4-vCPU cloud VM (8 tokens/s);
a laptop with Metal or any GPU is several times faster, and a recent 8-core CPU about twice as fast.

### Served on a GPU (the live Space)

The live Space (`deploy/live_space.py`, an L4) first ran the student in bf16 with transformers: the first motion
came 4.8-7.1 s after the person stopped, almost all of it the model writing its answer. The L4 reads all 8 GB of
weights per token, so bf16 cannot go much past ~35 tokens/s. Serving a GGUF build with llama.cpp's CUDA server in
the same container (`deploy/start.sh`) reads fewer bytes per token. `scripts/gguf_eval_job.sh` scores a build on
the clean evaluation sets on a GPU job:

| v8-dpo | lines UA | lines physical | tone UA | tone physical | same feeling as bf16 | model time to first motion |
|---|---|---|---|---|---|---|
| bf16, transformers | 64.8% | 90.3% | 42.3% | 77.5% | | 4.3-5.7 s |
| Q8_0, llama.cpp | 64.2% | 89.7% | 42.7% | 78.3% | 531 / 555 | 2.0-2.6 s |
| Q4_K_M, llama.cpp | 65.2% | 88.0% | 41.7% | **70.0%** | 464 / 555 | 1.3-2.0 s |

Q4_K_M reads people as well, but its responses fit physically less often on the tone test (31 clips lost vs 13
gained against bf16, sign test p = 0.01): when only the voice gives the feeling away, the 4-bit model's motion
drifts. Q8_0 is indistinguishable from bf16 (2 lost, 4 gained), so the Space serves Q8_0: the first motion now comes
2.4-2.7 s after a short line ends (3.4-4.0 s after a 9 s one, most of the extra being Whisper), about twice as fast.

## Running it locally

```bash
pip install -e ".[ik,generator,hf,serve,voice]"
# any OpenAI-compatible local server, e.g. Ollama or llama.cpp serving Qwen3-4B-Instruct-2507 (GGUF)
PLANNER_BASE_URL=http://localhost:11434/v1 PLANNER_API_KEY=local \
  python -m rmr.server --model <served model name> --ckpt hf://mszarski/reachy-motion-generator/generator_v2.pt
# or the distilled student, one local call, no server and no network after the first download
python -m rmr.converse clip.wav --voice-model mszarski/reachy-voice:student/v8-dpo --out runs/converse
python -m rmr.server --voice-model mszarski/reachy-voice:student/v8-dpo --ckpt hf://mszarski/reachy-motion-generator/generator_v2.pt
# or the quantised student behind llama.cpp (2.5 GB, CPU is fine) ...
hf download mszarski/reachy-voice gguf/v8-dpo/reachy-voice-4b-Q4_K_M.gguf --local-dir .
llama-server -m gguf/v8-dpo/reachy-voice-4b-Q4_K_M.gguf --port 8080 -c 4096
# (the 1.7B: gguf/v5-1.7b/... (file name says 4b), and add --chat-template-kwargs '{"enable_thinking":false}')
python -m rmr.server --voice-model http://localhost:8080/v1 --ckpt hf://mszarski/reachy-motion-generator/generator_v2.pt
# ... or Ollama (deploy/ollama/Modelfile)
ollama create reachy-voice -f deploy/ollama/Modelfile
python -m rmr.server --voice-model "http://localhost:11434/v1#reachy-voice" --ckpt hf://mszarski/reachy-motion-generator/generator_v2.pt
```

With a student, the server calibrates the voice readings per session by default (`--no-calibrate` to turn it
off); v5 is the licence-clean student. The quantised v5 1.7B (Q4_K_M, 1.1 GB) agrees with full precision on 47 of
60 tone-test clips and scores the same (19 of 60), with every recipe valid. The llama.cpp route is tested here; the Ollama Modelfile is not (Ollama wasn't installable in this environment).

Open `http://localhost:7860` and hold the mic button, or press **Hands-free** and just talk: the viewer sends each
turn when you pause for 0.9 s (after at least 0.6 s of speech), and doesn't take a new turn while Reachy answers.
Browsers allow the microphone on localhost and HTTPS.

## On the robot

`rmr/robot.py` runs the same loop on a Reachy Mini: the robot's microphone feeds the listening controller at 25 Hz
(`set_target` on every frame), the end of a turn is posted to the server (`/api/respond?stream=1`), and the answer is
played frame by frame as soon as it arrives. The models stay on the server, a laptop or the Space, so the robot side
needs only the `reachy-mini` SDK.

```bash
python -m rmr.robot --server http://<laptop>:7860                 # robot mic, hands-free
python -m rmr.robot --server http://localhost:7860 --wav talk.wav  # a recording instead of the mic
```

Tested against the SDK's MuJoCo simulator (`reachy-mini-daemon --sim --headless --no-media`), not yet on hardware:
a 3.7 s MELD clip → heard after 5.7 s (Whisper and the voice models on CPU) → moving after 24.5 s with the v2 4B
student on CPU (with v3 small, about 12 s: 5.7 s to hear plus 5.8 s to the first motion). The simulated head follows the streamed frames with a median error of 2.3°
(about two frames of lag). Untested on hardware: the robot's own microphone path (`mini.media.get_audio_sample`),
and how loud its motors are in its own mic while it moves.

## Listening while you talk

Responding only after you finish feels like talking to a voicemail. While you hold the mic button, the viewer runs a
small controller on your voice's loudness, 25 times a second (`visualizer/src/Listen.js`, a line-for-line port of
`rmr/listen.py`; `tests/test_listen.py` checks they agree to 1e-9):

- **attentive pose** while you speak: leans in a little, tilts its head (alternating sides each time you start
  again), antennas slightly up; relaxes to neutral 4 s after you stop.
- **nods** at your pauses: 0.3 s of silence after at least 1 s of speech earns a nod, after 3 s a double nod (at most
  one every 1.2 s).
- **antenna perks** when your voice lifts (the fast loudness envelope 8 dB above the slow one, at most every 3 s).

The noise floor is tracked continuously (it drops at once and creeps up slowly), so the thresholds follow the room. No
model and no network: it reacts within a frame. After you let go it keeps listening to the silence (the closing nod)
until the response move arrives. The constants were set by ear on read speech and a few MELD clips, not fitted to
data. A learned alternative for the head is in [listening.md](listening.md).

```bash
python -m rmr.listen talk.wav --video listening.mp4 --json listening.json   # render it, with the speech as soundtrack
```

## Conversation memory and idle behaviour

- **Memory**: the server keeps each session's last two lines (for five minutes) and passes them to the responder as
  "earlier in the conversation", the same format the student was trained on (MELD's previous two lines). The viewer
  and the robot send a session id; sessions are separate, and at most 1,000 are kept.
- **Idle** (`rmr/idle.py`, `/api/idle`): after 10 s of quiet, every 12 to 25 s, a small move (look around, stretch,
  curious tilt, antenna twitch, settle, glance up; drowsy after a minute), written as recipes and generated, so no
  two repeat. In the viewer's hands-free mode and in `rmr.robot` (`--no-idle` to turn it off); speaking cuts an idle
  short at once.

## Licence-clean voice data (no MELD)

MELD is cut from a TV show, so students trained on it inherit that. Student v5 is trained without it:

- **Words**: about 4,200 lines written by the open teacher (`scripts/synth_lines.py`): six feelings, a random topic
  and speaker per batch, styles that fit the feeling (sarcasm only for anger, tiredness for sad / angry / anxious).
  Neutral lines first came out sarcastic or weary ("Beautiful overcast perfect day to feel emotionally drained"),
  and the teacher read 56% of them as sad, so styles are now per feeling.
- **Tone**: every line gets the voice reading of a *real* recording of the same feeling: the voice model run on all
  7,442 CREMA-D clips (`scripts/tone_bank.py`; ODbL, 91 actors). Only the readings are used, not the audio or the
  words. TTS was tried first (`scripts/synth_speech.py`, Zonos, Apache-2.0, blended voices), but its voices read as sad
  whatever the emotion setting (sad 100%, angry 7%, happy 27%), so the tone would have been made up.
- **Tone-only examples**: 800 CREMA-D clips with their flat sentence as the words ("It's eleven o'clock."), so only
  the reading tells the feeling. This is where the student learns what this voice model's readings mean on real
  voices: it hardly ever says "happy" for a happy actor (they read as neutral or surprise), and it hears fear as sad.
- Teacher labels with the hinted relabelling and a per-feeling cap, as in v3 (`scripts/label_respond.py`, which now
  takes a written feeling as the label). 18 of the 91 actors are held out of everything for evaluation.

**Evaluation without MELD** (`scripts/eval_clean.py`): a *tone test* (300 clips from the held-out actors, five
feelings, flat sentences: words alone score chance) and 255 *fresh lines* (another writer seed, none seen in
training, readings from held-out actors). UA = unweighted accuracy of the feeling; physical = the response's
recipe passes the physical check (as on MELD).

| | tone test UA (chance 20%) | fresh lines UA (chance 17%) | MELD test UA | MELD appropriate |
|---|---|---|---|---|
| teacher, words only | 20% | 42% | | |
| teacher (80B), words + tone | 40% | 43% | 48% | 66% |
| v3 4B (MELD-trained) | 32% | 52% | **50%** | **74%** |
| v4 4B (lines only) | 28% | **64%** | 34% | 64% |
| **v5 4B (lines + tone clips)** | **47%** | 63% | 37% / **42%** calibrated | 60% / **72%** calibrated |
| v5 1.7B | 41% | 59% | 40% / 40% calibrated | 69% / 72% calibrated |
| v6 4B (2.5x the tone clips) | 48% | 62% | 40% calibrated | 72% calibrated |
| v7 4B (v5 data, teacher prompt fixed) | 41% | 63% | 40% calibrated | 74% calibrated |
| **v8 4B (v5 data, Kimi-K3 teacher)** | 43% | **65%** | 39% calibrated | 72% calibrated |

- **v5 uses tone.** On the tone test it beats the teacher and every earlier student. A logistic regression on the
  same readings (held-out actors) reaches 51% (54% with all class probabilities), so v5 is close to what the
  readings allow. v4, without the tone-only clips, ignored tone: it read the words.
- v6, with 2.5 times the tone-only clips (1,740), is no better than v5: tone is now limited by what the readings
  carry, not by examples. The next step there is a better tone model (the readings come from a categorical model
  trained on podcasts, plus attributes), not more data. v5 stays the licence-clean default.
- The fresh lines favour v4 / v5 (same writer as their training data); take that column as in-distribution.
- **Calibration** (`rmr.voice.Calibration`, `python -m rmr.server --calibrate`). The readings depend on the
  microphone and room. Mean valence is 0.38 on CREMA-D, 0.43 on meeting talk (AMI, `scripts/calibrate_tone.py`) and
  0.56 on MELD. The voice model says "happy" for 1% of CREMA-D clips, 16% of AMI and 40% of MELD (laugh tracks, loud
  delivery). Uncalibrated, v5 read MELD as happy (24 of 50 neutral clips). Calibration keeps a running mean per
  session and shifts the attributes so that mean sits at the tone bank's level. It also rescales the category
  probabilities by the tone bank's prior over the session's (a prior-shift correction). On MELD (corrected with
  MELD test's own means) v5 goes from 37% to 42% UA and from 60% to 72% appropriate. That is within two points of
  v3, which was trained on MELD itself.

Data: `mszarski/reachy-voice` `synth/v4/` (lines, readings, tone bank), `student/v5`, `student/v5-1.7b`, `student/v8` (default; `gguf/v8`).

### Which teacher? (bake-off, 2026-10-10)

Result first: the same data labelled by Kimi-K3 (student v8) gives responses whose recipes pass the physical check
90% of the time on the fresh lines, against 76% for v5 (Qwen3-Next teacher) and 79% for v7 (Qwen3-Next with the
fixed prompt); reading stays within noise (tone test 43% vs 47%, MELD 39% vs 42%). v8 is the default student.


The teacher answers every training example: it reads the person, writes the response and the recipe. Each of four
open models (Hugging Face Inference Providers) acted as the full responder on the clean tests and on MELD. Reads =
UA of the feeling; OK = the response's recipe passes the physical check. The teacher prompt now names the feeling
shown, not one imagined underneath it (complaints and blame are angry); with Qwen3-Next that took the fresh lines
from 43% to 51% (angry 24% → 60%) and left tone and MELD unchanged.

| teacher | tone test reads / OK | fresh lines reads / OK | MELD reads / OK |
|---|---|---|---|
| Qwen3-Next-80B-A3B (until now) | **40%** / 67% | 51% / 74% | **47.5%** / 66% |
| Kimi-K3 | 39% / 78% | 55% / **90%** | 47% / **72%** |
| GLM-5.3 | 36% / **79%** | **60%** / 90% | 45.5% / 70% |
| DeepSeek-V4-Pro | 29% / 77% | 59% / 89% | 47% / 72% |

The frontier models do not read people better: tone is limited by the voice model's readings, and they lean on the
words, so they call flat sentences neutral. They respond much better, though: 72-90% of their responses pass the
physical check, against 66-74%. The hinted relabelling already fixes the feeling labels, so a stronger teacher
helps where it counts, in the responses and recipes. Kimi-K3 is the new teacher: it gives the best responses on MELD
and the lines, reads tone best of the three, and was the only model to pass every planner probe. GLM-5.3 stays the
judge (`scripts/judge_ratings.py`), so no model grades its own answers.

## Audio-native responder (2026-10-13)

The text responder only ever sees the tone models' one-line reading of the voice, and on the tone test that caps it
at 42%. An open audio LLM hears the voice itself.

**Bake-off** (`scripts/audio_llm.py bakeoff`, zero-shot, "which one word: neutral, happy, sad, angry or anxious?"):
Qwen2-Audio-7B-Instruct (Apache-2.0) reads 78% of the held-out tone test (neutral 92, happy 82, sad 95, angry 100,
anxious 22%); Voxtral-Mini-3B did not run in the job (tokenizer setup) and Phi-4-multimodal needs remote code. On
cloned speech it has never heard (below) the same model reads 45%, so part of the 78% may be CREMA-D having been in its
training data, and part is that cloned voices carry less feeling than actors.

**Training audio** (`scripts/clone_speech.py`): the written lines are voiced by zero-shot cloning (Chatterbox, MIT)
of the very CREMA-D clip each line's tone reading came from (training actors only), so the line is said in that
actor's voice and delivery. On the 3,860 voicings, the tone models agree with the intended feeling about as often as
on the real reference clips for angry, sad, anxious and happy (75 / 66 / 13 / 18% vs 36 / 68 / 4 / 6%) and less for
neutral and surprised (30 / 17% vs 64 / 82%); Whisper's word error rate is 14%, and 212 voicings above 35% are
dropped. The 676 tone-only examples keep their real CREMA-D audio.

**Training** (`scripts/audio_llm.py train`, one A100, 46 min, about $3): the v8 examples and teacher answers (4,238
after dropping garbled voicings), input = audio + Whisper-style transcript + earlier lines, target = the same JSON
answer; LoRA r32 on the language model (80M trainable of 8.5B), the audio encoder frozen; 2 epochs, val loss 1.08 ->
0.62. Weights: `mszarski/reachy-voice` `audio/student/v1/merged`.

| on the same audio | tone test (held-out actors, flat sentences) | cloned test lines (new audio) |
|---|---|---|
| text pipeline: Whisper + tone models + v8-dpo | 42.3% reads / 77.5% physical | 57.8% / 91.4% |
| **audio responder v1** | **90.7%** / **97.5%** | **67.9%** / 88.0% |

On the cloned lines the audio responder is right where the text pipeline is wrong on 48 clips, the reverse on 23
(sign test p = 0.004); every one of its 555 recipes is valid. Per feeling on the lines: neutral 68 vs 40, surprised
66 vs 34, sad 82 vs 75, anxious 58 vs 56, happy 77 vs 80, angry 56 vs 62. The tone-test number may still be helped by
contamination of the base model; the cloned-lines comparison is the clean one.

### Serving it, and v2

- **Serving** (`rmr/audio_responder.py`, `python -m rmr.server --audio-model ...`): Whisper and the tone models still
  run for the transcript, the conversation memory and the mood; the audio responder answers. In bf16 on an A10G the
  first motion comes 4.4-6 s after the person stops. vLLM in FP8 (`deploy/Dockerfile.vllm`, `--vllm`) fits it on an
  L4 next to everything else with the same answers (same feeling on 99/100 tone-test clips and 93/100 cloned lines,
  equal accuracy; `scripts/vllm_audio_job.sh`): first motion 4.4-4.8 s, about twice the text responder's 2.5 s,
  because the model is twice the size.
- **Conversation memory**: v1 leans on earlier lines more than the text responder; three unrelated clips sent as one
  conversation produced a reading about things nobody said. With two unrelated earlier lines added to every cloned
  test line, v1 drops from 67.9% to 64.1%.
- **v2** (same data; 20% of the context-free training examples get one or two unrelated earlier lines with the
  answer unchanged; answers written recipe first, so the motion starts about 35 tokens sooner):

| | tone test | cloned lines | cloned lines + unrelated earlier lines |
|---|---|---|---|
| v1 | 90.7% / 97.5% physical | 67.9% / 88.0% | 64.1% / 90.3% |
| **v2** | **91.0%** / 97.5% | **68.3%** / 88.0% | **67.9%** / 89.1% |

v2 (`audio/student/v2`) is served on the live Space (L4, vLLM FP8).

### Reacting sooner (2026-10-13)

- **Instant reaction** (`rmr/react.py`): the audio responder writes the feeling first, about half a second into its
  answer; `AudioStudent.stages` announces it and the server sends a short generated reaction (`react` stage: ears
  and head toward the feeling) that the viewer and the robot play at once, then glide into the full response. On
  the live Space (L4, vLLM FP8, v2), with the server's clock: reaction at 0.6-0.9 s, full response motion at
  3.3-4.1 s (first request after waking ~2 s / ~5.4 s).
- **End of turn** (hands-free and the robot): 0.7 s of silence instead of 0.9 s.
- So from the end of speech, Reachy moves after about 1.3-1.6 s instead of 4-5 s.
- **Faster transcription** (`scripts/asr_bench.py`, on an L4, 300 held-out CREMA-D clips + 255 cloned lines with known
  words): Whisper-small (until now) 8.4% / 14.8% WER, 0.23 s per clip (0.46 s over 5 s); Whisper-large-v3-turbo
  (MIT, fp16) 7.3% / 14.1%, 0.14 s (0.23 s); Voxtral-Mini-4B-Realtime (Apache-2.0, a streaming transcriber, run
  offline here) 8.9% / 15.4%, 2.85 s. Streaming would finish ~0.5 s after the person stops (its default delay), which
  is slower than Whisper-turbo transcribing the whole turn, and it is no more accurate on this speech; Whisper-turbo
  is now the default on a GPU (`rmr.voice.ASR_GPU`).
- **Smaller model, negative result** (Voxtral-Mini-3B, Apache-2.0, ~2.5x fewer parameters): zero-shot it hardly
  hears tone (25% on the tone test, chance 20%; 48% on cloned lines, where Qwen2-Audio gets 45%). Fine-tuned on the
  same data as v2, with LoRA on the audio encoder too (2 h 46 min on an L4, val loss 0.60 vs 0.64), it reaches 38%
  on the tone test (v2: 91%, the text pipeline: 42%) and 61% on cloned lines (v2: 68%); every recipe is valid. It
  reads the words, but its encoder does not seem to carry the emotional cues Qwen2-Audio's was pre-trained on, so
  the speed is not worth it: the Space stays on Qwen2-Audio v2. Weights: `audio/student/voxtral-v1`.

### v3: without the transcript (2026-10-14)

v3 is v2 trained without the transcript in its input (`build --no-transcript`), so the server could start it the
moment the recording arrives and run Whisper alongside (`--audio-no-transcript`, `Engine._respond_audio_parallel`),
saving Whisper's 0.3-1.3 s. Same data, order and distractor context as v2; 46.5 min on an A100.

| | tone test | cloned lines | cloned lines + unrelated earlier lines |
|---|---|---|---|
| v2 (transcript) | 91.0% / 97.5% physical | **68.3%** / 88.0% | **67.9%** / 89.1% |
| v3 (no transcript) | 90.7% / 97.1% | 62.8% / 86.9% | 63.0% / 86.9% |

Tone reading is unchanged, but without the transcript it reads the words worse: on the cloned lines v2 is right
where v3 is wrong on 23 clips, the reverse on 10 (sign test p = 0.035). Since Reachy already reacts within about a
second (instant reactions), the live Space stays on v2; v3 (`audio/student/v3`) and the parallel serving path stay
available.

## Human ratings

`deploy/rating_page.html` shows a clip someone said (transcript, two earlier lines, how their voice sounded) and k of
Reachy's answers as robot videos, with Reachy's reading under each. Raters mark the best and the worst
(best-worst scaling; with two answers, the better one). Two pools:

- **test items** (the held-out tone test and fresh lines of `scripts/eval_clean.py`, never trained on; 42 items,
  seven per feeling): one answer from each of four models (student v5, v5 1.7B, the MELD-trained v3, the 80B teacher).
  Each gets a human score: (times best - times worst) / times shown.
- **training lines** (synthetic, from v5's training set): four sampled answers of student v5. A best-worst judgement
  orders five of the six pairs, so each becomes five DPO pairs (`scripts/dpo_from_ratings.py`), where an a/b pick
  gives one.

The page was rebuilt on these licence-clean items before any votes came in. The first version used MELD clips.

`scripts/rating_agreement.py` then asks whether the automatic checks agree with people: when exactly one of the two
ends passes the physical check (or reads the feeling as labelled), how often is it the one people preferred?
If the checks agree, they can steer future experiments without asking anyone; if not, they need fixing first.

### First ratings (2026-10-11, one rater, 82 items)

| model, 42 test items | best | worst | score (best - worst) / shown |
|---|---|---|---|
| v3 (MELD-trained) | 13 | 11 | +0.05 |
| v5 | 7 | 7 | 0.00 |
| v5 1.7B | 5 | 6 | -0.02 |
| teacher (Qwen3-Next 80B) | 12 | 13 | -0.02 |

13 of 82 items were "all about the same". With 42 items the noise is about +-0.15, so the four models are a tie. Split
by item type (about 20 each), v3 leads on the real-voice tone items (+0.31) and v5 on the written lines (+0.10).

- The automatic judge (GLM-5.3, `scripts/judge_ratings.py`) agrees at chance: same best 25% (chance 25%), pairs
  ordered the same way 46% (chance 50%). It cannot stand in for people.
- The physical check favours the human's pick 59% of the time (90% interval 39-76%), reading the feeling as labelled
  44% (29-60%): neither predicts the preference yet (`scripts/rating_agreement.py`).
- No single motion feature separates the picked answer from the rejected one: weak hints only (the picked one moves
  its height less 62% of the time, is shorter, droops its ears less). The choice follows how well the response
  fits the moment, which a descriptor or a judge that cannot see the video misses.
- Judges that watch the videos do no better (`scripts/vlm_judge.py`: a frame strip per answer, 8 frames each): Kimi-K3
  25% same best, pairs ordered alike 49%; Qwen3.5-397B 24%, 49%. The two agree with each other 48% on the best (chance
  25%): the models share a consistent idea of a good response that is not this rater's.
- Denser input does not fix it (`vlm_judge.py --dense`: frames every 0.25 s, or every 0.125 / 0.083 s cropped to the
  head, plus motion traces regenerated from the exact motion): Kimi-K3 49-51% of pairs ordered alike, Qwen3.5-397B
  47-59%. The one result above chance (Qwen, 8 frames/s, 59%) fell to 51% when repeated with the answers in another
  order, and Qwen picks the same best as itself only 54% of the time across the two orders. No automated judge tried
  so far can stand in for the rater; their ratings are the only reliable signal of fit to the feeling.
- The 32 rated training items give 160 DPO pairs (`scripts/dpo_from_ratings.py pairs`, best-worst = 5 pairs each).

### Second round (2026-10-12): preference tuning, rater consistency

Student v5 was DPO-tuned on the 160 pairs from the first round (`scripts/dpo_from_ratings.py train`, LoRA r16, 3
epochs, lr 1e-5; `student/v5-dpo`); the automatic metrics are unchanged (tone test 45% vs 47%, lines 63% vs 63%,
MELD calibrated 43% / 72% vs 42% / 72%), and 167 of 255 recipes on the lines changed. The rating page then showed
v5 against v5-dpo, two answers per item, on 39 held-out items not rated before whose two answers clearly differ
(`rating_set.py --min-diff 0.4`), plus 10 of them again (`--repeats 10`).

- The tuned student won 21 of 38 first showings (55%; one-sided p = 0.31). By feeling it led on surprised (5-2) and
  sad (3-1) and trailed on happy and anxious (3-4 each). A lean, not evidence: confirming a 55% preference takes
  about 150 comparisons. v5-dpo stays a candidate, not the default.
- The rater gave the same verdict on 7 of 10 repeats (chance 5). Preferences between similar responses are real but
  noisy, which caps any judge's possible agreement well below 100%; the automated judges sat at chance.
- The same 160 pairs then tuned v8 (`student/v8-dpo`, the default since): every automatic score holds (tone test
  42% vs 43%, lines 65% / responses OK 90% vs 65% / 90%, MELD calibrated 39% / 72% vs 39% / 72%) and 158 of 255
  recipes change, in the direction the rater preferred on v5. The pairs were sampled from v5, so this is
  off-policy; a round of v8 against v8-dpo would confirm it.

### Multimodal DPO and licence-clean conversational speech (2026-12-01)

`v2` reached 91.0% on stage-acted CREMA-D (`eval_tone`) and 68.3% on cloned test lines, but only **46.4%** (and **69.4%**
physical fit; `sad` 18%) on 329 held-out multi-turn human dialogue turns from **DailyTalk** (CC BY-SA 4.0,
`conversation_id % 5 == 0` strictly held out, `scripts/conv_audio.py`). Two additions tested:

1. **Multimodal DPO on `Qwen2-Audio` (`audio/student/v2-dpo`, job `6b0e04266c5d61fff1925ea8`, A100, 20 min, \$0.83):**
   adapter-toggled single-GPU DPO (`scripts/audio_llm.py dpo`, LoRA r16, 3 epochs, lr 1e-5, $\beta=0.1$) on the
   voiced subset of the 160 human preference pairs. Preference accuracy rose 50% → 90% (loss 0.695 → 0.493); automatic
   scores held steady while **129 of 255** recipes on cloned lines shifted toward the preferred style.
2. **Real human conversational training data (`scripts/conv_audio.py` + `scripts/label_respond.py`, Kimi-K3):**
   1,679 DailyTalk (`conversation_id % 5 != 0`, CC BY-SA 4.0) + 394 spontaneous AMI headset turns (`ihm/train-*`,
   CC BY 4.0), heard with Whisper-large-v3-turbo + calibrated fp16 WavLM (`job 6b0e057854072e8b7173bec3`, A10G, \$0.19)
   and distilled with Kimi-K3 (`sft/conv_v1`: 1,508 train, 80 val, 97–100% physical pass), plus 65 unhinted
   conversational `anxious` turns (`sft/conv_anx`, `job 6b0f344d6c5d61fff193fbb9`, \$0.06).
   - `v4` (`job 6b0e0c626c5d61fff1926c0c`, trained on the 1,508 conversational turns alone due to a repeated-flag
     overwrite fixed in `e009811`) jumped held-out real dialogue to 58.5% / 83.5% physical while losing CREMA-D `anxious`.
   - **`v5` / `v5-dpo`** (`job 6b0f2c0c54072e8b71756de8`, A100): combined 4,238 `v8` + 1,508 conversational = **5,746**
     examples (2,184 real human recordings), followed by multimodal DPO.
   - **`v6` / `v6-dpo`** (`job 6b0f36c76c5d61fff194015f`, A100): 5,807 examples (+ `sft/conv_anx`), matching prompts to
     live Whisper transcripts (`--prefer-whisper`), 15% training transcript dropout (`--transcript-dropout 0.15`), and
     differential-LR LoRA on the top 6 `audio_tower` layers (`--encoder-top-layers 6 --encoder-lr 2e-5`).

| responder | tone test (300 CREMA-D): UA / phys | cloned lines (255): UA / phys | + distractor context: UA / phys | held-out DailyTalk dialogue (329): UA / phys |
|---|---|---|---|---|
| `v2` (previous live) | 91.0% / 97.5% | 68.3% / 88.0% | **67.9%** / **89.1%** | 46.4% / 69.4% (`sad` 18%, `ang` 50%) |
| `v2-dpo` | 91.0% / 97.5% | 68.2% / 88.0% | 67.3% / 88.6% | 46.6% / 69.4% |
| `v4-dpo` *(conv-only diagnostic)* | 77.0% / 97.5% | 48.9% / 87.4% | 43.4% / 85.7% | 58.5% / **83.5%** |
| `v5` | 91.0% / **97.9%** | 69.4% / 89.1% | 66.6% / **89.1%** | **61.0%** / 78.8% |
| **`v5-dpo` (live)** | **91.3%** / **97.9%** | 69.3% / 88.0% | 66.2% / **89.1%** | 60.8% / 78.8% (`sad` 59%, `ang` 72%, `hap` 76%) |
| **`v6-dpo`** | 89.7% / 97.1% | **70.0%** / **89.7%** | 66.2% / **89.1%** | 60.9% / 77.6% (`60.1%` w/ Whisper; `sur` 85%, cloned `neu` 78%) |

Paired sign tests against `v2` on the 329 held-out human dialogue turns: **`v5-dpo` wins 54–4 ($p = 3.2 \times 10^{-12}$)**
and **`v6-dpo` wins 54–3 ($p = 4.3 \times 10^{-13}$)**. `v5-dpo` (`mszarski/reachy-voice:audio/student/v5-dpo`) is now
served on the live Space because it strictly improves or matches `v2` across tone (**91.3% vs 91.0%**), cloned lines
(**69.3% vs 68.3%**), and real dialogue (**60.8% vs 46.4%**), while `v6-dpo`'s adapter is kept for side-by-side human
rating (highest cloned-lines score at **70.0% / 89.7% physical**).

## Caveats

These models read expressed emotion, not what someone feels, and they vary across speakers, accents and cultures.
Audio is processed per request and not stored. The EU AI Act prohibits emotion recognition in workplaces and
schools (since February 2025); a home companion is outside that, but deployment context matters.
