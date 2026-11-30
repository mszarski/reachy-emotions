import { feasible, headJoints } from './StewartIK.js';
import { SpeakerFeatures } from './ListenModel.js';

/**
 * Listening behaviour, live from the microphone: lean in, nod at pauses, perk the antennas when the voice lifts.
 * A line-for-line port of rmr/listen.py (keep the constants and the order of the update steps identical).
 *
 *   const lis = new Listener();  lis.step(dbfs) -> {head_pose, head_joints, antennas_position} once per 1/25 s
 */
export const FPS = 25;
const FLOOR_RISE = 0.004, VOICE_DB = 9.0, MIN_DB = -55.0, HANGOVER = 0.2, PAUSE = 0.3, MIN_TALK = 1.0;
const END_OF_TURN = 0.7, MIN_TURN = 0.6;
const DOUBLE_TALK = 3.0, REFRACTORY = 1.2, PERK_GAP = 3.0, ENGAGED = 4.0, FAST = 0.5, SLOW = 0.05, RISE_DB = 8.0;
const NOD_DEG = 7.0, NOD_S = 0.55, NOD_Z = -2.0;
const PERK_EARS = 25.0, PERK_ATTACK = 0.12, PERK_DECAY = 0.8, PERK_PITCH = -3.0, PERK_Z = 3.0;
const ATTENTIVE = { ears: 6.0, pitch: -2.0, roll: 6.0, z: 5.0 };
const IDLE = { ears: 15.0, pitch: 0.0, roll: 0.0, z: 3.0 };
const POSE_TAU = 0.6, BREATH_MM = 1.2, BREATH_S = 4.0;

/** The listening style (rmr.listen.STYLE): what a person tunes by comparing listeners side by side. */
// the owner's rated favourite (style "x06"; rmr.listen.STYLE, the same values)
export const STYLE = { nod_deg: 8.9, pause: 0.46, min_talk: 1.7, double_talk: 99.0, lean: 1.32, perk: 0.39,
    sway_deg: 0.56, glances: 1.94, ears_off: 0.0, pitch_off: 0.0 };

/** rmr.listen.mood_style: bias a style with Reachy's mood (valence, arousal in -1..1). */
export function moodStyle(mood, base = null) {
    const b = { ...STYLE, ...(base || {}) }, v = +(mood?.valence ?? 0), a = +(mood?.arousal ?? 0);
    return { ...b, nod_deg: b.nod_deg * (1 + 0.25 * a), sway_deg: Math.max(0, b.sway_deg * (1 + 0.6 * a)),
             lean: b.lean * (1 + 0.3 * a), ears_off: b.ears_off - 12.0 * v, pitch_off: b.pitch_off - 3.0 * v };
}
const GLANCE_DEG = 8.0, GLANCE_S = 1.2;
const SWAY_HZ = [[0.11, 0.23, 0.41], [0.07, 0.17, 0.31], [0.13, 0.19, 0.37]];   // pitch, yaw, roll

/** mulberry32, the same 32-bit arithmetic as rmr.listen._rng. */
function rng(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6D2B79F5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
const ease = (u) => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);

const bump = (u) => (u <= 0 || u >= 1) ? 0 : Math.sin(Math.PI * u ** 0.7) ** 2;
const rad = (d) => d * Math.PI / 180;

/** Head pose (4x4, nested) from z (m) and roll, pitch, yaw (rad): R = Rz(yaw) Ry(pitch) Rx(roll), as rmr.motion.rpy_to_mat. */
export function pose(z, roll, pitch, yaw = 0) {
    const cr = Math.cos(roll), sr = Math.sin(roll), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, 0],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, 0],
        [-sp, cp * sr, cp * cr, z], [0, 0, 0, 1]];
}

export class Listener {
    /** head: optional LearnedHead (ListenModel.js); it then drives pitch, yaw and roll in place of the rule nods.
     *  style: overrides of STYLE; seed: for the sway phases and the glances. */
    constructor(side = 1.0, head = null, style = null, seed = 1) {
        this.head = head; this.feats = head ? new SpeakerFeatures() : null; this.lastPose = null;
        this.style = { ...STYLE, ...(style || {}) }; this.rng = rng(seed);
        this.phase = [0, 1, 2].map(() => [0, 1, 2].map(() => 2 * Math.PI * this.rng()));
        this.glance = null;
        this.dt = 1 / FPS; this.t = 0; this.floor = null; this.fast = this.slow = null;
        this.sinceVoice = 1e9; this.talk = 0; this.lastNod = this.lastPerk = -1e9;
        this.nods = []; this.perkT = -1e9; this.side = side; this.engaged = 0; this.events = [];
        this.turnTalk = 0; this.turnStart = null; this.turnEnd = null;   // turnEnd: [start, end] on the ending frame
    }

    /** One frame: the speaker's loudness in dBFS -> viewer joint state. */
    step(db) {
        const t = this.t, dt = this.dt;
        if (this.floor === null || db < this.floor) this.floor = db;
        else this.floor += FLOOR_RISE * (db - this.floor);
        const voiced = db > this.floor + VOICE_DB && db > MIN_DB;
        if (voiced) {
            if (this.sinceVoice > ENGAGED) this.side = -this.side;
            this.sinceVoice = 0;
            this.fast = this.fast === null ? db : this.fast + FAST * (db - this.fast);
            this.slow = this.slow === null ? db : this.slow + SLOW * (db - this.slow);
        } else this.sinceVoice += dt;
        const speaking = this.sinceVoice < HANGOVER;
        if (speaking) {
            this.talk += dt; this.turnTalk += dt;
            if (this.turnStart === null) this.turnStart = t;
        }
        this.turnEnd = null;
        if (this.turnStart !== null && this.sinceVoice >= END_OF_TURN) {
            if (this.turnTalk >= MIN_TURN) { this.turnEnd = [this.turnStart, t]; this.events.push([t, 'turn']); }
            this.turnStart = null; this.turnTalk = 0;
        }

        const st = this.style;
        if (st.nod_deg > 0 && !speaking && this.sinceVoice >= st.pause && this.talk >= st.min_talk && t - this.lastNod >= REFRACTORY) {
            const double = this.talk >= st.double_talk;
            this.nods.push([t, 1.0, NOD_S]);
            if (double) this.nods.push([t + NOD_S * 0.9, 0.6, NOD_S * 0.8]);
            if (!this.head) this.events.push([t, double ? 'nod2' : 'nod']);
            this.lastNod = t; this.talk = 0;
        }
        if (st.perk > 0 && voiced && this.fast !== null && this.fast - this.slow > RISE_DB && t - this.lastPerk >= PERK_GAP) {
            this.perkT = this.lastPerk = t;
            this.events.push([t, 'perk']);
        }

        if (this.events.length > 500) this.events.splice(0, this.events.length - 500);
        const target = this.sinceVoice < ENGAGED ? 1 : 0;
        this.engaged += (target - this.engaged) * (1 - Math.exp(-dt / POSE_TAU));
        const p = {};
        for (const k in IDLE) p[k] = IDLE[k] + st.lean * this.engaged * (ATTENTIVE[k] - IDLE[k]);
        p.ears += st.ears_off || 0; p.pitch += st.pitch_off || 0;
        p.roll *= this.side;

        const nod = this.nods.reduce((s, [s0, a, d]) => s + a * bump((t - s0) / d), 0);
        this.nods = this.nods.filter((n) => t - n[0] < n[2]);
        const u = t - this.perkT;
        const perk = st.perk * (u < 0 ? 0 : (u < PERK_ATTACK ? u / PERK_ATTACK : Math.exp(-(u - PERK_ATTACK) / PERK_DECAY)));

        const ears = p.ears - PERK_EARS * perk;
        const sway = [0, 1, 2].map((a) => st.sway_deg * this.engaged *
            SWAY_HZ[a].reduce((s, f, i) => s + Math.sin(2 * Math.PI * f * t + this.phase[a][i]), 0) / 3);
        let g = 0;
        if (this.glance === null && st.glances > 0 && this.engaged > 0.5) {
            if (this.rng() < st.glances / 60 / FPS) {
                const dir = this.rng() < 0.5 ? 1 : -1;
                this.glance = [t, dir * GLANCE_DEG * (0.6 + 0.4 * this.rng())];
            }
        }
        if (this.glance !== null) {
            const v = t - this.glance[0];
            g = this.glance[1] * (ease(v / 0.25) - ease((v - GLANCE_S + 0.35) / 0.35));
            if (v >= GLANCE_S) this.glance = null;
        }
        p.pitch += sway[0]; p.roll += sway[2];
        let yaw = sway[1] + g, n = nod;
        if (this.head) {
            const [hp, hy, hr] = this.head.step(this.feats.step(db, speaking));
            n = 0; yaw += hy; p.pitch += hp; p.roll += hr;
        }
        const pitch = p.pitch + st.nod_deg * n + PERK_PITCH * perk;
        const z = p.z + NOD_Z * n + PERK_Z * perk + BREATH_MM * Math.sin(2 * Math.PI * t / BREATH_S);
        this.t += dt;
        const head = pose(z / 1000, rad(p.roll), rad(pitch), rad(yaw));
        const joints = headJoints(head, 0);
        if (feasible(joints) || !this.lastPose) this.lastPose = { head_pose: head.flat(), head_joints: joints };
        return { ...this.lastPose, antennas_position: [-rad(ears), rad(ears)] };    // an infeasible pose holds the last good one
    }
}

/** Mean-square of a block of samples -> dBFS (rmr.listen.loudness). */
export const dbfs = (ms) => 10 * Math.log10(ms + 1e-10);

/** Anti-aliased resampling to 16 kHz mono (Hann-windowed sinc low-pass at 7.2 kHz when downsampling). */
export function downsample16k(x, rate) {
    if (!x.length || Math.abs(rate - 16000) < 1) return x;
    const step = rate / 16000, m = Math.floor(x.length / step), out = new Float32Array(m);
    if (step < 1) {
        for (let i = 0; i < m; i++) {
            const p = i * step, j = Math.floor(p), f = p - j;
            out[i] = (1 - f) * x[j] + f * x[Math.min(x.length - 1, j + 1)];
        }
        return out;
    }
    const fc = 0.45 / step, R = Math.ceil(3 * step), twoPiFc = 2 * Math.PI * fc;
    for (let i = 0; i < m; i++) {
        const c = i * step, k0 = Math.max(0, Math.ceil(c - R)), k1 = Math.min(x.length - 1, Math.floor(c + R));
        let acc = 0, wsum = 0;
        for (let k = k0; k <= k1; k++) {
            const u = k - c, a = twoPiFc * u;
            const sinc = Math.abs(a) < 1e-7 ? 1 : Math.sin(a) / a;
            const w = sinc * 0.5 * (1 + Math.cos(Math.PI * u / (R + 1)));
            acc += w * x[k]; wsum += w;
        }
        out[i] = wsum > 0 ? acc / wsum : 0;
    }
    return out;
}
