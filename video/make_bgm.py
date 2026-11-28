#!/usr/bin/env python
"""Lumina-Engine 宣传片配乐（56 s，96 BPM，D 小调 → F 大调）。

做法沿用 D:\\Lumina-Artist\\.promo\\make_bgm.py 的合成器原语（felt piano / 失谐 pad /
sub bass / soft pulse / riser+impact / 卷积混响），只是把编曲改成这部片子的结构：
  hook(0–6 s) → engine(6–13) → ui(13–22) → rag(22–30) → settings/train(30–40) → proof(40–47) → end(47–56)

全部本地合成，无外部音频依赖；输出 48 kHz / 24 bit WAV。
"""
import os

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

SR = 48000
DUR = 56.0
N = int(SR * DUR)
rng = np.random.default_rng(11)

BAR = 2.5            # 96 BPM, 4/4
BEAT = BAR / 4.0
EIGHTH = BEAT / 2.0


def midi(n):
    return 440.0 * 2.0 ** ((n - 69) / 12.0)


def adsr(n, a=0.01, d=0.2, s=0.7, r=0.4):
    a = max(1, int(a * SR)); d = max(1, int(d * SR)); r = max(1, int(r * SR))
    env = np.ones(n, dtype=np.float32)
    if a < n:
        env[:a] = np.linspace(0, 1, a, dtype=np.float32) ** 0.7
    d_end = min(n, a + d)
    if d_end > a:
        env[a:d_end] = np.linspace(1, s, d_end - a, dtype=np.float32)
    if d_end < n:
        env[d_end:] = s
    if r < n:
        env[-r:] *= np.linspace(1, 0, r, dtype=np.float32) ** 1.5
    return env


def lowpass(x, cutoff, order=2):
    cutoff = min(cutoff, SR * 0.45)
    sos = butter(order, cutoff / (SR / 2), btype="low", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def highpass(x, cutoff, order=2):
    sos = butter(order, cutoff / (SR / 2), btype="high", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def bandpass(x, lo, hi, order=2):
    sos = butter(order, [lo / (SR / 2), min(hi, SR * 0.45) / (SR / 2)], btype="band", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def saw_additive(freq, n, voices=3, detune=0.0035, phase=None):
    t = np.arange(n, dtype=np.float32) / SR
    out = np.zeros((2, n), dtype=np.float32)
    for v in range(voices):
        det = 1.0 + (v - (voices - 1) / 2) * detune
        f = freq * det
        sig = np.zeros(n, dtype=np.float32)
        max_h = int(min(14, (SR / 2) / max(f, 20)))
        for h in range(1, max_h + 1):
            sig += (1.0 / h) * np.sin(2 * np.pi * f * h * t + (phase or 0) + v * 0.4)
        pan = 0.5 + 0.42 * (v - (voices - 1) / 2) / max(1, (voices - 1) / 2)
        out[0] += sig * (1 - pan)
        out[1] += sig * pan
    return out / max(1, voices)


def note_piano(freq, dur, vel=0.5, bright=0.55):
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros(n, dtype=np.float32)
    for mult, amp, decay in [(1.0, 1.0, 1.7), (2.0, 0.42, 2.6), (3.01, 0.2, 3.6), (4.02, 0.11, 5.0),
                             (5.03, 0.06, 6.5), (6.05, 0.035, 8.0), (8.1, 0.018, 10.0)]:
        sig += amp * np.sin(2 * np.pi * freq * mult * t) * np.exp(-t * decay)
    sig *= np.exp(-t * 0.9) * (1 - np.exp(-t * 240.0))
    hn = rng.normal(0, 1, n).astype(np.float32) * np.exp(-t * 90.0) * 0.035
    sig += lowpass(hn, 3800)
    sig = lowpass(sig, 2200 + 2600 * bright)
    sig *= (vel ** 1.6) * 0.42
    return sig


def note_bass(freq, dur, vel=1.0):
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    env = adsr(n, 0.015, 0.25, 0.75, 0.35)
    sig = np.sin(2 * np.pi * freq * t) + 0.22 * np.sin(2 * np.pi * freq * 2 * t + 0.3)
    sig += 0.06 * np.sin(2 * np.pi * freq * 3 * t)
    sig = np.tanh(sig * 1.15) * env * vel
    return sig.astype(np.float32)


def note_string(freq, dur, vel=0.5):
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    vib = 1 + 0.0022 * np.sin(2 * np.pi * 4.7 * t + rng.uniform(0, 6))
    sig = np.zeros(n, dtype=np.float32)
    for h in range(1, 7):
        sig += (1.0 / h ** 1.2) * np.sin(2 * np.pi * freq * h * t * vib + h * 0.2)
    sig = lowpass(sig, 2600)
    env = adsr(n, 1.1, 0.5, 0.8, 1.2)
    return (sig * env * vel * 0.11).astype(np.float32)


def add(bus, sig, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N or i < 0:
        return
    if bus.ndim == 1:
        if sig.ndim == 2:
            sig = (sig[0] + sig[1]) * 0.5
        m = min(len(sig), N - i)
        if m > 0:
            bus[i:i + m] += sig[:m] * gain
        return
    if sig.ndim == 1:
        sig = np.stack([sig * (1 - max(0, pan)), sig * (1 + min(0, pan))])
    m = min(sig.shape[1], N - i)
    if m <= 0:
        return
    bus[0, i:i + m] += sig[0, :m] * gain
    bus[1, i:i + m] += sig[1, :m] * gain


def kick(vel=0.8):
    n = int(0.42 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = 58 * np.exp(-t * 16) + 36
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7.5)
    click = rng.normal(0, 1, n).astype(np.float32) * np.exp(-t * 260) * 0.12
    return np.tanh((sig + click) * 1.4) * vel * 0.55


def hat(vel=0.4):
    n = int(0.06 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = highpass(rng.normal(0, 1, n).astype(np.float32), 7000) * np.exp(-t * 90)
    return sig * vel * 0.22


def clap(vel=0.4):
    n = int(0.22 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = bandpass(rng.normal(0, 1, n).astype(np.float32), 900, 3200) * np.exp(-t * 24)
    for d in (0.0, 0.011, 0.023):
        sig += bandpass(rng.normal(0, 1, n).astype(np.float32), 900, 3200) * \
               np.exp(-np.maximum(0, t - d) * 55) * (t >= d) * 0.5
    return sig * vel * 0.25


def impact(vel=1.0):
    n = int(1.7 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    f = 55 * np.exp(-t * 2.2) + 28
    low = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
    burst = highpass(rng.normal(0, 1, n).astype(np.float32), 200) * np.exp(-t * 7.0) * 0.18
    sig = highpass(low, 30)
    return np.tanh((sig + burst) * 1.2) * vel * 0.42


def riser(dur=1.6, vel=0.5):
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.normal(0, 1, n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    seg = 8
    for i in range(seg):
        a = i * n // seg
        b = (i + 1) * n // seg
        c = 300 * (2 ** (i / 2.0))
        out[a:b] = bandpass(noise[a:b], c, min(c * 3.2, 18000)) * (i / seg) ** 1.5
    sweep = np.sin(2 * np.pi * np.cumsum(180 * 2 ** (t * 3.0)) / SR) * 0.15
    env = np.linspace(0, 1, n, dtype=np.float32) ** 2.2
    return (out + sweep) * env * vel * 0.35


# ---------------------------------------------------------------- 编曲 ------
Dm9 = [50, 57, 60, 64]
Bmaj7 = [46, 53, 57, 62]
Fmaj9 = [41, 48, 55, 60, 64]
Cadd9 = [48, 55, 62, 64]
Gm9 = [43, 50, 58, 69]
Asus = [45, 52, 55, 62]

# 22 小节：每小节 2.5 s → 55 s
PLAN = [
    (Dm9, 38, "hook"), (Dm9, 38, "hook"),                 # 0-5s   开场：独白式
    (Bmaj7, 34, "engine"), (Fmaj9, 29, "engine"),         # 5-10s  引擎点亮
    (Cadd9, 36, "engine"),                                # 10-12.5
    (Fmaj9, 29, "ui"), (Cadd9, 36, "ui"), (Dm9, 38, "ui"),      # 12.5-20  WebUI
    (Bmaj7, 34, "rag"), (Fmaj9, 29, "rag"), (Cadd9, 36, "rag"), # 20-27.5  检索
    (Gm9, 31, "train"), (Dm9, 38, "train"),               # 27.5-32.5 训练
    (Fmaj9, 29, "proof"), (Cadd9, 36, "proof"), (Asus, 33, "proof"),  # 32.5-40
    (Bmaj7, 34, "payoff"), (Fmaj9, 29, "payoff"),         # 40-45     数字
    (Cadd9, 36, "end"), (Fmaj9, 29, "end"), (Fmaj9, 29, "end"),   # 45-55     结尾
]
bars = PLAN

cut = {"hook": 760, "engine": 1350, "ui": 1700, "rag": 1950,
       "train": 1000, "proof": 2400, "payoff": 2850, "end": 1500}
section_gain = {"hook": 0.5, "engine": 0.8, "ui": 0.9, "rag": 0.95,
                "train": 0.66, "proof": 1.06, "payoff": 1.15, "end": 0.7}
drum_gain = {"hook": 0.0, "engine": 0.5, "ui": 0.9, "rag": 0.95,
             "train": 0.45, "proof": 1.05, "payoff": 1.1, "end": 0.0}

pad_bus = np.zeros((2, N), dtype=np.float32)
piano_bus = np.zeros((2, N), dtype=np.float32)
string_bus = np.zeros((2, N), dtype=np.float32)
bass = np.zeros(N, dtype=np.float32)
drums = np.zeros((2, N), dtype=np.float32)
fx = np.zeros((2, N), dtype=np.float32)

# pads
for b, (ch, root, tone) in enumerate(bars):
    start = b * BAR
    n = int((BAR + 2.2) * SR)
    t = np.arange(n, dtype=np.float32) / SR
    sig = np.zeros((2, n), dtype=np.float32)
    for i, note in enumerate(ch):
        sig += saw_additive(midi(note), n, voices=3, detune=0.0028, phase=i * 0.7) * (0.6 / (1 + 0.18 * i))
    sig *= adsr(n, 1.1, 0.4, 0.85, 1.7)
    sig = np.stack([lowpass(sig[0], cut[tone], 2), lowpass(sig[1], cut[tone], 2)])
    sig = np.stack([highpass(sig[0], 120), highpass(sig[1], 120)])
    sig *= 1 + 0.10 * np.sin(2 * np.pi * 0.07 * t)
    add(pad_bus, sig, start - 0.25, gain=0.30 * section_gain[tone])

# piano：hook 只有两粒音，engine 起琶音，end 收
arp = [0, 2, 4, 2, 1, 3, 4, 3]
for b, (ch, root, tone) in enumerate(bars):
    start = b * BAR
    if tone == "hook":
        events = [(0.0, 0, 0.30, 3.2)] if b == 0 else [(0.0, 2, 0.24, 2.8), (1.25, 1, 0.18, 2.4)]
    elif tone == "end":
        events = [(0.0, 0, 0.32, 4.2)] if b in (19, 21) else [(0.0, 2, 0.22, 3.4)]
    elif tone == "train":
        events = [(0.0, 0, 0.24, 3.0), (1.25, 3, 0.18, 2.2)]
    elif tone == "proof":
        events = [(0.0, 0, 0.34, 3.4), (0.625, 2, 0.26, 2.8), (1.25, 4, 0.22, 2.6), (1.875, 3, 0.18, 2.2)]
    else:
        events = [(i * EIGHTH, idx % len(ch), 0.19 + (0.05 if i % 2 else 0.0), 2.2)
                  for i, idx in enumerate(arp)]
    for off, idx, vel, dur in events:
        note = ch[idx % len(ch)] + 12
        add(piano_bus, note_piano(midi(note), dur, vel, bright=0.62),
            start + off, gain=1.12 * section_gain[tone], pan=0.12)

# bass
for b, (ch, root, tone) in enumerate(bars):
    start = b * BAR
    if tone == "hook":
        add(bass, note_bass(midi(root), 2.4, 0.85), start, gain=0.32)
    elif tone in ("train", "end"):
        add(bass, note_bass(midi(root), 2.3, 0.7), start, gain=0.28)
    else:
        for k in range(4):
            add(bass, note_bass(midi(root), 0.55, 0.9 if k % 2 == 0 else 0.6),
                start + k * BEAT, gain=0.29)

# strings：ui 段与 payoff 段加宽
for (b, off, note) in [(6, 0, 72), (6, 1.25, 76), (8, 0, 69), (8, 1.25, 72),
                       (16, 0, 72), (16, 1.25, 76), (17, 0, 79), (17, 1.25, 74),
                       (19, 0, 77), (20, 0, 72)]:
    add(string_bus, note_string(midi(note), 2.8, 0.55), b * BAR + off, gain=1.0, pan=-0.2)

# drums
for b, (ch, root, tone) in enumerate(bars):
    g = drum_gain[tone]
    if g <= 0:
        continue
    start = b * BAR
    if tone == "train":
        add(drums, kick(0.85), start, gain=0.5 * g)
        add(drums, kick(0.7), start + 1.25, gain=0.45 * g)
    else:
        for k in (0, 0.625, 1.25, 1.875):
            add(drums, kick(0.9 if k < 1 else 0.72), start + k * BEAT * 2, gain=0.52 * g)
        for k in range(8):
            if k % 2 == 1:
                add(drums, hat(0.5), start + k * EIGHTH, gain=1.3 * g, pan=0.25)
        if b % 2 == 1:
            add(drums, clap(0.5), start + 1.25, gain=0.75 * g, pan=-0.1)

# impacts / risers：引擎点亮(5s)、WebUI 出现(12.5)、检索命中(22.5)、数字payoff(40)、结尾(45.5)
for at, vel, rs in [(5.0, 0.5, 1.6), (12.5, 0.55, 1.4), (22.5, 0.6, 1.5),
                    (40.0, 0.8, 1.8), (45.5, 0.5, 1.2)]:
    add(fx, impact(vel), at, gain=0.5)
    add(fx, riser(rs, vel * 0.8), at - rs * 0.9, gain=0.5)
    add(fx, impact(vel * 0.35), at + 0.012, gain=0.28, pan=0.25)

# reverb + delay
ir_n = int(2.6 * SR)
ir_t = np.arange(ir_n, dtype=np.float32) / SR
ir_l = rng.normal(0, 1, ir_n).astype(np.float32) * np.exp(-ir_t * 2.6)
ir_r = rng.normal(0, 1, ir_n).astype(np.float32) * np.exp(-ir_t * 2.6)
ir_l = highpass(lowpass(ir_l, 5200), 180)
ir_r = highpass(lowpass(ir_r, 5200), 180)
ir_l /= np.sqrt(np.sum(ir_l ** 2)) + 1e-9
ir_r /= np.sqrt(np.sum(ir_r ** 2)) + 1e-9

rev_in = pad_bus * 0.9 + piano_bus * 0.55 + string_bus * 0.8 + drums * 0.18
rev = np.stack([fftconvolve(rev_in[0], ir_l, mode="same"),
                fftconvolve(rev_in[1], ir_r, mode="same")]).astype(np.float32)
rev = np.stack([highpass(rev[0], 150), highpass(rev[1], 150)])

delay_n = int(0.469 * SR)
dly = np.zeros_like(piano_bus)
dly[:, delay_n:] += piano_bus[:, :-delay_n] * 0.28
dly[:, 2 * delay_n:] += piano_bus[:, :-2 * delay_n] * 0.12
delay_bus = np.stack([lowpass(dly[0], 4000), lowpass(dly[1], 4000)])

mix = (pad_bus * 0.82 + piano_bus * 0.80 + string_bus * 0.55 +
       np.stack([bass, bass]) * 0.55 + drums * 0.62 + fx * 0.8 +
       rev * 0.42 + delay_bus * 0.22)
mix = np.stack([highpass(mix[0], 42), highpass(mix[1], 42)])
mix = mix + 0.24 * np.stack([highpass(mix[0], 6000), highpass(mix[1], 6000)])
mix = np.tanh(mix * 0.9) / np.tanh(0.9)

# 整体起伏：开场收、中间推、payoff 最大、结尾落
arc_t = [0, 5.0, 12.5, 22.5, 32.5, 40.0, 47.0, 51.0, 56.0]
arc_db = [-3.0, 0.5, 1.5, 1.8, 0.0, 3.4, 1.0, -1.0, -3.0]
env = np.ones(N, dtype=np.float32)
for i in range(len(arc_t) - 1):
    a, b = int(arc_t[i] * SR), min(N, int(arc_t[i + 1] * SR))
    ga, gb = 10 ** (arc_db[i] / 20), 10 ** (arc_db[i + 1] / 20)
    env[a:b] = np.linspace(ga, gb, max(1, b - a), dtype=np.float32)
mix *= env

fade_in = int(0.3 * SR)
mix[:, :fade_in] *= np.linspace(0, 1, fade_in, dtype=np.float32) ** 1.2
fade_out = int(2.4 * SR)
mix[:, -fade_out:] *= np.linspace(1, 0, fade_out, dtype=np.float32) ** 1.6

peak = float(np.max(np.abs(mix)))
mix = mix / peak * 0.891          # -1 dBFS
mix = mix.T.astype(np.float32)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bgm.wav")
os.makedirs(os.path.dirname(out), exist_ok=True)
sf.write(out, mix, SR, subtype="PCM_24")
print("wrote", out, mix.shape, "peak", float(np.max(np.abs(mix))))
print("rms dB", 20 * np.log10(np.sqrt(np.mean(mix ** 2)) + 1e-12))
