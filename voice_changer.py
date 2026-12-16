# -*- coding: utf-8 -*-
"""
VoiceMask — live voice tone changer, 100% local, 100% free.

Real-time microphone processing entirely on your machine that changes
the speaker's tone so they sound like somebody else, while every word
stays clear: pitch shifting, formant/timbre shifting, gentle chorus,
ring-modulation robot carrier, radio band, distortion, echo and
reverb — ready-made character profiles plus fine-tune sliders.

Only dependencies: numpy + sounddevice (both free/open-source).
No account, no API key, no internet connection needed after install,
and nothing you say ever leaves your computer.
"""

import argparse
import math
import os
import sys
import time
import wave
from datetime import datetime

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - handled at startup
    sd = None


APP_DIR = os.path.dirname(os.path.abspath(__file__))
BLOCKSIZE = 512


# ----------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------
PARAM_DEFAULTS = dict(
    pitch=0.72,         # clear deep-tone default (Deep Man profile)
    formant=0.45,       # vocal-tract / timbre shift (0..1)
    chaos=0.0,          # grain chaos off by default: speech stays clear
    detune=0.03,        # tiny pitch wobble only
    echo=0.0,           # clean by default: no echo
    echo_time=0.18,     # seconds (unused unless echo raised via CLI)
    reverb=0.0,         # clean by default: no room tail
    robot=0.0,
    chorus=0.10,
    telephone=0.0,      # narrow radio band (only in Radio preset)
    distortion=0.06,
    noise_mask=0.0,     # off: no hiss over the words
    gate=0.02,          # noise-gate threshold
    input_gain=1.0,
    volume=0.9,
)

# Tone-character profiles: the voice sounds like somebody else, but
# every word stays clear and intelligible for the listener.
PRESETS = {
    "Deep Man":        dict(pitch=0.72, formant=0.45, detune=0.02, robot=0.00, chorus=0.10, telephone=0.00, distortion=0.06, gate=0.01),
    "Chipmunk":        dict(pitch=1.55, formant=0.35, detune=0.04, robot=0.00, chorus=0.18, telephone=0.00, distortion=0.03, gate=0.01),
    "Old Man":         dict(pitch=0.82, formant=0.55, detune=0.10, robot=0.00, chorus=0.05, telephone=0.00, distortion=0.28, gate=0.01),
    "Robot":           dict(pitch=1.00, formant=0.20, detune=0.06, robot=0.70, chorus=0.12, telephone=0.10, distortion=0.15, gate=0.01),
    "Alien":           dict(pitch=1.40, formant=0.50, detune=0.15, robot=0.18, chorus=0.50, telephone=0.00, distortion=0.08, gate=0.01),
    "Monster":         dict(pitch=0.58, formant=0.65, detune=0.08, robot=0.10, chorus=0.20, telephone=0.00, distortion=0.40, gate=0.01),
    "Radio Announcer": dict(pitch=0.90, formant=0.30, detune=0.00, robot=0.00, chorus=0.05, telephone=0.85, distortion=0.20, gate=0.01),
    "Studio Voice":    dict(pitch=0.90, formant=0.35, detune=0.02, robot=0.00, chorus=0.22, telephone=0.00, distortion=0.03, gate=0.01),
}


# ----------------------------------------------------------------------
# DSP building blocks
# ----------------------------------------------------------------------
class PitchShifter:
    """Streaming delay-modulated pitch shifter (two-voice harmonizer).

    The input is written into a circular buffer and read back by two
    voices whose delays sweep a range (~45 ms). The read speed relative
    to the write speed is exactly ``ratio``: the delay slope is
    ``1 - ratio`` samples per sample. The voices run half a cycle apart
    and are crossfaded with Hann weights that fall to zero exactly when
    a voice wraps around the delay range, so there are no clicks.
    Latency is roughly min_delay + window/2 (~25 ms).
    """

    def __init__(self, sample_rate, window_seconds=0.045):
        self.sample_rate = int(sample_rate)
        self.window = max(256, int(round(window_seconds * self.sample_rate)))
        self.min_delay = max(64, int(round(0.005 * self.sample_rate)))
        size = 1024
        while size < self.min_delay + self.window + 8192:
            size <<= 1
        self.buf = np.zeros(size, dtype=np.float64)
        self.write_idx = 0
        self.u = 0.5  # normalised delay position of voice A (0..1)

    def _read(self, positions):
        idx = np.floor(positions).astype(np.int64)
        frac = positions - idx
        i0 = idx % len(self.buf)
        i1 = (idx + 1) % len(self.buf)
        return self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac

    def process(self, x, ratio):
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        ar = np.arange(n)
        ratio_in = np.asarray(ratio, dtype=np.float64)

        start = self.write_idx
        widx = (start + ar) % len(self.buf)
        self.buf[widx] = x
        self.write_idx = (start + n) % len(self.buf)

        if ratio_in.ndim == 0:
            r = float(np.clip(ratio_in, 0.4, 2.5))
            slope = (1.0 - r) / float(self.window)  # du per sample (signed)
            if abs(r - 1.0) < 0.0005:
                # No pitch shift: drift back to u=0.5 (single voice, fixed
                # delay) so a ratio of 1 settles cleanly.
                tau = max(1.0, 0.25 * self.sample_rate)
                u_arr = self.u + (0.5 - self.u) * (1.0 - np.exp(-ar / tau))
                next_u = self.u + (0.5 - self.u) * (1.0 - math.exp(-n / tau))
            else:
                u_arr = (self.u + slope * ar) % 1.0
                next_u = (self.u + slope * n) % 1.0
        else:
            # Per-sample ratio (used by the detune/anonymisation layer):
            # integrate the signed slope so delay stays continuous.
            rarr = np.clip(ratio_in.ravel(), 0.35, 2.8)
            if len(rarr) != n:
                rarr = np.resize(rarr, n)
            increments = (1.0 - rarr) / float(self.window)
            offsets = np.zeros(n, dtype=np.float64)
            if n > 1:
                offsets[1:] = np.cumsum(increments)[:-1]
            u_arr = (self.u + offsets) % 1.0
            next_u = (self.u + float(np.sum(increments))) % 1.0

        delay_a = self.min_delay + self.window * u_arr
        u_b = (u_arr + 0.5) % 1.0
        delay_b = self.min_delay + self.window * u_b
        w_a = 0.5 - 0.5 * np.cos(2.0 * np.pi * u_arr)

        read_a = self._read(start + ar - delay_a)
        read_b = self._read(start + ar - delay_b)
        y = w_a * read_a + (1.0 - w_a) * read_b

        self.u = float(next_u)
        return y.astype(np.float32)


class GrainChaos:
    """Randomised micro-grain scrambling (~22 ms grains).

    Grains are emitted mostly in order, but with probability ``amount``
    a recent grain is picked at random from a short look-ahead queue,
    some grains are time-reversed and some are polarity-flipped. The
    coarse phoneme order survives (speech stays roughly intelligible)
    while the fine waveform/temporal fingerprint of the original
    voice is shredded. Edge fades keep the joins click-free.
    """

    def __init__(self, sample_rate, grain_seconds=0.022, queue_depth=3):
        self.sr = int(sample_rate)
        self.grain = max(128, int(round(grain_seconds * self.sr)))
        self.queue_depth = int(queue_depth)
        self.in_acc = np.zeros(0, dtype=np.float64)
        self.queue = []
        self.out_acc = np.zeros(0, dtype=np.float64)
        self.rng = np.random.default_rng()
        fade = min(128, self.grain // 4)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / max(fade, 1))
        win = np.ones(self.grain, dtype=np.float64)
        win[:fade] = ramp
        win[-fade:] = ramp[::-1]
        self.edge_window = win

    def process(self, x, amount):
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        a = float(np.clip(amount, 0.0, 1.0))
        self.in_acc = np.concatenate([self.in_acc, x])
        while len(self.in_acc) >= self.grain:
            self.queue.append(self.in_acc[:self.grain].copy())
            self.in_acc = self.in_acc[self.grain:]
        while len(self.queue) > self.queue_depth:
            if self.rng.random() < a:
                hi = min(len(self.queue), self.queue_depth + 1)
                idx = int(self.rng.integers(0, hi))
            else:
                idx = 0
            grain = self.queue.pop(idx)
            if self.rng.random() < 0.8 * a:
                grain = grain[::-1].copy()
            if self.rng.random() < 0.4 * a:
                grain = -grain
            self.out_acc = np.concatenate([self.out_acc, grain * self.edge_window])
        y = np.zeros(n, dtype=np.float64)
        m = min(n, len(self.out_acc))
        if m > 0:
            y[:m] = self.out_acc[:m]
            self.out_acc = self.out_acc[m:]
        return y.astype(np.float32)


class Biquad:
    """One RBJ biquad (direct-form-I), processed sample by sample."""

    def __init__(self, b, a):
        self.b0, self.b1, self.b2 = [float(v) for v in b]
        self.a1, self.a2 = [float(v) for v in a[1:]]
        self.x1 = self.x2 = self.y1 = self.y2 = 0.0

    @classmethod
    def highpass(cls, freq, sr, q=0.7071):
        w = 2.0 * math.pi * freq / sr
        alpha = math.sin(w) / (2.0 * q)
        c = math.cos(w)
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
        a0 = a[0]
        return cls([v / a0 for v in b], [v / a0 for v in a])

    @classmethod
    def lowpass(cls, freq, sr, q=0.7071):
        w = 2.0 * math.pi * freq / sr
        alpha = math.sin(w) / (2.0 * q)
        c = math.cos(w)
        b = [(1 - c) / 2, 1 - c, (1 - c) / 2]
        a = [1 + alpha, -2 * c, 1 - alpha]
        a0 = a[0]
        return cls([v / a0 for v in b], [v / a0 for v in a])

    @classmethod
    def peaking(cls, freq, sr, gain_db, q=1.0):
        A = 10.0 ** (float(gain_db) / 40.0)
        w = 2.0 * math.pi * freq / sr
        alpha = math.sin(w) / (2.0 * q)
        c = math.cos(w)
        b = [1 + alpha * A, -2 * c, 1 - alpha * A]
        a = [1 + alpha / A, -2 * c, 1 - alpha / A]
        a0 = a[0]
        return cls([v / a0 for v in b], [v / a0 for v in a])

    def copy_coeffs_from(self, other):
        """Adopt another filter's coefficients, keeping this one's state."""
        self.b0, self.b1, self.b2 = other.b0, other.b1, other.b2
        self.a1, self.a2 = other.a1, other.a2

    def process(self, x):
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        x1, x2, y1, y2 = self.x1, self.x2, self.y1, self.y2
        out = np.empty(len(x), dtype=np.float64)
        for i in range(len(x)):
            xi = float(x[i])
            yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[i] = yi
            x2, x1 = x1, xi
            y2, y1 = y1, yi
        self.x1, self.x2, self.y1, self.y2 = x1, x2, y1, y2
        return out


class ReverbConvolver:
    """FFT convolution with a synthetic decaying-noise room IR (offline,
    generated locally — no impulse-response files needed)."""

    def __init__(self, sample_rate, duration=0.9):
        self.sample_rate = sample_rate
        ir_len = max(1024, int(sample_rate * duration))
        t = np.arange(ir_len) / float(sample_rate)
        rng = np.random.default_rng(12345)
        noise = rng.standard_normal(ir_len)
        envelope = 0.8 * np.exp(-t / 0.18) + 0.35 * np.exp(-t / 0.45)
        # fade the very end to zero to avoid a click when the tail ends
        fade = np.clip((duration - t) / 0.05, 0.0, 1.0)
        ir = noise * envelope * fade
        #smooth twice -> darker, more room-like tail
        kernel = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float64)
        kernel /= kernel.sum()
        ir = np.convolve(ir, kernel, mode="same")
        ir = np.convolve(ir, kernel, mode="same")
        energy = math.sqrt(float(np.sum(ir * ir))) or 1.0
        self.ir = ir / energy                     # unit energy
        self.tail = np.zeros(ir_len - 1, dtype=np.float64)
        self._fft_cache = {}

    def process(self, x):
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        need = n + len(self.ir) - 1
        fft_size = 1
        while fft_size < need:
            fft_size <<= 1
        ir_fft = self._fft_cache.get(fft_size)
        if ir_fft is None:
            ir_fft = np.fft.rfft(self.ir, fft_size)
            self._fft_cache[fft_size] = ir_fft
        conv = np.fft.irfft(np.fft.rfft(x, fft_size) * ir_fft, fft_size)[:need]

        tail = self.tail
        if n > len(tail):
            wet = np.concatenate([tail, np.zeros(n - len(tail))]) + conv[:n]
        else:
            wet = tail[:n] + conv[:n]
        new_tail = np.zeros_like(tail)
        remaining = tail[n:]
        new_tail[:len(remaining)] += remaining
        new_tail += conv[n:]
        self.tail = new_tail
        return wet


def _soft_limit(x):
    ax = np.abs(x)
    limited = np.sign(x) * (0.85 + 0.15 * np.tanh((ax - 0.85) / 0.15))
    return np.where(ax > 0.85, limited, x)


# ----------------------------------------------------------------------
# Full effect chain
# ----------------------------------------------------------------------
class EffectsProcessor:
    def __init__(self, sample_rate=48000):
        self.sr = int(sample_rate)
        self.params = dict(PARAM_DEFAULTS)
        self.pitch_shifter = PitchShifter(self.sr)
        self.tel_hp = Biquad.highpass(300.0, self.sr)
        self.tel_lp = Biquad.lowpass(3400.0, self.sr)
        self.reverb_conv = ReverbConvolver(self.sr)
        self.grain_chaos = GrainChaos(self.sr)
        self.formant_filters = [
            Biquad.peaking(650.0, self.sr, 0.0, 1.0),
            Biquad.peaking(1250.0, self.sr, 0.0, 1.3),
            Biquad.peaking(2800.0, self.sr, 0.0, 1.1),
            Biquad.peaking(350.0, self.sr, 0.0, 1.2),
            Biquad.lowpass(9000.0, self.sr),
        ]
        self._formant_applied = -1.0
        self.noise_hp = Biquad.highpass(400.0, self.sr)
        self.noise_lp = Biquad.lowpass(3200.0, self.sr)
        self.noise_env = 0.0
        self.ref_level = 0.0
        self.agc_gain = 1.0
        self.rng = np.random.default_rng()
        self.detune_phase = 0
        self.rand_detune = 0.0
        self.chorus_buf = np.zeros(self.sr, dtype=np.float64)
        self.chorus_write = 0
        self.echo_buf = np.zeros(self.sr, dtype=np.float64)
        self.echo_write = 0
        self.robot_phase = 0
        self.chorus_phase = 0
        self.gate_gain = 1.0
        self.in_level = 0.0
        self.out_level = 0.0
        self.recording = False
        self.recorded_blocks = []
        self._update_formant_filters(self.params["formant"])

    def _update_formant_filters(self, f):
        specs = [(650.0, 9.0 * f, 1.0), (1250.0, -8.0 * f, 1.3),
                 (2800.0, 7.0 * f, 1.1), (350.0, -6.0 * f, 1.2)]
        for filt, (freq, gain, q) in zip(self.formant_filters[:4], specs):
            filt.copy_coeffs_from(Biquad.peaking(freq, self.sr, gain, q))
        self.formant_filters[4].copy_coeffs_from(
            Biquad.lowpass(9000.0 - 6200.0 * float(f), self.sr))
        self._formant_applied = float(f)

    def set_params(self, **kw):
        for k, v in kw.items():
            if k in self.params:
                self.params[k] = float(v)
        p = self.params
        p["pitch"] = float(np.clip(p["pitch"], 0.4, 2.5))
        p["echo_time"] = float(np.clip(p["echo_time"], 0.03, 0.9))
        for k in ("echo", "reverb", "robot", "chorus", "telephone", "distortion",
                  "formant", "chaos", "detune", "noise_mask"):
            p[k] = float(np.clip(p[k], 0.0, 1.0))
        p["gate"] = float(np.clip(p["gate"], 0.0, 0.2))
        p["input_gain"] = float(np.clip(p["input_gain"], 0.0, 3.0))
        p["volume"] = float(np.clip(p["volume"], 0.0, 2.0))
        if abs(p["formant"] - getattr(self, "_formant_applied", -1.0)) > 0.002:
            self._update_formant_filters(p["formant"])

    # circular-buffer helpers -------------------------------------------------
    @staticmethod
    def _write_circ(buf, start, x):
        idx = (start + np.arange(len(x))) % len(buf)
        buf[idx] = x
        return (start + len(x)) % len(buf)

    # recording ---------------------------------------------------------------
    def start_recording(self):
        self.recorded_blocks = []
        self.recording = True

    def stop_recording(self):
        self.recording = False
        if not self.recorded_blocks:
            return np.zeros(0, dtype=np.float32)
        data = np.concatenate(self.recorded_blocks)
        self.recorded_blocks = []
        return data

    # main --------------------------------------------------------------------
    def process(self, x):
        p = self.params
        x = np.asarray(x, dtype=np.float64).ravel().copy()
        n = len(x)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        x = np.nan_to_num(x)
        ar = np.arange(n)

        rms_in = math.sqrt(float(np.mean(x * x))) if n else 0.0
        self.in_level = min(1.0, max(rms_in * 2.4, self.in_level * 0.82))
        # Slow-decaying reference level for the output AGC (below)
        self.ref_level = max(rms_in, self.ref_level * 0.995)

        # noise gate -------------------------------------------------------
        thr = p["gate"]
        if thr <= 0.001:
            target = 1.0
        else:
            target = 1.0 if rms_in > thr else 0.0
        self.gate_gain += (target - self.gate_gain) * 0.4
        x = x * self.gate_gain * p["input_gain"]

        # pitch, with randomised instability (destroys F0/prosody identity)
        if p["detune"] > 0.001:
            d = p["detune"]
            prev_rand = self.rand_detune
            self.rand_detune = float(np.clip(
                self.rand_detune * 0.85 + float(self.rng.normal(0.0, 0.30)) * d,
                -1.0, 1.0))
            t_det = (self.detune_phase + ar) / float(self.sr)
            fm = np.sin(2.0 * np.pi * 5.3 * t_det)
            rand_arr = (np.linspace(prev_rand, self.rand_detune, n)
                        if n > 1 else np.array([prev_rand]))
            ratio_arr = np.clip(
                p["pitch"] * (1.0 + d * (0.10 * fm + 0.20 * rand_arr)), 0.35, 2.8)
            x = self.pitch_shifter.process(x, ratio_arr).astype(np.float64)
            self.detune_phase += n
        else:
            x = self.pitch_shifter.process(x, p["pitch"]).astype(np.float64)

        # grain chaos (shreds fine temporal waveform fingerprint) -----------
        if p["chaos"] > 0.001:
            x = self.grain_chaos.process(x, p["chaos"]).astype(np.float64)

        # formant/timbre destruction (resonance EQ + muffle) ----------------
        if p["formant"] > 0.001:
            for filt in self.formant_filters:
                x = filt.process(x)
            x = x * (10.0 ** (-3.0 * p["formant"] / 20.0))  # makeup for EQ boosts

        # chorus (modulated delay, always fed to keep timeline) -------------
        cstart = self.chorus_write
        self.chorus_write = self._write_circ(self.chorus_buf, cstart, x)
        if p["chorus"] > 0.001:
            t = (self.chorus_phase + ar) / float(self.sr)
            base = 0.015 * self.sr
            depth = (0.0015 + 0.0035 * p["chorus"]) * self.sr
            delay = base + depth * np.sin(2.0 * np.pi * 0.9 * t)
            read_pos = cstart + ar - delay
            base_idx = np.floor(read_pos).astype(np.int64)
            frac = read_pos - base_idx
            i0 = base_idx % len(self.chorus_buf)
            i1 = (base_idx + 1) % len(self.chorus_buf)
            delayed = self.chorus_buf[i0] * (1.0 - frac) + self.chorus_buf[i1] * frac
            a = 0.55 * p["chorus"]
            x = (1.0 - a) * x + a * delayed
        self.chorus_phase += n

        # robot (ring modulation) -------------------------------------------
        if p["robot"] > 0.001:
            t = (self.robot_phase + ar) / float(self.sr)
            ang = 2.0 * np.pi * 30.0 * t
            carrier = (np.cos(ang) + 0.25 * np.cos(3.0 * ang)) / 1.25
            a = p["robot"]
            x = (1.0 - a) * x + a * (x * carrier * 1.6)
        self.robot_phase += n

        # distortion ----------------------------------------------------------
        if p["distortion"] > 0.001:
            a = p["distortion"]
            drive = 1.0 + 4.0 * a
            distorted = np.tanh(drive * x) / max(np.tanh(drive * 0.7), 1e-6)
            w = 0.7 * a
            x = (1.0 - w) * x + w * distorted

        # telephone (300 Hz - 3.4 kHz band) ----------------------------------
        if p["telephone"] > 0.001:
            filtered = self.tel_lp.process(self.tel_hp.process(x))
            a = p["telephone"]
            x = (1.0 - a) * x + a * filtered * 1.4

        # speech-shaped noise mask (energy follows the voice envelope) -----
        rms_now = math.sqrt(float(np.mean(x * x))) if n else 0.0
        self.noise_env += (rms_now - self.noise_env) * 0.35
        if p["noise_mask"] > 0.001:
            noise = self.rng.standard_normal(n)
            noise = self.noise_lp.process(self.noise_hp.process(noise))
            x = x + p["noise_mask"] * 3.0 * self.noise_env * noise

        # echo (feedback delay; buffer always fed) ---------------------------
        estart = self.echo_write
        delay_samp = int(round(p["echo_time"] * self.sr))
        read_idx = (estart - delay_samp + ar) % len(self.echo_buf)
        delayed_fb = self.echo_buf[read_idx].copy()
        feedback = 0.55 * p["echo"]
        fb_sig = x + feedback * delayed_fb
        self.echo_write = self._write_circ(self.echo_buf, estart, fb_sig)
        if p["echo"] > 0.001:
            x = x + 0.7 * p["echo"] * delayed_fb

        # reverb ---------------------------------------------------------------
        if p["reverb"] > 0.001:
            wet = self.reverb_conv.process(x)
            x = x + p["reverb"] * 0.9 * wet

        # automatic gain control: keep output level near the input level
        # however hot the destruction chain got (reference decays slowly,
        # so echo/reverb tails are not gated away during pauses)
        rms_post = math.sqrt(float(np.mean(x * x))) if n else 0.0
        if rms_post > 1e-5:
            if self.ref_level > 1e-4:
                desired = float(np.clip(self.ref_level / max(rms_post, 1e-9), 0.05, 2.5))
            else:
                desired = 1.0
            self.agc_gain += (desired - self.agc_gain) * 0.3
            x = x * self.agc_gain

        # master + limiter -------------------------------------------------------
        x = _soft_limit(x * p["volume"])
        x = np.clip(np.nan_to_num(x), -0.99, 0.99).astype(np.float32)

        rms_out = math.sqrt(float(np.mean(x.astype(np.float64) ** 2))) if n else 0.0
        self.out_level = min(1.0, max(rms_out * 2.4, self.out_level * 0.82))

        if self.recording:
            self.recorded_blocks.append(x.copy())
        return x


# ----------------------------------------------------------------------
# Audio engine (shared by GUI and CLI)
# ----------------------------------------------------------------------
class AudioEngine:
    def __init__(self):
        self.processor = None
        self.stream = None
        self.sample_rate = 48000
        self.channels = 1

    @property
    def is_running(self):
        return self.stream is not None and self.stream.active

    def _callback(self, indata, outdata, frames, time_info, status):
        if self.processor is None:
            outdata[:] = 0
            return
        mono = np.mean(indata, axis=1) if indata.shape[1] > 1 else indata[:, 0]
        try:
            y = self.processor.process(np.array(mono, dtype=np.float64))
        except Exception:
            y = np.array(mono, dtype=np.float32)
        if len(y) < frames:
            y = np.concatenate([y, np.zeros(frames - len(y), dtype=np.float32)])
        elif len(y) > frames:
            y = y[:frames]
        if outdata.shape[1] == 1:
            outdata[:, 0] = y
        else:
            outdata[:] = y[:, None]

    def start(self, params, input_device=None, output_device=None):
        if sd is None:
            raise RuntimeError("sounddevice is not installed. Run install.bat first.")
        if self.is_running:
            return
        preferred = 48000
        try:
            if input_device is not None:
                dev = sd.query_devices(input_device)
                rate = int(dev.get("default_samplerate") or 0)
                if rate > 0:
                    preferred = rate
        except Exception:
            pass
        rates = []
        for r in (preferred, 48000, 44100, 22050):
            if r not in rates:
                rates.append(r)
        last_exc = None
        for rate in rates:
            for ch in (1, 2):
                processor = EffectsProcessor(rate)
                processor.set_params(**params)
                stream = None
                try:
                    stream = sd.Stream(
                        samplerate=rate, blocksize=BLOCKSIZE, latency="low",
                        device=(input_device, output_device), channels=ch,
                        dtype="float32", callback=self._callback,
                    )
                    stream.start()
                except Exception as exc:  # try next rate / channel combo
                    last_exc = exc
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    continue
                self.processor = processor
                self.stream = stream
                self.sample_rate = rate
                self.channels = ch
                return
        raise RuntimeError(f"Could not open audio devices.\n\n{last_exc}")

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def set_params(self, **kw):
        if self.processor is not None:
            self.processor.set_params(**kw)


def save_wav(path, data, sample_rate):
    pcm = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return path


def _resample_fft(x, sr_in, sr_out=48000):
    """Band-limited FFT resampling (offline, for exported recordings)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = max(1, int(round(len(x) * sr_out / float(sr_in))))
    spec = np.fft.rfft(x)
    out_spec = np.zeros(n_out // 2 + 1, dtype=np.complex128)
    m = min(len(spec), len(out_spec))
    out_spec[:m] = spec[:m]
    y = np.fft.irfft(out_spec, n_out) * (n_out / float(len(x)))
    return y.astype(np.float32)


def save_telegram_voice(ogg_path, data, sample_rate):
    """Save a Telegram-ready voice message (OGG/Opus, mono, 48 kHz).

    Returns (actual_path, kind). Falls back to ffmpeg, then to WAV,
    so a recording is never lost because an encoder is missing.
    """
    pcm = np.clip(np.asarray(data, dtype=np.float32).ravel(), -1.0, 1.0)
    # 1) soundfile (libsndfile Opus encoder, shipped with the wheel)
    try:
        import soundfile as sf
        y = _resample_fft(pcm, int(sample_rate), 48000)
        sf.write(ogg_path, y, 48000, format="OGG", subtype="OPUS")
        return ogg_path, "OGG/Opus voice message"
    except Exception:
        pass
    # 2) ffmpeg if installed on the machine
    try:
        import shutil
        import subprocess
        ff = shutil.which("ffmpeg")
        if ff:
            proc = subprocess.run(
                [ff, "-y", "-verror", "-f", "f32le", "-ar", str(int(sample_rate)),
                 "-ac", "1", "-i", "-", "-ar", "48000", "-c:a", "libopus",
                 "-b:a", "48k", ogg_path],
                input=pcm.tobytes(), stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, timeout=120)
            if proc.returncode == 0 and os.path.exists(ogg_path):
                return ogg_path, "OGG/Opus voice message"
    except Exception:
        pass
    # 3) WAV fallback (Telegram can still play/attach it)
    wav_path = ogg_path[:-4] + ".wav" if ogg_path.lower().endswith(".ogg") else ogg_path + ".wav"
    save_wav(wav_path, pcm, int(sample_rate))
    return wav_path, "WAV (no OGG encoder available)"


def list_devices():
    devs = sd.query_devices()
    lines = []
    for i, d in enumerate(devs):
        default = " *" if sd.default.device and i in sd.default.device else ""
        lines.append(f"{i:2d}{default}  {d['name']}  ({d['max_input_channels']} in / {d['max_output_channels']} out, {int(d['default_samplerate'])} Hz)")
    return lines


# ----------------------------------------------------------------------
# GUI (bubble / pill design)
# ----------------------------------------------------------------------
import tkinter as tk

BG = "#E9EFFA"          # page background behind the bubbles
CARD = "#FFFFFF"        # bubble fill
CARD_BORDER = "#BCCDEE"
INK = "#16233F"
MUTED = "#5C6B87"
VIOLET = "#6C5CE7"
PINK = "#E84393"
TEAL = "#00A896"
GREEN = "#2FBF71"
RED = "#E5484D"
AMBER = "#F5A623"

# key, label, min, max, format, step, group
SLIDERS = [
    ("TONE",   "pitch",      "Pitch (tone)",           0.50, 2.00, "{:.2f}x", 0.01),
    ("TONE",   "formant",    "Formant / timbre shift", 0.00, 1.00, "{:.0%}",  0.01),
    ("TONE",   "detune",     "Pitch wobble",           0.00, 1.00, "{:.0%}",  0.01),
    ("TONE",   "robot",      "Robot carrier",          0.00, 1.00, "{:.0%}",  0.01),
    ("EFFECT", "chorus",     "Chorus",                 0.00, 1.00, "{:.0%}",  0.01),
    ("EFFECT", "distortion", "Distortion",             0.00, 1.00, "{:.0%}",  0.01),
    ("EFFECT", "telephone",  "Radio band",             0.00, 1.00, "{:.0%}",  0.01),
    ("LEVELS", "gate",       "Noise gate",             0.00, 0.20, "{:.2f}",  0.005),
    ("LEVELS", "input_gain", "Mic gain",               0.50, 2.00, "{:.2f}x", 0.01),
    ("LEVELS", "volume",     "Output volume",          0.00, 1.50, "{:.0%}",  0.01),
]

GROUP_COLORS = {"TONE": VIOLET, "EFFECT": PINK, "LEVELS": TEAL}
GROUP_TITLES = {
    "TONE": "VOICE TONE",
    "EFFECT": "CHARACTER EFFECTS",
    "LEVELS": "LEVELS",
}

PROFILE_DISPLAY = {
    "Deep Man": "Deep Man",
    "Chipmunk": "Chipmunk",
    "Old Man": "Old Man",
    "Robot": "Robot",
    "Alien": "Alien",
    "Monster": "Monster",
    "Radio Announcer": "Radio Announcer",
    "Studio Voice": "Studio Voice",
}


def format_param(key, value):
    if key == "echo_time":
        return f"{int(round(value * 1000))} ms"
    for _group, k, _label, _lo, _hi, fmt, _step in SLIDERS:
        if k == key and fmt:
            return fmt.format(value)
    return f"{value:.2f}"


def tone_change_score(params):
    """0..100 tone-change index from the current effect parameters."""
    def g(k, d=0.0):
        return float(params.get(k, d))
    pitch_dev = min(1.0, abs(math.log2(max(g("pitch", 1.0), 0.01))))
    terms = [
        (pitch_dev, 2.0), (g("formant"), 2.0), (g("detune"), 1.0),
        (g("robot"), 1.0), (g("telephone"), 0.8), (g("distortion"), 0.5),
        (g("chorus"), 0.5),
    ]
    total_w = sum(w for _v, w in terms)
    weighted = sum(v * w for v, w in terms) / total_w
    return int(round(100 * min(1.0, math.sqrt(max(0.0, weighted)))))


def _rounded_points(x1, y1, x2, y2, r):
    r = max(1.0, min(float(r), (x2 - x1) / 2.0, (y2 - y1) / 2.0))
    pts = []
    corners = [(x2 - r, y1 + r, -90), (x2 - r, y2 - r, 0),
               (x1 + r, y2 - r, 90), (x1 + r, y1 + r, 180)]
    for cx, cy, a0 in corners:
        for i in range(5):
            ang = math.radians(a0 + i * 90.0 / 4.0)
            pts.extend([cx + r * math.cos(ang), cy + r * math.sin(ang)])
    return pts


class BubbleCard(tk.Canvas):
    """A rounded-rectangle 'bubble' section with a soft shadow."""

    def __init__(self, parent, width, height, fill=CARD, bg=BG):
        super().__init__(parent, width=width, height=height, bg=bg,
                         bd=0, highlightthickness=0)
        pts_shadow = _rounded_points(7, 8, width - 3, height - 2, 24)
        self.create_polygon(pts_shadow, fill="#C9D6F2", outline="#C9D6F2", smooth=True)
        pts_main = _rounded_points(2, 2, width - 8, height - 7, 24)
        self.create_polygon(pts_main, fill=fill, outline=CARD_BORDER, width=1.5, smooth=True)
        self.frame = tk.Frame(self, bg=fill, bd=0, highlightthickness=0)
        self.create_window(width // 2, height // 2, window=self.frame, anchor="center")


class PillButton(tk.Canvas):
    """Rounded pill/capsule button drawn on a canvas."""

    def __init__(self, parent, text, width=170, height=38, command=None,
                 fill="#EEF2FF", fg=INK, active_fill=VIOLET, active_fg="white",
                 font_size=10, bg=CARD):
        self._text = text
        self._cw = int(width)
        self._ch = int(height)
        self._fill = fill
        self._fg = fg
        self._active_fill = active_fill
        self._active_fg = active_fg
        self._font_size = font_size
        self._command = command
        self._state = "normal"
        self._active = False
        self._hover = False
        super().__init__(parent, width=width, height=height, bg=bg,
                         bd=0, highlightthickness=0, cursor="hand2")
        self.bind("<Button-1>", self._press)
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self._draw()

    def _draw(self):
        self.delete("all")
        if self._state == "disabled":
            fill, fg, outline = "#E4EAF4", "#93A1BB", "#CBD6EA"
        elif self._active:
            fill, fg, outline = self._active_fill, self._active_fg, self._active_fill
        else:
            fill, fg, outline = self._fill, self._fg, "#C7D3EE"
        r = min(self._ch / 2.0 - 1, 19)
        self.create_polygon(_rounded_points(2, 2, self._cw - 3, self._ch - 3, r),
                            fill=fill, outline=outline, width=1.2, smooth=True)
        weight = "bold" if self._active or self._font_size >= 11 else "normal"
        self.create_text(self._cw / 2.0, self._ch / 2.0, text=self._text,
                         fill=fg, justify="center",
                         font=("Segoe UI", self._font_size, weight))

    def _press(self, _event=None):
        if self._state != "disabled" and self._command is not None:
            self._command()

    def _enter(self, _event=None):
        self._hover = True

    def _leave(self, _event=None):
        self._hover = False

    def set_state(self, state):
        self._state = state
        self._draw()

    def set_text(self, text):
        self._text = text
        self._draw()

    def set_active(self, active):
        self._active = bool(active)
        self._draw()


class BubbleSlider(tk.Canvas):
    """Capsule-track slider with a round thumb."""

    def __init__(self, parent, variable, lo, hi, color, resolution=0.01, width=240):
        self._var = variable
        self._lo = float(lo)
        self._chi = float(hi)
        self._color = color
        self._res = float(resolution) if resolution else 0.0
        self._cw = int(width)
        self._ch = 20
        self._enabled = True
        super().__init__(parent, width=width, height=self._ch, bg=CARD,
                         bd=0, highlightthickness=0)
        variable.trace_add("write", lambda *_a: self.redraw())
        self.bind("<ButtonPress-1>", self._drag)
        self.bind("<B1-Motion>", self._drag)
        self.redraw()

    def _ratio(self):
        v = float(self._var.get())
        if self._chi <= self._lo:
            return 0.0
        return min(1.0, max(0.0, (v - self._lo) / (self._chi - self._lo)))

    def redraw(self):
        self.delete("all")
        pad = 11
        x1, x2 = pad, self._cw - pad - 1
        track_fill = "#DCE6FA" if self._enabled else "#E4EAF4"
        self.create_polygon(_rounded_points(x1, 6, x2, 14, 4),
                            fill=track_fill, outline=track_fill, smooth=True)
        ratio = self._ratio()
        fill_x = x1 + ratio * (x2 - x1)
        color = self._color if self._enabled else "#A9B6CC"
        if fill_x - x1 > 8:
            self.create_polygon(_rounded_points(x1, 6, fill_x, 14, 4),
                                fill=color, outline=color, smooth=True)
        cx = fill_x
        self.create_oval(cx - 8, 2, cx + 8, 18, fill="white", outline=color, width=2)
        self.create_oval(cx - 2.5, 7.5, cx + 2.5, 12.5, fill=color, outline=color)

    def _drag(self, event):
        if not self._enabled:
            return
        pad = 11
        ratio = min(1.0, max(0.0, (event.x - pad) / max(1.0, (self._cw - 2 * pad - 1))))
        raw = self._lo + ratio * (self._chi - self._lo)
        if self._res > 0:
            raw = round(raw / self._res) * self._res
        raw = min(self._chi, max(self._lo, raw))
        if abs(raw - float(self._var.get())) > 1e-12:
            self._var.set(raw)
        self.redraw()

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        self.redraw()


class MeterBar(tk.Canvas):
    """Horizontal pill level meter."""

    def __init__(self, parent, width=200, height=16, color=TEAL, bg=CARD):
        self._cw = int(width)
        self._ch = int(height)
        self._color = color
        self._level = 0.0
        super().__init__(parent, width=width, height=height, bg=bg,
                         bd=0, highlightthickness=0)
        self.redraw()

    def set_level(self, level):
        self._level = min(1.0, max(0.0, float(level)))
        self.redraw()

    def redraw(self):
        self.delete("all")
        r = self._ch / 2.0 - 1
        self.create_polygon(_rounded_points(1, 1, self._cw - 2, self._ch - 2, r),
                            fill="#DCE6FA", outline="#C7D3EE", smooth=True)
        if self._level > 0.01:
            fill_w = 2 + self._level * (self._cw - 5)
            color = RED if self._level > 0.85 else self._color
            if fill_w > self._ch:
                self.create_polygon(_rounded_points(1, 1, fill_w, self._ch - 2, r),
                                    fill=color, outline=color, smooth=True)
            else:
                self.create_oval(1, 1, fill_w, self._ch - 2, fill=color, outline=color)


class VoiceChangerApp:
    def __init__(self, root):
        from tkinter import ttk

        self.ttk = ttk
        self.root = root
        root.title("VoiceMask — Live Voice Tone Changer (100% Local)")
        root.geometry("1040x800")
        root.minsize(1010, 740)
        root.configure(bg=BG)
        # centre on screen (clamped) so the bottom bubble is never off-screen
        root.update_idletasks()
        _sw, _sh = root.winfo_screenwidth(), root.winfo_screenheight()
        _w = min(1040, max(1010, _sw - 8))
        _h = min(800, max(740, _sh - 8))
        root.geometry(f"{_w}x{_h}+{max(0, (_sw - _w) // 2)}+{max(0, (_sh - _h) // 2)}")

        self.engine = AudioEngine()
        self.vars = {}
        self.value_vars = {}
        self.slider_widgets = {}
        self.preset_buttons = {}
        self.active_preset = None
        self._applying_preset = False
        self.device_maps = {"in": {}, "out": {}}
        self.recording = False
        self.recording_mode = "wav"

        main = tk.Frame(root, bg=BG, bd=0, highlightthickness=0)
        main.pack(fill="both", expand=True, padx=12, pady=12)

        def card_title(parent, text, color=INK, size=12):
            return tk.Label(parent, text=text, bg=CARD, fg=color,
                            font=("Segoe UI", size, "bold"))

        # ---------- header bubble ----------
        header = BubbleCard(main, width=1004, height=84)
        header.pack(anchor="n", pady=(0, 8))
        hframe = header.frame
        htop = tk.Frame(hframe, bg=CARD)
        htop.pack(fill="x")
        tk.Label(htop, text="VOICEMASK", bg=CARD, fg=INK,
                 font=("Segoe UI", 21, "bold")).pack(side="left")
        PillButton(htop, "CLEAR SPEECH  •  100% LOCAL", width=262, height=32,
                   fill="#FFE8F1", fg="#B03060", font_size=10, bg=CARD).pack(side="right")
        tk.Label(hframe,
                 text="Change your tone completely — every word stays clear for the listener.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 10), wraplength=960, justify="left"
                 ).pack(anchor="w", pady=(3, 0))

        # ---------- devices bubble ----------
        devices = BubbleCard(main, width=1004, height=94)
        devices.pack(anchor="n", pady=(0, 8))
        dframe = devices.frame
        card_title(dframe, "Devices").pack(anchor="w")
        dgrid = tk.Frame(dframe, bg=CARD)
        dgrid.pack(fill="x", pady=(4, 0))
        tk.Label(dgrid, text="Microphone:", bg=CARD, fg=INK,
                 font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="e", padx=4, pady=2)
        self.in_var = tk.StringVar()
        self.in_combo = ttk.Combobox(dgrid, textvariable=self.in_var, state="readonly", width=60)
        self.in_combo.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        PillButton(dgrid, "Refresh devices", width=152, height=32,
                   command=self.refresh_devices, fill="#E6EEFF", font_size=10,
                   bg=CARD).grid(row=0, column=2, padx=8, pady=2)
        tk.Label(dgrid, text="Output:", bg=CARD, fg=INK,
                 font=("Segoe UI", 10, "bold")).grid(row=1, column=0, sticky="e", padx=4, pady=2)
        self.out_var = tk.StringVar()
        self.out_combo = ttk.Combobox(dgrid, textvariable=self.out_var, state="readonly", width=60)
        self.out_combo.grid(row=1, column=1, sticky="w", padx=4, pady=2)
        tk.Label(dgrid, text="Discord / games: route Output to VB-CABLE (see README_FA).",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).grid(row=1, column=2, sticky="w", padx=8)

        # ---------- middle row ----------
        middle = tk.Frame(main, bg=BG, bd=0, highlightthickness=0)
        middle.pack(anchor="n", pady=(0, 8))

        # ----- destruction controls bubble -----
        left = BubbleCard(middle, width=584, height=442)
        left.pack(side="left", anchor="n", padx=(0, 6))
        lframe = left.frame
        card_title(lframe, "Voice controls").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 2))
        row = 1
        for group in ("TONE", "EFFECT", "LEVELS"):
            tk.Label(lframe, text=GROUP_TITLES[group], bg=CARD, fg=GROUP_COLORS[group],
                     font=("Segoe UI", 9, "bold")).grid(row=row, column=0, columnspan=3,
                                                        sticky="w", pady=(5, 1))
            row += 1
            for (grp, key, label, lo, hi, _fmt, step) in SLIDERS:
                if grp != group:
                    continue
                var = tk.DoubleVar(value=PARAM_DEFAULTS[key])
                self.vars[key] = var
                val = tk.StringVar(value=format_param(key, PARAM_DEFAULTS[key]))
                self.value_vars[key] = val
                tk.Label(lframe, text=label, bg=CARD, fg=INK, width=24, anchor="e",
                         font=("Segoe UI", 9)).grid(row=row, column=0, sticky="e", padx=(2, 6))
                slider = BubbleSlider(lframe, var, lo, hi, GROUP_COLORS[group],
                                      resolution=step, width=238)
                slider.grid(row=row, column=1, sticky="w", padx=2)
                self.slider_widgets[key] = slider
                tk.Label(lframe, textvariable=val, bg=CARD, fg=GROUP_COLORS[group],
                         width=9, anchor="w", font=("Segoe UI", 9, "bold")).grid(row=row, column=2, sticky="w", padx=(4, 2))
                var.trace_add("write", lambda *_a, k=key: self._on_param_change(k))
                row += 1

        tk.Label(lframe, text="TELEGRAM VOICE", bg=CARD, fg=VIOLET,
                 font=("Segoe UI", 9, "bold")).grid(row=row, column=0, columnspan=3,
                                                    sticky="w", pady=(14, 2))
        row += 1
        tk.Label(lframe,
                 text="Press Start, then the violet Telegram button, speak, press again.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=430,
                 justify="left").grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1
        tk.Label(lframe,
                 text="Saved as .ogg in recordings — drag it into your Telegram chat.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=430,
                 justify="left").grid(row=row, column=0, columnspan=3, sticky="w")
        row += 1
        tk.Label(lframe,
                 text="Clean signal: profiles have no echo and no noise layers.",
                 bg=CARD, fg=TEAL, font=("Segoe UI", 9, "bold"), wraplength=430,
                 justify="left").grid(row=row, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # ----- right column -----
        right = tk.Frame(middle, bg=BG, bd=0, highlightthickness=0)
        right.pack(side="left", anchor="n", padx=(6, 0))

        profiles = BubbleCard(right, width=392, height=232, bg=BG)
        profiles.pack(anchor="n", pady=(0, 6))
        pframe = profiles.frame
        card_title(pframe, "Voice tone profiles").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        for i, name in enumerate(PRESETS.keys()):
            btn = PillButton(pframe, PROFILE_DISPLAY.get(name, name), width=170, height=40,
                             command=lambda n=name: self.apply_preset(n),
                             fill="#F1F4FF", font_size=10, bg=CARD)
            btn.grid(row=1 + i // 2, column=i % 2, padx=4, pady=4)
            self.preset_buttons[name] = btn

        strength = BubbleCard(right, width=392, height=112, bg=BG)
        strength.pack(anchor="n", pady=(0, 6))
        sframe = strength.frame
        card_title(sframe, "Tone change strength", color=PINK).pack(anchor="w")
        srow = tk.Frame(sframe, bg=CARD)
        srow.pack(fill="x", pady=(5, 2))
        self.strength_var = tk.StringVar(value="0%")
        tk.Label(srow, textvariable=self.strength_var, bg=CARD, fg=PINK,
                 font=("Segoe UI", 20, "bold"), width=5, anchor="w").pack(side="left")
        self.strength_meter = MeterBar(srow, width=238, height=20, color=PINK, bg=CARD)
        self.strength_meter.pack(side="left", padx=6)
        self.strength_note = tk.StringVar(value="Tone change: —")
        tk.Label(sframe, textvariable=self.strength_note, bg=CARD, fg=MUTED,
                 font=("Segoe UI", 9), wraplength=350, justify="left").pack(anchor="w")

        levels = BubbleCard(right, width=392, height=114, bg=BG)
        levels.pack(anchor="n")
        mframe = levels.frame
        card_title(mframe, "Levels").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        tk.Label(mframe, text="Mic in", bg=CARD, fg=INK, width=9, anchor="e",
                 font=("Segoe UI", 9, "bold")).grid(row=1, column=0, sticky="e", padx=(2, 6), pady=3)
        self.in_meter_bar = MeterBar(mframe, width=200, height=16, color=TEAL, bg=CARD)
        self.in_meter_bar.grid(row=1, column=1, sticky="w", pady=3)
        tk.Label(mframe, text="Voice out", bg=CARD, fg=INK, width=9, anchor="e",
                 font=("Segoe UI", 9, "bold")).grid(row=2, column=0, sticky="e", padx=(2, 6), pady=3)
        self.out_meter_bar = MeterBar(mframe, width=200, height=16, color=PINK, bg=CARD)
        self.out_meter_bar.grid(row=2, column=1, sticky="w", pady=3)
        tk.Label(mframe, text="If Mic in hits the red, lower Mic gain.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9)).grid(row=3, column=0, columnspan=2, sticky="w", pady=(3, 0))

        # ---------- transport bubble ----------
        bottom = BubbleCard(main, width=1004, height=96)
        bottom.pack(anchor="n")
        bframe = bottom.frame
        brows = tk.Frame(bframe, bg=CARD)
        brows.pack(fill="x", pady=(0, 4))
        self.start_btn = PillButton(brows, "Start voice changer", width=200, height=42,
                                    command=self.start, fill=GREEN, fg="white",
                                    active_fill=GREEN, font_size=12, bg=CARD)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = PillButton(brows, "Stop", width=105, height=42,
                                   command=self.stop, fill="#FFE3E6", fg="#B03030",
                                   active_fill=RED, font_size=12, bg=CARD)
        self.stop_btn.pack(side="left", padx=4)
        self.rec_btn = PillButton(brows, "Record voice (WAV)", width=205, height=42,
                                  command=lambda: self.toggle_recording("wav"),
                                  fill="#FFE9BD", fg="#8A5A00",
                                  active_fill=AMBER, font_size=12, bg=CARD)
        self.rec_btn.pack(side="left", padx=4)
        self.telegram_btn = PillButton(brows, "Telegram voice (.ogg)", width=235, height=42,
                                       command=lambda: self.toggle_recording("telegram"),
                                       fill=VIOLET, fg="white", active_fill=VIOLET,
                                       font_size=12, bg=CARD)
        self.telegram_btn.pack(side="left", padx=4)
        self.folder_btn = PillButton(brows, "Open recordings", width=180, height=42,
                                     command=self.open_recordings_folder,
                                     fill="#E6EEFF", fg=INK, active_fill="#B9CCF5",
                                     font_size=12, bg=CARD)
        self.folder_btn.pack(side="left", padx=4)
        tk.Label(bframe, text="Telegram voice: Start → Telegram voice (.ogg) → speak → press again. "
                              "The file appears in recordings — drag it into your Telegram chat. "
                              "Headphones recommended.",
                 bg=CARD, fg=MUTED, font=("Segoe UI", 9), wraplength=960, justify="left"
                 ).pack(anchor="w")
        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(bframe, textvariable=self.status_var, bg=CARD, fg=INK,
                 font=("Segoe UI", 10, "bold"), wraplength=960, justify="left"
                 ).pack(anchor="w", pady=(2, 0))

        self.refresh_devices()
        self.apply_preset("Deep Man")
        self._poll_meters()
        self._set_running_ui(False)
        self.status_var.set("Ready — Deep Man tone loaded. Pick devices, press Start, use headphones.")

    # ----- helpers -------------------------------------------------------
    def _on_param_change(self, key):
        value = float(self.vars[key].get())
        self.value_vars[key].set(format_param(key, value))
        self.engine.set_params(**{key: value})
        if not self._applying_preset and self.active_preset is not None:
            self._set_active_preset(None)
        self._update_strength()

    def current_params(self):
        return {k: float(v.get()) for k, v in self.vars.items()}

    def _update_strength(self):
        if not hasattr(self, "strength_var"):
            return
        score = tone_change_score(self.current_params())
        self.strength_var.set(f"{score}%")
        self.strength_meter.set_level(score / 100.0)
        if score >= 65:
            note = "Strong new tone — speech stays clear and easy to understand."
        elif score >= 45:
            note = "Noticeable new voice — every word stays clear."
        elif score >= 25:
            note = "Moderate tone shift — close to natural, still clear."
        else:
            note = "Subtle — very close to your natural voice. Raise Pitch/Formant for a bigger change."
        self.strength_note.set(note)

    def _set_active_preset(self, name):
        self.active_preset = name
        for btn_name, btn in self.preset_buttons.items():
            btn.set_active(btn_name == name)

    def apply_preset(self, name):
        vals = PRESETS[name]
        self._applying_preset = True
        try:
            for k, v in vals.items():
                if k in self.vars:
                    self.vars[k].set(float(v))
            self.engine.set_params(**{k: float(v) for k, v in vals.items() if k in self.vars})
        finally:
            self._applying_preset = False
        self._set_active_preset(name)
        self._update_strength()
        self.status_var.set(f"Profile active: {name} — a different voice, with every word still clear.")

    def refresh_devices(self):
        from tkinter import messagebox
        if sd is None:
            messagebox.showerror("Missing library", "sounddevice is not installed. Run install.bat first.")
            return
        try:
            devs = sd.query_devices()
        except Exception as exc:
            self.status_var.set(f"Could not list audio devices: {exc}")
            return
        in_map, out_map = {}, {}
        in_labels, out_labels = [], []
        default_in = default_out = None
        try:
            di, do = sd.default.device
        except Exception:
            di = do = None
        for i, d in enumerate(devs):
            label = f"{i}: {d['name']}"
            if d["max_input_channels"] > 0:
                in_map[label] = i
                in_labels.append(label)
                if i == di:
                    default_in = label
            if d["max_output_channels"] > 0:
                out_map[label] = i
                out_labels.append(label)
                if i == do:
                    default_out = label
        self.device_maps = {"in": in_map, "out": out_map}
        self.in_combo["values"] = in_labels
        self.out_combo["values"] = out_labels
        if default_in or in_labels:
            self.in_var.set(default_in or in_labels[0])
        if default_out or out_labels:
            self.out_var.set(default_out or out_labels[0])

    def _selected_device(self, which):
        text = self.in_var.get() if which == "in" else self.out_var.get()
        return self.device_maps[which].get(text)

    def _reset_rec_buttons(self):
        self.rec_btn.set_text("Record voice (WAV)")
        self.telegram_btn.set_text("Telegram voice (.ogg)")
        running = self.engine.is_running
        self.rec_btn.set_state("normal" if running else "disabled")
        self.telegram_btn.set_state("normal" if running else "disabled")

    def _set_running_ui(self, running):
        self.start_btn.set_state("disabled" if running else "normal")
        self.stop_btn.set_state("normal" if running else "disabled")
        self.rec_btn.set_state("normal" if running else "disabled")
        self.telegram_btn.set_state("normal" if running else "disabled")
        self.in_combo.configure(state="disabled" if running else "readonly")
        self.out_combo.configure(state="disabled" if running else "readonly")

    def start(self):
        from tkinter import messagebox
        if self.engine.is_running:
            return
        in_dev = self._selected_device("in")
        out_dev = self._selected_device("out")
        if in_dev is None or out_dev is None:
            messagebox.showerror("No device", "Please select a microphone and an output device.")
            return
        self.status_var.set("Starting…")
        self.root.update_idletasks()
        try:
            self.engine.start(self.current_params(), in_dev, out_dev)
        except Exception as exc:
            messagebox.showerror("Audio error", str(exc))
            self.status_var.set("Could not start. Check devices / close other audio apps.")
            return
        self._set_running_ui(True)
        self.status_var.set(f"Live — speaking in your new tone "
                            f"({self.engine.sample_rate} Hz). Use headphones!")

    def stop(self):
        if self.recording:
            self._finish_recording(save=True)
        self.engine.stop()
        self._set_running_ui(False)
        self.status_var.set("Stopped.")

    def toggle_recording(self, mode="wav"):
        if not self.engine.is_running or self.engine.processor is None:
            return
        if not self.recording:
            self.engine.processor.start_recording()
            self.recording = True
            self.recording_mode = mode
            if mode == "telegram":
                self.telegram_btn.set_text("Stop and save (.ogg)")
                self.rec_btn.set_state("disabled")
                self.status_var.set("Recording Telegram voice… speak now, then press the violet button again.")
            else:
                self.rec_btn.set_text("Stop and save recording")
                self.telegram_btn.set_state("disabled")
                self.status_var.set("Recording your changed voice locally…")
        else:
            self._finish_recording(save=True)

    def open_recordings_folder(self):
        folder = os.path.join(APP_DIR, "recordings")
        os.makedirs(folder, exist_ok=True)
        try:
            os.startfile(folder)
        except Exception:
            pass
        self.status_var.set(f"Recordings folder: {folder}")

    def _finish_recording(self, save=True):
        mode = getattr(self, "recording_mode", "wav")
        self.recording = False
        data = self.engine.processor.stop_recording() if self.engine.processor else np.zeros(0)
        self._reset_rec_buttons()
        if not save or len(data) == 0:
            self.status_var.set("Recording discarded (nothing captured).")
            return
        folder = os.path.join(APP_DIR, "recordings")
        os.makedirs(folder, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if mode == "telegram":
            ogg_path = os.path.join(folder, f"telegram_voice_{stamp}.ogg")
            path, kind = save_telegram_voice(ogg_path, data, self.engine.sample_rate)
            self.status_var.set(f"Saved {kind}: {path} — drag it into your Telegram chat "
                                f"(it arrives as a voice message).")
            try:
                os.startfile(folder)
            except Exception:
                pass
        else:
            name = f"voice_{stamp}.wav"
            path = save_wav(os.path.join(folder, name), data, self.engine.sample_rate)
            self.status_var.set(f"Saved recording: {path}")

    def _poll_meters(self):
        proc = self.engine.processor
        if proc is not None and self.engine.is_running:
            self.in_meter_bar.set_level(proc.in_level)
            self.out_meter_bar.set_level(proc.out_level)
        else:
            self.in_meter_bar.set_level(0.0)
            self.out_meter_bar.set_level(0.0)
        self.root.after(100, self._poll_meters)



def run_gui():
    import tkinter as tk
    from tkinter import messagebox
    if sd is None:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Missing library",
            "The free 'sounddevice' library is not installed.\n\nRun install.bat (or: pip install sounddevice numpy) and try again.",
        )
        return 1
    root = tk.Tk()
    app = VoiceChangerApp(root)
    try:
        root.mainloop()
    finally:
        try:
            app.engine.stop()
        except Exception:
            pass
    return 0


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def run_cli(args):
    if sd is None:
        print("sounddevice is not installed. Run: pip install sounddevice numpy")
        return 1
    params = dict(PARAM_DEFAULTS)
    if args.preset:
        params.update(PRESETS[args.preset])
    for key in ("pitch", "formant", "chaos", "detune", "noise_mask", "echo",
                "echo_time", "reverb", "robot", "chorus", "telephone",
                "distortion", "gate", "input_gain", "volume"):
        val = getattr(args, key, None)
        if val is not None:
            params[key] = val
    engine = AudioEngine()
    print("Starting live voice changer (Ctrl+C to stop)...")
    try:
        engine.start(params, args.input_device, args.output_device)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1
    print(f"Running at {engine.sample_rate} Hz, {engine.channels} channel(s). Speak now!")
    try:
        if args.duration and args.duration > 0:
            time.sleep(args.duration)
        else:
            while True:
                time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        engine.stop()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Live Voice Changer (100% local & free)")
    parser.add_argument("--cli", action="store_true", help="run in console instead of the GUI")
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    parser.add_argument("--input-device", type=int, default=None)
    parser.add_argument("--output-device", type=int, default=None)
    parser.add_argument("--duration", type=float, default=0, help="seconds to run in CLI mode (0 = until Ctrl+C)")
    parser.add_argument("--pitch", type=float, default=None)
    parser.add_argument("--formant", type=float, default=None)
    parser.add_argument("--chaos", type=float, default=None)
    parser.add_argument("--detune", type=float, default=None)
    parser.add_argument("--noise-mask", type=float, default=None, dest="noise_mask")
    parser.add_argument("--echo", type=float, default=None)
    parser.add_argument("--echo-time", type=float, default=None, dest="echo_time")
    parser.add_argument("--reverb", type=float, default=None)
    parser.add_argument("--robot", type=float, default=None)
    parser.add_argument("--chorus", type=float, default=None)
    parser.add_argument("--telephone", type=float, default=None)
    parser.add_argument("--distortion", type=float, default=None)
    parser.add_argument("--gate", type=float, default=None)
    parser.add_argument("--input-gain", type=float, default=None, dest="input_gain")
    parser.add_argument("--volume", type=float, default=None)
    args = parser.parse_args(argv)

    if args.list_devices:
        if sd is None:
            print("sounddevice is not installed. Run: pip install sounddevice numpy")
            return 1
        for line in list_devices():
            print(line)
        return 0
    if args.cli:
        return run_cli(args)
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
