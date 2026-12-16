# 🎙️ VoiceMask — Real-Time Voice Changer

[![CI](https://github.com/Abolfazl-Arzandi/voice-changer/actions/workflows/ci.yml/badge.svg)](https://github.com/Abolfazl-Arzandi/voice-changer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)]()

A fully local, free desktop app (Python) that changes your **voice tone and character in real time** — deep, chipmunk, old man, robot — while every word stays perfectly clear and intelligible. All processing happens on your own machine: no account, no API keys, no audio ever leaves your computer.

> 📖 نسخه‌ی فارسی: [README_FA.md](README_FA.md)

> Honest note: a convincing tone change stops casual listeners from recognizing you, but someone who knows you very well may still guess from your speaking patterns. Content and delivery matter too.

## ▶️ Run

1. Double-click `install.bat` (first time only — installs the free `numpy` / `sounddevice` libraries).
2. Double-click `run.bat`.
3. Pick your microphone and output device (headphones!) and press **Start voice changer**. It starts with the **Deep Man** profile by default.
4. Talk — you speak with the new tone and every word is understood.

> ⚠️ Always use headphones. If speakers feed back into the microphone you'll get squeal/feedback.

## 🎛️ Voice profiles

Every profile changes the tone completely while keeping speech clear and clean — no echo, no reverb, no noise layer by default; only tone and character.

| Profile | Description |
|---|---|
| **Deep Man** | Deep masculine voice (pitch ≈ 0.72) — clear and natural; the default |
| **Chipmunk** | High and squeaky (pitch ≈ 1.55) — silly but fully understandable |
| **Old Man** | Slightly rough, aged voice with gentle distortion |
| **Robot** | Classic robot via ring modulation — clear but mechanical |
| **Alien** | High pitch + chorus — spacey |
| **Monster** | Deep growl (pitch ≈ 0.58) and rough, words still understood |
| **Radio Announcer** | Announcer voice with a 300–3400 Hz radio band |
| **Studio Voice** | Clean, warm studio tone |

Manual controls (grouped bubbles in the UI):

- **Voice tone:** pitch, formant/timbre shift, pitch wobble, robot carrier (30 Hz ring modulation)
- **Character effects:** chorus, distortion, radio band
- **Levels:** noise gate, mic gain, output volume (with automatic AGC and a soft limiter)
- **Tone change strength:** a live meter estimating how different you sound (pitch + formant + active effects); moving any slider manually unsets the exact preset

**Record voice (WAV)** saves the processed voice to the local `recordings/` folder — fully offline.

## ✈️ Send a Telegram voice message

1. Pick a profile and press **Start voice changer**.
2. Press the purple **Telegram voice (.ogg)** button and speak with your new voice.
3. Press it again — an OGG/Opus file (mono, 48 kHz — the Telegram voice-message format) is saved to `recordings/` and the folder opens automatically.
4. Drag the file into any chat — it sends as a voice bubble.

## 🎧 Live use (Discord / Telegram calls / games)

Chat apps can't hear this app directly; route it through a virtual audio cable:

1. Install the free **VB-CABLE** driver from vb-audio.com (requires one Windows restart).
2. In VoiceMask: Microphone = your real mic, Output = **CABLE Input**.
3. In Discord/Telegram/the game: microphone = **CABLE Output**.
4. In that app, set output to your real headphones so you can monitor yourself.

Now others hear your changed voice live. (For recorded voice notes, the Telegram button above is enough — no virtual cable needed.)

## 💻 CLI (optional)

```bat
python voice_changer.py --list-devices
python voice_changer.py --cli --preset "Deep Man"
python voice_changer.py --cli --pitch 0.75 --formant 0.45 --chorus 0.1
```

## 🛠️ Troubleshooting

- **Choppy audio:** close other audio apps; WASAPI on Windows gives the lowest latency.
- **Hearing yourself delayed:** normal (≈50–90 ms); reduce chorus for less latency.
- **Feedback/squeal:** disconnect speakers, use headphones, lower mic gain.
- **Microphone not found:** press Refresh devices; make sure Windows mic permission is granted (Settings > Privacy > Microphone).
- **Too loud/distorted:** the built-in AGC and soft limiter protect the output — lower Output volume.

## 🔒 Privacy & cost

- No account, no API key, no server. Internet is needed only once for `pip install` in `install.bat`.
- Everything you say is processed locally; recordings (if any) stay on your own disk in `recordings/` (git-ignored).

Built with Python + NumPy + SoundDevice (PortAudio) — all free and open source.

## 📄 License

MIT — see [LICENSE](LICENSE).
