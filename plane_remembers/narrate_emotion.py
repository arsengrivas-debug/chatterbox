"""Emotional narration with the original Chatterbox model (it supports exaggeration and cfg per line).
Script file: TSV lines "exaggeration<TAB>cfg<TAB>pause_after<TAB>text" (# = comment).
Makes --takes takes per line and keeps the one closest to --wpm (best of N cuts robotic or rushed reads).
Usage: python narrate_emotion.py --script EP01_v6_emotion.tsv --ref narrator_ref.wav --out out_v6 [--only 29,47]"""
import argparse, os, time, csv, random, numpy as np, torch, torchaudio as ta, torchaudio.functional as AF, pyloudnorm as pyln
p = argparse.ArgumentParser()
p.add_argument("--script", required=True); p.add_argument("--ref", required=True); p.add_argument("--out", required=True)
p.add_argument("--takes", type=int, default=2); p.add_argument("--wpm", type=float, default=140)
p.add_argument("--temperature", type=float, default=0.75); p.add_argument("--lufs", type=float, default=-18)
p.add_argument("--only", default="", help="comma list of 0-based line numbers to redo")
a = p.parse_args()
torch.set_num_threads(os.cpu_count() or 4)
from chatterbox.tts import ChatterboxTTS
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
t0 = time.time(); m = ChatterboxTTS.from_pretrained(device=dev); print(f"load {time.time()-t0:.0f}s")
rows = [l.rstrip("\n").split("\t", 3) for l in open(a.script, encoding="utf-8") if l.strip() and not l.startswith("#")]
only = {int(x) for x in a.only.split(",") if x.strip()}
meter = pyln.Meter(m.sr)
def master(w):
    w = AF.highpass_biquad(w, m.sr, 70.0)              # remove rumble
    w = AF.equalizer_biquad(w, m.sr, 3000.0, 3.0, -2.0)  # soften the slightly metallic TTS presence band
    x = w.squeeze(0).numpy()
    try: x = pyln.normalize.loudness(x, meter.integrated_loudness(x), a.lufs)
    except Exception: pass
    x = np.clip(x, -0.97, 0.97)
    n = int(0.01 * m.sr); x[:n] *= np.linspace(0, 1, n); x[-n:] *= np.linspace(1, 0, n)  # no clicks
    return torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
log, last_cond = [], None
for i, (e, c, pause, text) in enumerate(rows):
    path = os.path.join(a.out, f"line_{i:02d}.wav")
    if only and i not in only: continue
    e, c = float(e), float(c)
    if last_cond != e: m.prepare_conditionals(a.ref, exaggeration=e); last_cond = e
    words = len(text.split()); best = None; t = time.time()
    for k in range(a.takes):
        torch.manual_seed(1000 * i + k); random.seed(1000 * i + k)
        w = m.generate(text, exaggeration=e, cfg_weight=c, temperature=a.temperature)
        d = w.shape[-1] / m.sr; wpm = words / d * 60
        score = abs(wpm - a.wpm) if words >= 4 else 0  # one-word lines: any take is fine
        if best is None or score < best[0]: best = (score, w, d, wpm)
    _, w, d, wpm = best; g = time.time() - t
    ta.save(path, master(w), m.sr)
    log.append([i, f"{d:.2f}", f"{wpm:.0f}", f"{g:.1f}", e, c, text]); print(f"line_{i:02d} {d:.1f}s {wpm:.0f}wpm gen {g:.0f}s")
# joined preview with the script's pauses
parts = []
for i, (_, _, pause, _) in enumerate(rows):
    f = os.path.join(a.out, f"line_{i:02d}.wav")
    if os.path.exists(f):
        w, sr = ta.load(f); parts += [w, torch.zeros(1, int(sr * float(pause)))]
if parts: ta.save(os.path.join(a.out, "joined_v6.wav"), torch.cat(parts, 1), m.sr)
name = "timings_redo.csv" if only else "timings.csv"
with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["line_0based", "audio_s", "wpm", "gen_s", "exaggeration", "cfg", "text"]] + log)
print(f"SUMMARY lines={len(log)} total_gen={sum(float(r[3]) for r in log):.0f}s audio={sum(float(r[1]) for r in log):.0f}s")
