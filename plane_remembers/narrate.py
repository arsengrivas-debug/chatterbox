"""Generate narration line by line with Chatterbox and report speed.
Usage: python narrate.py --model nano|turbo|original --lines test_lines.txt --ref ref.wav --out out_dir
Each line -> its own wav (easy to redo one line), plus one joined wav with pauses."""
import argparse, time, os, csv, torch, torchaudio as ta
p = argparse.ArgumentParser()
p.add_argument("--model", default="nano", choices=["nano", "turbo", "original"])
p.add_argument("--lines", required=True); p.add_argument("--ref", default=None)
p.add_argument("--out", required=True); p.add_argument("--pause", type=float, default=0.7)
p.add_argument("--temperature", type=float, default=0.7)
p.add_argument("--exaggeration", type=float, default=0.35)  # original model only: lower = calmer
p.add_argument("--cfg", type=float, default=0.4)            # original model only: lower = slower
p.add_argument("--film-names", action="store_true")  # line_00.wav, line_01.wav ... (film tool naming)
a = p.parse_args()
torch.set_num_threads(os.cpu_count() or 4)
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
t0 = time.time()
if a.model == "original":
    from chatterbox.tts import ChatterboxTTS
    m = ChatterboxTTS.from_pretrained(device=dev)
else:
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    m = ChatterboxTurboTTS.from_pretrained(device=dev, nano=(a.model == "nano"))
load = time.time() - t0
if a.ref:
    if a.model == "original":
        m.prepare_conditionals(a.ref, exaggeration=a.exaggeration)
    else:
        m.prepare_conditionals(a.ref)
lines = [l.strip() for l in open(a.lines, encoding="utf-8") if l.strip()]
rows, parts, gen_total, audio_total = [], [], 0.0, 0.0
gap = torch.zeros(1, int(m.sr * a.pause))
for i, text in enumerate(lines, 1):
    t = time.time()
    if a.model == "original":
        w = m.generate(text, exaggeration=a.exaggeration, cfg_weight=a.cfg, temperature=a.temperature)
    else:
        w = m.generate(text, temperature=a.temperature)
    g = time.time() - t; d = w.shape[-1] / m.sr
    gen_total += g; audio_total += d
    ta.save(os.path.join(a.out, (f"line_{i-1:02d}.wav" if a.film_names else f"line_{i:03d}.wav")), w, m.sr)
    parts += [w, gap]
    words = len(text.split())
    rows.append([i, f"{d:.2f}", f"{g:.2f}", f"{g/d:.2f}", f"{words/d*60:.0f}", text])
    print(f"line {i}: {d:.1f}s audio in {g:.1f}s (x{g/d:.2f}), {words/d*60:.0f} wpm")
ta.save(os.path.join(a.out, f"joined_{a.model}.wav"), torch.cat(parts, dim=1), m.sr)
with open(os.path.join(a.out, "timings.csv"), "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["line", "audio_s", "gen_s", "gen_per_audio_s", "wpm", "text"]] + rows)
print(f"SUMMARY model={a.model} device={dev} load={load:.0f}s audio={audio_total:.1f}s gen={gen_total:.1f}s "
      f"ratio={gen_total/audio_total:.2f} (seconds of compute per second of speech)")
