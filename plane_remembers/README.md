# The Plane Remembers: narration with Chatterbox (CPU, Windows)

Light setup for a laptop without a strong GPU. Uses Chatterbox **Nano** (110M) by default.

Voice: a calm British male reference clip is made with Kokoro (`bm_george`, Apache-2.0),
so no real person's recording is cloned. Chatterbox then speaks in that voice.

## One-time setup (PowerShell, in this repo folder)

```powershell
py -3.11 -m venv .venv            # Python 3.11 recommended
.\.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e .
pip install kokoro-onnx soundfile
# Kokoro files (for the reference clip only), from github.com/thewh1teagle/kokoro-onnx releases:
#   kokoro-v1.0.int8.onnx and voices-v1.0.bin  -> plane_remembers\voices\
python plane_remembers\make_reference.py plane_remembers\voices\kokoro-v1.0.int8.onnx plane_remembers\voices\voices-v1.0.bin plane_remembers\narrator_ref.wav
```

## Generate

```powershell
python plane_remembers\narrate.py --model nano --lines plane_remembers\test_lines.txt --ref plane_remembers\narrator_ref.wav --out plane_remembers\out_nano
```

One wav per line (redo a single line easily), one joined wav, and `timings.csv` with speed per line.
`--model turbo` is better quality but slower; `--model original` allows `--exaggeration` (calmer when lower).

Every Chatterbox file carries an inaudible Perth watermark. Label the voice as synthetic when uploading to YouTube.
