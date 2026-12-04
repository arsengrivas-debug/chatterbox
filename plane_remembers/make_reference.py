"""Make a ~15 s narrator reference clip with Kokoro (Apache-2.0, voice bm_george).
No real person's recording is used: the reference is itself synthetic and licensed.
Usage: python make_reference.py <kokoro.onnx> <voices.bin> <out.wav>"""
import sys, numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
onnx, voices, out = sys.argv[1:4]
k = Kokoro(onnx, voices)
# Original text, calm and even, written for this reference only.
text = ("The morning was grey, and the field was quiet. I waited by the hangar, as I always did. "
        "Engines were checked, fuel was measured, and nobody spoke more than they had to. "
        "It was an ordinary day. Most days are, until they are not.")
s, sr = k.create(text, voice="bm_george", speed=0.88, lang="en-gb")
sf.write(out, s, sr)
print(f"reference: {out} {len(s)/sr:.1f}s")
