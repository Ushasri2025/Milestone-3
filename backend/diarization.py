"""
diarization.py
Run pyannote.audio speaker diarization and convert to simple segments list.
"""

from pyannote.audio import Pipeline
from pyannote.core import Annotation
from typing import List, Dict, Any
import os

# Load pipeline *once*. Replace model id if you have a private/fine-tuned model.
# Note: If model requires authentication, ensure HF_TOKEN is set in env.
# e.g., export HUGGINGFACE_HUB_TOKEN="your_token"
DIARIZATION_MODEL = os.environ.get("PYANNOTE_MODEL", "pyannote/speaker-diarization")

print(f"[diarization] Loading pyannote pipeline: {DIARIZATION_MODEL} (this may take a while)")
PIPELINE = Pipeline.from_pretrained(DIARIZATION_MODEL)  # load at import time


def diarize_wav(wav_path: str) -> Annotation:
    """
    Run pyannote.audio pipeline on wav_path and return pyannote.core.Annotation
    """
    diarization = PIPELINE(wav_path)
    return diarization


def diarization_to_segments(diarization: Annotation) -> List[Dict[str, Any]]:
    """
    Convert pyannote Annotation to list of dict segments:
      [{"start": float, "end": float, "speaker": "SPEAKER_00"}, ...]
    """
    segments = []
    # itertracks yields (segment, track, label)
    for segment, track, label in diarization.itertracks(yield_label=True):
        segments.append({"start": float(segment.start), "end": float(segment.end), "speaker": str(label)})
    segments.sort(key=lambda x: x["start"])
    return segments


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("wav", help="Input wav file")
    p.add_argument("--out", default="diar_segments.json", help="Output JSON file")
    args = p.parse_args()
    ann = diarize_wav(args.wav)
    segs = diarization_to_segments(ann)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(segs, f, indent=2)
    print(f"[diarization] wrote {len(segs)} segments to {args.out}")
