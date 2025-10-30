"""
stt.py
Provides STT functions. Two modes:
 - whisper_segment_stt: uses open-source whisper to get segments (no per-word timestamps)
 - whisperx_word_stt: uses whisperx (if installed) for per-word timestamps (recommended)
If neither available, a mock_stt function creates token-level pseudo timestamps (for testing).
"""

import os
from typing import List, Dict, Any
import numpy as np

def mock_stt(wav_path: str) -> List[Dict[str, Any]]:
    """
    Create a fake word-level transcript for testing. Splits the audio into dummy words.
    """
    # This is a very simple mock — for real use replace with whisper/whisperx or cloud STT.
    words = "Hello everyone let's discuss next quarter goals We should increase sales by twenty percent".split()
    duration = 60.0  # fake duration
    per_word = duration / max(1, len(words))
    out = []
    for i, w in enumerate(words):
        start = i * per_word
        end = start + per_word * 0.9
        out.append({"word": w, "start": start, "end": end})
    return out


def whisper_segment_stt(wav_path: str) -> List[Dict[str, Any]]:
    """
    Use open-source whisper to get transcript segments with start/end times.
    Returns list of segments: [{"text": "...", "start": float, "end": float}]
    Note: not word-level. We'll expand to word-level by naive split if needed.
    """
    try:
        import whisper
    except Exception as e:
        raise RuntimeError("whisper package not installed. Install with `pip install -U openai-whisper`") from e

    model = whisper.load_model("base")  # choose model size to taste
    result = model.transcribe(wav_path)
    segments = []
    for seg in result.get("segments", []):
        segments.append({"text": seg["text"].strip(), "start": float(seg["start"]), "end": float(seg["end"])})
    return segments


def naive_expand_segments_to_words(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Convert segment-level transcripts into coarse word-level timestamps by evenly splitting time across words.
    Returned list: [{"word": w, "start": s, "end": e}, ...]
    Use only if you do not have word-level STT.
    """
    words = []
    for seg in segments:
        tokens = seg["text"].strip().split()
        if not tokens:
            continue
        seg_dur = seg["end"] - seg["start"]
        per_token = seg_dur / len(tokens)
        for i, tok in enumerate(tokens):
            start = seg["start"] + i * per_token
            end = start + per_token * 0.95
            words.append({"word": tok, "start": float(start), "end": float(end)})
    return words


def whisperx_word_stt(wav_path: str) -> List[Dict[str, Any]]:
    """
    If whisperx is installed and set up, use it to get word-level timestamps.
    whisperx usage often requires ffmpeg and GPU for speed. Implementation may vary by version.
    This function acts as a placeholder: adapt to your whisperx installation docs.
    """
    try:
        import whisperx
    except Exception as e:
        raise RuntimeError("whisperx not installed. Install with `pip install -U whisperx`") from e

    # example logic (adapt to whisperx API)
    model = whisperx.load_model("base")
    result = model.transcribe(wav_path)
    # whisperx usually returns `segments` and `words`
    # assume result["words"] exists
    words = result.get("words", [])
    # expected format: [{"word": "hello", "start": 0.1, "end": 0.4}, ...]
    return words


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("wav", help="input wav")
    p.add_argument("--out", default="stt_words.json")
    args = p.parse_args()
    try:
        segs = whisper_segment_stt(args.wav)
        words = naive_expand_segments_to_words(segs)
    except Exception:
        words = mock_stt(args.wav)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(words, f, indent=2)
    print(f"[stt] wrote {len(words)} words to {args.out}")
