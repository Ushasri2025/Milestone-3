"""
sync.py
Assign word-level timestamps to diarization segments, collapse into turns,
and format readable transcript.
"""

from typing import List, Dict, Any
import json

def assign_speaker_to_words(segments: List[Dict[str, Any]], stt_words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    segments: [{"start":x, "end":y, "speaker":s}, ...]
    stt_words: [{"word":"Let's", "start":0.12, "end":0.50}, ...]
    returns each word annotated with speaker: {"word":..., "start":..., "end":..., "speaker":...}
    """
    if not segments:
        # all Unknown
        return [{**w, "speaker": "Unknown"} for w in stt_words]

    segments_sorted = sorted(segments, key=lambda s: s["start"])
    seg_idx = 0
    annotated = []
    for w in stt_words:
        midpoint = (w.get("start", 0.0) + w.get("end", 0.0)) / 2.0
        # advance seg_idx if midpoint beyond current segment
        while seg_idx + 1 < len(segments_sorted) and midpoint > segments_sorted[seg_idx]["end"]:
            seg_idx += 1
        s = segments_sorted[seg_idx]
        speaker = None
        if s["start"] <= midpoint <= s["end"]:
            speaker = s["speaker"]
        else:
            # check neighbors
            if seg_idx > 0 and segments_sorted[seg_idx-1]["start"] <= midpoint <= segments_sorted[seg_idx-1]["end"]:
                speaker = segments_sorted[seg_idx-1]["speaker"]
            elif seg_idx+1 < len(segments_sorted) and segments_sorted[seg_idx+1]["start"] <= midpoint <= segments_sorted[seg_idx+1]["end"]:
                speaker = segments_sorted[seg_idx+1]["speaker"]
            else:
                # fallback to last annotated speaker or Unknown
                speaker = annotated[-1]["speaker"] if annotated else "Unknown"
        wcopy = dict(w)
        wcopy["speaker"] = speaker
        annotated.append(wcopy)
    return annotated


def words_to_diarized_transcript(annotated_words: List[Dict[str, Any]], gap_threshold=1.0) -> List[Dict[str, Any]]:
    """
    Collapse consecutive words by same speaker into turns.
    gap_threshold: seconds allowed between words to still collapse into same turn.
    returns list of turns: [{"speaker":..., "start":..., "end":..., "text": "..."}]
    """
    turns = []
    if not annotated_words:
        return turns
    cur = {
        "speaker": annotated_words[0]["speaker"],
        "start": annotated_words[0].get("start", 0.0),
        "end": annotated_words[0].get("end", 0.0),
        "text": annotated_words[0]["word"]
    }
    for w in annotated_words[1:]:
        if w["speaker"] == cur["speaker"] and w.get("start", 0.0) - cur["end"] <= gap_threshold:
            cur["end"] = w.get("end", cur["end"])
            cur["text"] += " " + w["word"]
        else:
            turns.append(cur)
            cur = {"speaker": w["speaker"], "start": w.get("start", 0.0), "end": w.get("end", 0.0), "text": w["word"]}
    turns.append(cur)
    return turns


def format_readable_transcript(turns: List[Dict[str, Any]]) -> str:
    """
    Map speaker labels to friendly names Speaker 1, Speaker 2...
    and return a plain text transcript.
    """
    speaker_map = {}
    idx = 1
    lines = []
    for t in turns:
        lbl = t["speaker"]
        if lbl not in speaker_map:
            speaker_map[lbl] = f"Speaker {idx}"
            idx += 1
        lines.append(f"[{speaker_map[lbl]}]: {t['text']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--segments", default="diar_segments.json")
    p.add_argument("--words", default="stt_words.json")
    p.add_argument("--out", default="diarized_transcript.txt")
    args = p.parse_args()
    with open(args.segments, "r", encoding="utf-8") as f:
        segments = json.load(f)
    with open(args.words, "r", encoding="utf-8") as f:
        words = json.load(f)
    annotated = assign_speaker_to_words(segments, words)
    turns = words_to_diarized_transcript(annotated)
    readable = format_readable_transcript(turns)
    with open(args.out, "w", encoding="utf-8") as fo:
        fo.write(readable)
    print(f"[sync] wrote diarized transcript to {args.out}")
