"""
run_pipeline.py
End-to-end example that:
 - runs diarization on a wav
 - runs STT (whisper or mock)
 - synchronizes words with speakers
 - writes diarized transcript text and JSON turns
 - produces a summary via HF summarizer
"""

import argparse, json, os
from diarization import diarize_wav, diarization_to_segments
from stt import whisper_segment_stt, naive_expand_segments_to_words, mock_stt, whisperx_word_stt
from sync import assign_speaker_to_words, words_to_diarized_transcript, format_readable_transcript
from summarizer import preserve_speaker_format_and_summarize

def run_all(wav_path: str, out_dir="out", prefer_word_level=False):
    os.makedirs(out_dir, exist_ok=True)

    print("[pipeline] Diarizing...")
    diar = diarize_wav(wav_path)
    segments = diarization_to_segments(diar)
    with open(os.path.join(out_dir, "diar_segments.json"), "w", encoding="utf-8") as f:
        json.dump(segments, f, indent=2)

    print("[pipeline] Running STT...")
    words = None
    # try whisperx for word-level timestamps
    if prefer_word_level:
        try:
            words = whisperx_word_stt(wav_path)
            print("[pipeline] used whisperx for word-level timestamps")
        except Exception as e:
            print("[pipeline] whisperx failed or not installed:", e)

    if words is None:
        try:
            segs = whisper_segment_stt(wav_path)
            words = naive_expand_segments_to_words(segs)
            print("[pipeline] used whisper segments and expanded to words")
        except Exception as e:
            print("[pipeline] whisper segment STT failed; using mock STT:", e)
            words = mock_stt(wav_path)

    with open(os.path.join(out_dir, "stt_words.json"), "w", encoding="utf-8") as f:
        json.dump(words, f, indent=2)

    print("[pipeline] Syncing diarization and STT...")
    annotated = assign_speaker_to_words(segments, words)
    turns = words_to_diarized_transcript(annotated)
    # write turns JSON
    with open(os.path.join(out_dir, "turns.json"), "w", encoding="utf-8") as f:
        json.dump(turns, f, indent=2)
    # plain text transcript
    readable = format_readable_transcript(turns)
    with open(os.path.join(out_dir, "diarized_transcript.txt"), "w", encoding="utf-8") as f:
        f.write(readable)
    print("[pipeline] wrote diarized transcript and turns")

    print("[pipeline] Summarizing...")
    summary = preserve_speaker_format_and_summarize(turns)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print("[pipeline] wrote summary to", os.path.join(out_dir, "summary.txt"))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wav", help="input wav file")
    p.add_argument("--out", default="out")
    p.add_argument("--prefer_word_level", action="store_true", help="try whisperx for word timestamps")
    args = p.parse_args()
    run_all(args.wav, out_dir=args.out, prefer_word_level=args.prefer_word_level)
