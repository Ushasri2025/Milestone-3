"""
summarizer.py
HuggingFace BART/T5 summarizer wrapper + LLaMA generic API wrapper.
Includes function to preserve speaker structure if desired.
"""

from transformers import pipeline
from typing import List
import os
import math

# HuggingFace summarizer (BART)
HF_MODEL = os.environ.get("HF_SUMMARIZER_MODEL", "facebook/bart-large-cnn")
print(f"[summarizer] loading HF summarizer model {HF_MODEL}")
SUMMARIZER = pipeline("summarization", model=HF_MODEL, device=0 if (os.environ.get("USE_CUDA","0")=="1") else -1)

def chunk_text(text: str, max_tokens=800) -> List[str]:
    """
    Simple chunker based on words (not token counts).
    For production, use tokenizer to chunk by tokens.
    """
    words = text.split()
    if len(words) <= max_tokens:
        return [text]
    chunks = []
    for i in range(0, len(words), max_tokens):
        chunks.append(" ".join(words[i:i+max_tokens]))
    return chunks


def hf_summarize(text: str, max_length=200, min_length=40) -> str:
    """
    Summarize text via HF pipeline; handle chunking for long inputs.
    """
    chunks = chunk_text(text, max_tokens=800)
    summaries = []
    for c in chunks:
        o = SUMMARIZER(c, max_length=max_length, min_length=min_length, do_sample=False)
        summaries.append(o[0]["summary_text"].strip())
    if len(summaries) == 1:
        return summaries[0]
    # hierarchical: summarize concatenated summaries
    joined = " ".join(summaries)
    final = SUMMARIZER(joined, max_length=max_length, min_length=min_length, do_sample=False)[0]["summary_text"]
    return final


def preserve_speaker_format_and_summarize(turns: List[dict], model="hf", **kwargs) -> str:
    """
    turns: [{"speaker": "SPEAKER_00", "text": "..."}]
    Build a single prompt that preserves speaker labels then summarize.
    """
    transcript = []
    for t in turns:
        speaker = t.get("speaker", "Unknown")
        text = t.get("text", "")
        transcript.append(f"[{speaker}]: {text}")
    full = "\n".join(transcript)
    if model == "hf":
        return hf_summarize(full, **kwargs)
    else:
        # placeholder for LLaMA or other summarizers
        raise NotImplementedError("Other model wrappers not implemented in this file.")


# Generic LLaMA / external inference wrapper (simple)
def llama_api_summarize(prompt: str, endpoint: str, api_key: str, max_tokens=512, temperature=0.0) -> str:
    import requests, json
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature}
    r = requests.post(endpoint, json=body, headers=headers, timeout=60)
    r.raise_for_status()
    data = r.json()
    # adapt to your provider's response shape:
    return data.get("text") or data.get("generated_text") or data.get("summary") or ""


if __name__ == "__main__":
    import argparse, json
    p = argparse.ArgumentParser()
    p.add_argument("--turns", default="turns.json", help="JSON with turns list")
    p.add_argument("--out", default="summary.txt")
    args = p.parse_args()
    with open(args.turns, "r", encoding="utf-8") as f:
        turns = json.load(f)
    summary = preserve_speaker_format_and_summarize(turns)
    with open(args.out, "w", encoding="utf-8") as fo:
        fo.write(summary)
    print(f"[summarizer] wrote summary to {args.out}")
