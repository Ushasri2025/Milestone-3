"""
evaluate.py
Compute DER using pyannote.metrics and compute ROUGE score for summaries.
For DER you need a reference annotation (ground truth) in pyannote Annotation format.
"""

from pyannote.metrics.diarization import DiarizationErrorRate
from rouge_score import rouge_scorer
from pyannote.core import Annotation
import json

def compute_der(reference: Annotation, hypothesis: Annotation, collar=0.0, skip_overlap=False) -> float:
    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    der = metric(reference, hypothesis)
    return float(der)

def compute_rouge(reference: str, prediction: str):
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    # return dict with fmeasure values
    return {k: {"precision": v.precision, "recall": v.recall, "fmeasure": v.fmeasure} for k, v in scores.items()}

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--ref_sum", help="reference summary file (text)")
    p.add_argument("--hyp_sum", help="hypothesis summary file (text)")
    args = p.parse_args()
    if args.ref_sum and args.hyp_sum:
        r = open(args.ref_sum, "r", encoding="utf-8").read()
        h = open(args.hyp_sum, "r", encoding="utf-8").read()
        scores = compute_rouge(r, h)
        print("ROUGE scores:", json.dumps(scores, indent=2))
    else:
        print("Provide --ref_sum and --hyp_sum to compute ROUGE.")
