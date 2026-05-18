import re
from collections import Counter

def normalize_text(s):
    """Lowercase, remove punctuation, and extra whitespace."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = " ".join(s.split())
    return s

def exact_match(pred, ref):
    return int(normalize_text(pred) == normalize_text(ref))

def f1_score(pred, ref):
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    
    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return int(pred_tokens == ref_tokens)
    
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    
    if num_same == 0:
        return 0.0
    
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1