from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from bert_score import score as bert_score
import evaluate
import numpy as np

def compute_bleu_scores(preds, refs):
    smooth = SmoothingFunction().method1
    bleu1, bleu2, bleu3, bleu4 = [], [], [], []
    for pred, ref in zip(preds, refs):
        pred_tokens = pred.split()
        ref_tokens = [ref.split()]
        bleu1.append(sentence_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth))
        bleu2.append(sentence_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth))
        bleu3.append(sentence_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smooth))
        bleu4.append(sentence_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth))
    return {
        "BLEU-1": sum(bleu1)/len(bleu1),
        "BLEU-2": sum(bleu2)/len(bleu2),
        "BLEU-3": sum(bleu3)/len(bleu3),
        "BLEU-4": sum(bleu4)/len(bleu4),
    }

def compute_bert_score(preds, refs, model_type='bert-base-uncased'):
    P, R, F1 = bert_score(preds, refs, model_type=model_type, lang='en', verbose=False)
    return {
        "BERTScore_P": P.mean().item(),
        "BERTScore_R": R.mean().item(),
        "BERTScore_F1": F1.mean().item()
    }

rouge_metric = evaluate.load("rouge")
meteor_metric = evaluate.load("meteor")

def compute_rouge(preds, refs):
    results = rouge_metric.compute(predictions=preds, references=refs)
    return {
        "ROUGE-1-F1": results["rouge1"],
        "ROUGE-2-F1": results["rouge2"],
        "ROUGE-L-F1": results["rougeL"]
    }

def compute_meteor(preds, refs):
    score = meteor_metric.compute(predictions=preds, references=refs)
    return {"METEOR": score["meteor"]}


def evaluate_all_metrics(preds, refs):
    results = {}
    results.update(compute_bleu_scores(preds, refs))
    results.update(compute_bert_score(preds, refs))
    results.update(compute_rouge(preds, refs))
    results.update(compute_meteor(preds, refs))
    return results
