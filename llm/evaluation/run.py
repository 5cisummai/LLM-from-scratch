"""Run zero-shot evaluations and summarize accuracy."""
from llm.evaluation.score import loglikelihood, perplexity
from llm.evaluation.tasks import TASKS, load_task


def best_choice(scores, lengths, normalize):
    ranked = [score / max(length, 1) if normalize else score
              for score, length in zip(scores, lengths)]
    return max(range(len(ranked)), key=ranked.__getitem__)


def evaluate_example(model, tokenizer, task, example):
    if task["kind"] == "cloze":
        total, greedy, tokens = loglikelihood(
            model, tokenizer, example["context"], example["continuation"])
        return {"acc": float(greedy), "logprob": total, "tokens": tokens}
    scores = []
    lengths = []
    for choice in example["choices"]:
        total, _, _ = loglikelihood(model, tokenizer, example["context"], " " + choice)
        scores.append(total)
        lengths.append(len(choice))
    prediction = best_choice(scores, lengths, False)
    prediction_norm = best_choice(scores, lengths, True)
    gold = example["gold"]
    return {"acc": float(prediction == gold), "acc_norm": float(prediction_norm == gold)}


def evaluate_task(model, tokenizer, name, limit=None, log_every=50):
    task, examples = load_task(name, limit)
    totals = {"acc": 0.0, "acc_norm": 0.0, "logprob": 0.0, "tokens": 0}
    counted = 0
    skipped = 0
    for index, example in enumerate(examples, start=1):
        try:
            result = evaluate_example(model, tokenizer, task, example)
        except ValueError:
            skipped += 1
            continue
        counted += 1
        for key, value in result.items():
            totals[key] = totals.get(key, 0.0) + value
        if log_every and index % log_every == 0:
            print(f"{name} {index}/{len(examples)}", flush=True)
    if counted == 0:
        raise ValueError(f"No {name} examples could be scored.")
    summary = {
        "task": name,
        "examples": counted,
        "skipped": skipped,
        "metric": task["metric"],
        "acc": totals["acc"] / counted,
    }
    if task["kind"] == "multiple_choice":
        summary["acc_norm"] = totals["acc_norm"] / counted
    else:
        summary["perplexity"] = perplexity(totals["logprob"], totals["tokens"])
    summary["score"] = summary[task["metric"]]
    return summary


def evaluate(model, tokenizer, tasks, limit=None, log_every=50):
    unknown = [name for name in tasks if name not in TASKS]
    if unknown:
        raise ValueError(f"Unknown tasks {unknown}. Choose from {sorted(TASKS)}.")
    return [evaluate_task(model, tokenizer, name, limit, log_every) for name in tasks]
