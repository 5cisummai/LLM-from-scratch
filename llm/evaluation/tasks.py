"""Zero-shot task formats used for small base-model comparisons."""
import re

from datasets import load_dataset

HELLASWAG_BRACKETS = re.compile(r"\[.*?\]")


def preprocess_hellaswag(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = HELLASWAG_BRACKETS.sub("", text)
    return text.replace("  ", " ")


def hellaswag_example(doc):
    ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
    return {
        "context": preprocess_hellaswag(doc["activity_label"] + ": " + ctx),
        "choices": [preprocess_hellaswag(ending) for ending in doc["endings"]],
        "gold": int(doc["label"]),
    }


def piqa_example(doc):
    return {
        "context": f"Question: {doc['goal']}\nAnswer:",
        "choices": [doc["sol1"], doc["sol2"]],
        "gold": int(doc["label"]),
    }


def arc_example(doc):
    labels = [str(label) for label in doc["choices"]["label"]]
    answer = str(doc["answerKey"])
    if answer not in labels:
        raise ValueError(f"ARC answer {answer!r} is not in {labels}")
    return {
        "context": f"Question: {doc['question']}\nAnswer:",
        "choices": list(doc["choices"]["text"]),
        "gold": labels.index(answer),
    }


def lambada_example(doc):
    text = doc["text"].strip()
    prefix, _, last = text.rpartition(" ")
    if not prefix or not last:
        raise ValueError("LAMBADA example must contain a final word.")
    return {"context": prefix, "continuation": " " + last}


TASKS = {
    "hellaswag": {
        "kind": "multiple_choice",
        "metric": "acc_norm",
        "load": lambda: load_dataset("Rowan/hellaswag", split="validation"),
        "convert": hellaswag_example,
    },
    "piqa": {
        "kind": "multiple_choice",
        "metric": "acc",
        "load": lambda: load_dataset("baber/piqa", split="validation"),
        "convert": piqa_example,
    },
    "arc_easy": {
        "kind": "multiple_choice",
        "metric": "acc",
        "load": lambda: load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"),
        "convert": arc_example,
    },
    "lambada": {
        "kind": "cloze",
        "metric": "acc",
        "load": lambda: load_dataset("EleutherAI/lambada_openai", split="test"),
        "convert": lambada_example,
    },
}


def load_task(name, limit=None):
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}. Choose from {sorted(TASKS)}.")
    task = TASKS[name]
    rows = task["load"]()
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows.select(range(min(limit, len(rows))))
    return task, [task["convert"](row) for row in rows]
