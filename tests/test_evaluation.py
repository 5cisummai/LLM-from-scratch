import unittest

from llm.evaluation.run import best_choice
from llm.evaluation.score import encode_pair, fit_context, perplexity
from llm.evaluation.tasks import arc_example, hellaswag_example, lambada_example, piqa_example
from llm.tokenizer import get_tokenizer


class EvaluationTests(unittest.TestCase):
    def test_task_formats_match_harness_prompts(self):
        hellaswag = hellaswag_example({
            "activity_label": "Roofing",
            "ctx_a": "A man is sitting on a roof.",
            "ctx_b": "he",
            "endings": ["starts pulling up roofing.", "holds a cube."],
            "label": "0",
        })
        self.assertEqual(hellaswag["context"], "Roofing: A man is sitting on a roof. He")
        self.assertEqual(hellaswag["gold"], 0)
        piqa = piqa_example({"goal": "open a jar", "sol1": "twist the lid", "sol2": "freeze it", "label": 0})
        self.assertEqual(piqa["context"], "Question: open a jar\nAnswer:")
        arc = arc_example({
            "question": "Which is a mammal?",
            "choices": {"text": ["trout", "dog"], "label": ["1", "2"]},
            "answerKey": "2",
        })
        self.assertEqual(arc["gold"], 1)
        lambada = lambada_example({"text": "the last word is apple"})
        self.assertEqual(lambada, {"context": "the last word is", "continuation": " apple"})

    def test_choice_ranking(self):
        self.assertEqual(best_choice([-1.0, -2.0], [2, 10], False), 0)
        self.assertEqual(best_choice([-1.0, -2.0], [2, 10], True), 1)

    def test_continuation_encoding_and_truncation(self):
        tokenizer = get_tokenizer()
        ids, start = encode_pair(tokenizer, "The history of", " mathematics")
        self.assertGreater(start, 0)
        self.assertEqual(ids[0], tokenizer.bos_id)
        trimmed, new_start = fit_context(ids, start, start + 1, tokenizer.bos_id)
        self.assertEqual(len(trimmed), start + 1)
        self.assertEqual(trimmed[0], tokenizer.bos_id)
        self.assertEqual(trimmed[new_start:], ids[start:])
        self.assertAlmostEqual(perplexity(-2.0, 2), 2.718281828, places=6)
