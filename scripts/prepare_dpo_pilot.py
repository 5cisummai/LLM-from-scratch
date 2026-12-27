"""Create synthetic preference pairs with disjoint validation prompts."""
import json
import random
from contextlib import ExitStack
from pathlib import Path

from scripts.train_dpo import DATA


def examples(additions, words, opposites):
    for a, b in additions:
        yield dict(prompt=f'What is {a} + {b}? Reply with only the number.',
                   chosen=str(a + b), rejected=str(a - b))
    for word in words:
        yield dict(prompt=f'Write the word "{word}" exactly once. Output only that word.',
                   chosen=word, rejected=f'{word} {word}')
    for word, opposite in opposites:
        yield dict(prompt=f'What is the opposite of {word}? Give one word.',
                   chosen=opposite, rejected=word)


def main():
    rng = random.Random(42)
    additions = [(a, b) for a in range(11, 23) for b in range(2, 18)]
    rng.shuffle(additions)
    words = 'apple bird candle door eagle flag garden hill island jacket kite lamp moon nest orange piano quilt river star tree umbrella violin window zebra'.split()
    opposites = [('hot', 'cold'), ('high', 'low'), ('fast', 'slow'), ('open', 'closed'),
                 ('up', 'down'), ('empty', 'full'), ('old', 'new'), ('early', 'late'),
                 ('in', 'out'), ('dry', 'wet'), ('big', 'small'), ('near', 'far')]
    train = list(examples(additions[:168], words[:20], opposites[:9]))
    valid = list(examples(additions[168:], words[20:], opposites[9:]))

    directory = Path(DATA)
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        files = [stack.enter_context((directory / f'{name}.jsonl').open('x'))
                 for name in ('train', 'validation')]
        for output, rows in zip(files, (train, valid)):
            rng.shuffle(rows)
            for row in rows:
                print(json.dumps(row), file=output)


if __name__ == '__main__':
    main()
