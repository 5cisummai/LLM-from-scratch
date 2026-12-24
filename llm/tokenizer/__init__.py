"""Shared Llama 3 vocabulary, including all 256 special tokens."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llama_models.llama3.tokenizer import Tokenizer

VOCAB_SIZE = 128_256


def get_tokenizer() -> "Tokenizer":
    """Load Meta's bundled tokenizer only when text processing is needed."""
    from llama_models.llama3.tokenizer import Tokenizer

    tokenizer = Tokenizer.get_instance()
    if tokenizer.n_words != VOCAB_SIZE:
        raise ValueError(f"Expected {VOCAB_SIZE} Llama 3 tokens, got {tokenizer.n_words}")
    return tokenizer
