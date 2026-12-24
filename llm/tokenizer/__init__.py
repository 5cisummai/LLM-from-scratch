"""DeepSeek V4 tokenizer shared by all model sizes."""
from functools import cache

VOCAB_SIZE = 129_280
REPO = "deepseek-ai/DeepSeek-V4-Flash"
REVISION = "60d8d70770c6776ff598c94bb586a859a38244f1"


class DeepSeekTokenizer:
    n_words = VOCAB_SIZE
    bos_id = 0
    eos_id = 1
    pad_id = eos_id

    def __init__(self):
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        path = hf_hub_download(REPO, "tokenizer.json", revision=REVISION)
        self._backend = Tokenizer.from_file(path)
        if (self._backend.get_vocab_size() != self.n_words
                or self._backend.token_to_id("<｜begin▁of▁sentence｜>") != self.bos_id
                or self._backend.token_to_id("<｜end▁of▁sentence｜>") != self.eos_id):
            raise ValueError("Unexpected DeepSeek V4 vocabulary or boundary tokens")
        # Treat literal special-token strings in training documents as ordinary text.
        self._backend.encode_special_tokens = True

    def encode(self, text: str, *, bos: bool, eos: bool) -> list[int]:
        ids = self._backend.encode(text, add_special_tokens=False).ids
        if bos:
            ids.insert(0, self.bos_id)
        if eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        return self._backend.decode(ids, skip_special_tokens=False)


@cache
def get_tokenizer() -> DeepSeekTokenizer:
    return DeepSeekTokenizer()
