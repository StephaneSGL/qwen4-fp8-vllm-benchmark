"""Opt-in tokenizer for the pinned Qwen4 native chat protocol."""
from collections.abc import Iterable
from functools import lru_cache

from tiktoken import Encoding

# Transformers 4 copies first-level relative dependencies into a clean module cache.
from .encoding_qwen4 import EncodeSegment
from .tokenization_qwen4 import Qwen4Tokenizer


def _segment_caches(model):
    # Capture the actual BPE backend. A concurrent reload cannot put IDs
    # computed with its replacement into this generation's cache.
    # The pinned checkpoint builds this dictionary when it creates the Rust
    # BPE. Keep one immutable policy per backend, independent of later edits
    # to the public special_tokens_set. Keys contain no policy snapshots.
    registered = frozenset(model._special_tokens)

    def encode(text, allow_special=False):
        if allow_special:
            return model.encode(text, allowed_special=registered, disallowed_special=())
        return model.encode_ordinary(text)

    return model, lru_cache(maxsize=128)(encode), lru_cache(maxsize=4)(encode), registered


class Qwen4SegmentTokenizer(Qwen4Tokenizer):
    def __getstate__(self):
        # Transformers/vLLM copy tokenizers. Cached request data is process-local.
        state = super().__getstate__().copy()
        state.pop("_chat_segment_ids", None)
        return state

    def _encode_chat_segments(self, segments: Iterable[EncodeSegment]) -> list[int]:
        cache = self.__dict__.get("_chat_segment_ids")
        token_ids = []
        for segment in segments:
            text = segment.text
            if not text:
                continue
            model = self.model
            if type(text) is not str or len(text) > 24576 or type(model) is not Encoding:
                token_ids.extend(self.tokenize_segment(text, allow_special=segment.allow_special))
                continue
            if cache is None or cache[0] is not model:
                cache = self._chat_segment_ids = _segment_caches(model)
            encode = cache[1] if len(text) <= 512 else cache[2]
            if segment.allow_special:
                if model.special_tokens_set != cache[3]:
                    token_ids.extend(model.encode(text, allowed_special="all"))
                else:
                    token_ids.extend(encode(text, True))
            else:
                token_ids.extend(encode(text))
        return token_ids
