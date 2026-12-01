import hashlib
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9]+")
_MODULUS = 2**31 - 1

_STOPWORDS = frozenset(
    {
        # Russian common stopwords
        "и",
        "в",
        "во",
        "не",
        "что",
        "он",
        "на",
        "я",
        "с",
        "со",
        "как",
        "а",
        "то",
        "все",
        "она",
        "так",
        "его",
        "но",
        "да",
        "ты",
        "к",
        "у",
        "же",
        "вы",
        "за",
        "бы",
        "по",
        "только",
        "ее",
        "мне",
        "было",
        "вот",
        "от",
        "меня",
        "еще",
        "нет",
        "о",
        "из",
        "ему",
        "теперь",
        "когда",
        "для",
        "или",
        "при",
        "ли",
        "если",
        "это",
        "этот",
        "эта",
        "эти",
        # English common stopwords
        "the",
        "a",
        "an",
        "is",
        "are",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "with",
    }
)


@dataclass(frozen=True)
class SparseVectorData:
    indices: list[int]
    values: list[float]


class SparseEncoder:
    """Pure-Python lexical TF sparse encoder paired with Qdrant's server-side Modifier.IDF."""

    def encode(self, text: str) -> SparseVectorData:
        tokens = [
            tok.replace("ё", "е")
            for tok in _TOKEN_RE.findall(text.lower())
            if len(tok) > 1 and tok not in _STOPWORDS
        ]
        if not tokens:
            return SparseVectorData(indices=[], values=[])

        counts: Counter[int] = Counter()
        for tok in tokens:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % _MODULUS
            counts[idx] += 1

        indices = sorted(counts)
        values = [float(counts[i]) for i in indices]
        return SparseVectorData(indices=indices, values=values)
