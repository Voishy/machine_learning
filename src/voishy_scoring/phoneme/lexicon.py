"""From written text to the sounds a reader should make."""

import re

# CMUdict sounds and the matching symbols of the phoneme model.
_SYMBOLS = {
    "AA": "ɑː", "AE": "æ", "AH": "ʌ", "AO": "ɔː", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ",
    "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɜː", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h",
    "IH": "ɪ", "IY": "iː", "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ", "T": "t", "TH": "θ",
    "UH": "ʊ", "UW": "uː", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ",
}  # fmt: skip
_WEAK = {"AH0": "ə", "ER0": "ɚ"}
# Every symbol the scorer knows, in a fixed order: the trained model depends on it.
IPA = tuple(sorted({*_SYMBOLS.values(), *_WEAK.values()}))

Sounds = list[list[str]]


class UnknownWord(ValueError):
    """The text has words without a known pronunciation."""

    def __init__(self, words: list[str]):
        super().__init__(f"no pronunciation for: {', '.join(words)}")
        self.words = words


def to_ipa(sound: str) -> str:
    return _WEAK.get(sound) or _SYMBOLS[sound.rstrip("012")]


def split_words(text: str) -> list[str]:
    """Lower-case words. Apostrophes stay inside a word, a hyphen separates two."""
    found = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.replace("’", "'"))
    if not found:
        raise ValueError("the text has no words")
    return [word.lower() for word in found]


class Lexicon:
    """Given pronunciations first, then the first entry in CMUdict."""

    def __init__(self, known: dict[str, Sounds] | None = None):
        import cmudict

        self._texts = {tuple(split_words(text)): sounds for text, sounds in (known or {}).items()}
        self._words = {
            word: sounds
            for words, spoken in self._texts.items()
            for word, sounds in zip(words, spoken, strict=True)
        }
        self._dictionary = cmudict.dict()

    def sounds(self, text: str) -> Sounds:
        """The expected sounds of each word."""
        words = split_words(text)
        if tuple(words) in self._texts:
            return self._texts[tuple(words)]
        spoken = [
            self._words.get(w) or next(iter(self._dictionary.get(w, [])), None) for w in words
        ]
        missing = [w for w, sounds in zip(words, spoken, strict=True) if sounds is None]
        if missing:
            raise UnknownWord(missing)
        return [sounds for sounds in spoken if sounds is not None]
