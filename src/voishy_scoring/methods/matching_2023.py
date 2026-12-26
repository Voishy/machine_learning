"""The 2023 app's word matching, ported exactly, bugs included.

Source: mobile_development, VoiceViewModel.processResults.
The app used Android's speech service; faster-whisper stands in for it here.
The app also joined every alternative transcript into one string, so it could
match more words than a single transcript does.
"""

from collections.abc import Callable
from pathlib import Path

from voishy_scoring.methods.base import Scores

PARAGRAPH_2023 = (
    "Ladies and gentlemen, welcome. Today, we embark on a journey unlike any other, "
    "exploring innovations, fostering creativity, and celebrating diversity. "
    "Together, our collaboration shapes futures, inspires dreams, and achieves the "
    "extraordinary. Thank you for uniting in this momentous occasion, where "
    "possibilities become realities and visions transform into achievements. Let's "
    "forge ahead with optimism, determination, and unparalleled zeal. Embrace this "
    "adventure wholeheartedly. Onward to success!"
)


def match_2023(transcript: str, expected: str) -> float:
    spoken = set(transcript.split(" "))
    wanted = set(expected.split(" "))
    return len(spoken & wanted) / len(wanted) * 10


def sentence_case(text: str) -> str:
    """The dataset text is all capitals; the 2023 app compared normal sentences."""
    if not text.isupper():
        return text
    words = text.lower().split(" ")
    words = [w.capitalize() if w == "i" or w.startswith("i'") else w for w in words]
    words[0] = words[0].capitalize()
    return " ".join(words)


class Matching2023:
    name = "matching_2023"

    def __init__(
        self, model_size: str = "tiny.en", transcriber: Callable[[Path], str] | None = None
    ):
        self.model_size = model_size
        self._transcriber = transcriber

    def _load(self) -> Callable[[Path], str]:
        from faster_whisper import WhisperModel  # pyright: ignore[reportMissingImports]

        model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

        def transcribe(wav: Path) -> str:
            segments, _ = model.transcribe(str(wav), beam_size=1, temperature=0, language="en")
            return " ".join(s.text.strip() for s in segments)

        return transcribe

    def score(self, wav: Path, text: str) -> Scores:
        if self._transcriber is None:
            self._transcriber = self._load()
        total = match_2023(self._transcriber(wav), sentence_case(text))
        return Scores(total=total, words=None, phones=None)
