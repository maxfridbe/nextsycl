"""A stand-in for WeTextProcessing (pynini, not in the reference venv): the reference run does not normalize text."""


class Normalizer:
    def normalize(self, text):
        raise RuntimeError("text normalization is not available in the reference run")
