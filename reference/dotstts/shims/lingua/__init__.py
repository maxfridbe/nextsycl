"""A stand-in for lingua-language-detector (Rust bindings, not in the reference venv): the reference run passes
language=None, so detection is never called; importing it must work."""


class Language:
    @staticmethod
    def all():
        return []


class LanguageDetectorBuilder:
    @staticmethod
    def from_languages(*_languages):
        return LanguageDetectorBuilder()

    def build(self):
        raise RuntimeError("language detection is not available in the reference run (pass a language)")
