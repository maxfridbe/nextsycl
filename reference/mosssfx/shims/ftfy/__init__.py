"""A stand-in for ftfy (not in the reference venv): the prompts the check uses are plain ASCII, which ftfy.fix_text leaves
as they are. The engine does not run ftfy either (docs/ports/moss-soundeffect.md)."""


def fix_text(text, *args, **kwargs):
    return text
