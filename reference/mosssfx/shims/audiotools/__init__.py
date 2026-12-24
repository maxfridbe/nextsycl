"""A stand-in for descript-audiotools (not in the reference venv): MOSS-SoundEffect's dac_vae.py imports AudioSignal
(used only by DAC.compress / decompress, which the check never calls) and audiotools.ml.BaseModel (DAC's base: its
`load`). Only those two names."""


class AudioSignal:  # never constructed by the check
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("audiotools.AudioSignal is a stand-in in the reference shims")
