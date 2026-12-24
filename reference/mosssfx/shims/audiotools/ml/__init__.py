"""audiotools.ml.BaseModel as DAC uses it: an nn.Module whose `load` reads a checkpoint of {"state_dict", "metadata":
{"kwargs"}} - audiotools' own fallback path (its torch.package path is skipped: the checkpoint is a plain weights file,
read with weights_only=True so no pickled code runs)."""

import inspect

import torch


class BaseModel(torch.nn.Module):
    @classmethod
    def load(cls, location, *args, strict=False, **kwargs):
        d = torch.load(location, map_location="cpu", weights_only=True)
        meta = d["metadata"]
        kw = dict(meta["kwargs"])
        kw.update(kwargs)
        keys = set(inspect.signature(cls).parameters.keys())
        kw = {k: v for k, v in kw.items() if k in keys}
        model = cls(*args, **kw)
        model.load_state_dict(d["state_dict"], strict=strict)
        model.metadata = meta
        return model
