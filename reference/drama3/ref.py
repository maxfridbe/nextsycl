"""CPU reference only. Fish Audio fish-speech 0f8a12e8 and the exact card GGUF.

Run the publisher's DecoderLayer and TowerLayer in float32. Materialize
only routed experts so a single machine can check the full model.
"""
import json
import sys
from pathlib import Path
import gguf
import numpy as np
import torch
from tokenizers import Tokenizer
from fish_speech.models.text2semantic.fish_omni import backbone, config, layers, tower
from fish_speech.models.text2semantic.fish_omni.generate import build_drama3_prompt


class Reader(gguf.GGUFReader):
    def _get_field_parts(self, orig_offs, raw_type):
        # Avoid a Python object for each byte of the embedded files.
        if raw_type == gguf.GGUFValueType.ARRAY and self._get(orig_offs, np.uint32)[0] == 0:
            n = int(self._get(orig_offs + 4, np.uint64)[0])
            return n + 12, [self._get(orig_offs + 12, np.uint8, n)], [0], [
                gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT8]
        return super()._get_field_parts(orig_offs, raw_type)


torch.set_grad_enabled(False)
torch.set_num_threads(4)
reader = Reader(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
names = reader.get_field('audiocpp.tensor_names').contents()
weights = dict(zip(names, reader.tensors, strict=True))


def embedded(name):
    i = reader.get_field('audiocpp.embedded_files.names').contents().index(name)
    offsets = reader.get_field('audiocpp.embedded_files.offsets').contents()
    return reader.get_field('audiocpp.embedded_files.data').parts[-1][offsets[i]:offsets[i+1]].tobytes()


def read(name, index=slice(None)):
    t = weights['model_weights/' + name]
    data = gguf.dequantize(t.data[index], t.tensor_type)
    return torch.from_numpy(data.astype(np.float32, copy=True))


def load(module, prefix):
    module.load_state_dict({k: read(prefix+k).reshape(p.shape) for k, p in module.named_parameters()
                            if not k.startswith("mlp.experts.")}, strict=False, assign=True)


cfg = config.FishOmniConfig.from_dict(json.loads(embedded('config.json')))
tok = Tokenizer.from_str(embedded('tokenizer.json').decode())
rows = build_drama3_prompt("Hello.", tok, cfg)
print("tokens", rows[:, 0].tolist(), flush=True)
pos = torch.arange(len(rows))
freq = cfg.text.rope_theta ** (-torch.arange(0, 64, 2).float()/64)
angles = (pos[:, None]*freq).repeat(1, 2)
ctx = layers.LayerContext(input_pos=pos, cos=angles.cos(), sin=angles.sin(),
                          kv_len=len(pos), continue_state=False, use_cache=False)
x = read('model.language_model.embed_tokens.weight', rows[:, 0].numpy())[None]
for i in range(40):
    prefix = f'model.language_model.layers.{i}.'
    layer = backbone.DecoderLayer(cfg.text, i, fp8=False, device='meta')
    load(layer, prefix)

    def expert_weights(index, dtype):
        base = prefix + 'mlp.experts.'
        gate, up, down = [read(base + role + '_proj.weight', index) for role in ('gate', 'up', 'down')]
        return torch.cat((gate, up), dim=-2), down

    layer.mlp.experts.expert_weights = expert_weights
    x = layer(x, ctx)
    print("layer", i, x.norm().item(), flush=True)
norm = layers.ZeroCenteredRMSNorm(2048, 1e-6)
norm.weight.copy_(read("model.language_model.norm.weight"))
x = norm(x[0])
ids = np.r_[cfg.eos_token_id, cfg.semantic_start_token_id:cfg.semantic_end_token_id+1]
logits = read('lm_head.weight', ids) @ x[-1]
logits.numpy().tofile(out/'main.f32')
code = logits.argmax().item()-1
print("semantic", code, flush=True)
assert code >= 0
semantic = torch.zeros_like(pos, dtype=torch.bool)
semantic[-1] = True
for i in range(13):
    shared = i < 4
    j = i if shared else i-4
    layer = tower.TowerLayer(cfg.audio_decoder, shared=shared, device='meta')
    load(layer, f"audio_decoder_mtp{'_shared' if shared else ''}.layers.{j}.")
    x = layer(x, code*semantic.long(), semantic, pos)
    if not shared:
        head = read(f'audio_decoder_mtp.heads.{j}.weight', slice(1024))
        logits = head @ x[-1]
        logits.numpy().tofile(out/f'residual{j}.f32')
        code = logits.argmax().item()
        print("residual", j, code, flush=True)
