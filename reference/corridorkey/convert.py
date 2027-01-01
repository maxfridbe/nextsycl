"""Offline CorridorKey 2.0 shape specialization and synthetic CPU reference.

Run with the pinned publisher tree on PYTHONPATH. No Python at inference time.
"""
import argparse
import hashlib
import json
import weakref
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

from corridorkey import color_utils as cu
from corridorkey.runtime import RuntimePaths, load_model, _build_foundation_inputs


def storage(x):
    return x.untyped_storage()


def slots(x):
    return storage(x).nbytes() // x.element_size()


def layout(x):
    # Physical addresses in logical iteration order, including offset and broadcasts.
    return torch.arange(slots(x), dtype=torch.int32).as_strided(
        x.shape, x.stride(), x.storage_offset())


class Graph(TorchDispatchMode):
    """Fold static subgraphs, including position embeddings and window partitions.

    Each node represents a flat contiguous vector. Track aliases through the
    publisher's views so only the layout changes needed by consumers survive.
    """
    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.nodes = []
        self.values = weakref.WeakKeyDictionary()
        self.constants = {}
        self.digest = hashlib.sha256()

    def emit(self, op, n, args=(), dims=(), scalar=0.):
        assert 0 < n < 2**31
        self.nodes.append(dict(op=op, n=n, args=args, dims=dims, scalar=scalar))
        return len(self.nodes) - 1

    def size(self, idx):
        return self.nodes[idx]['n']

    def constant(self, x, op='weight'):
        data = memoryview(x.detach().contiguous().numpy().reshape(-1)).cast('B')
        key = op, hashlib.sha256(data).digest()
        if key not in self.constants:
            self.digest.update(data)
            self.stream.write(data)
            self.constants[key] = self.emit(op, x.numel())
        return self.constants[key]

    def remap(self, a, index, b=None):
        # Negative offsets denote zero padding. A second source follows a.
        index = index.flatten().int()
        if b is None and index.numel() == self.size(a) and torch.equal(
                index, torch.arange(index.numel(), dtype=torch.int32)):
            return a
        table = self.constant(index, 'index')
        return self.emit('map', index.numel(), [table, a] + ([] if b is None else [b]))

    def read(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x)
        if storage(x) not in self.values:
            return self.constant(x.float())
        idx, inverse = self.values[storage(x)]
        if inverse is None and x.is_contiguous() and x.numel() == self.size(idx):
            return idx
        order = layout(x)
        return self.remap(idx, order if inverse is None else inverse[order.long()])

    def bind(self, x, idx):
        assert self.size(idx) == x.numel() == slots(x)
        inverse = None
        if not x.is_contiguous():
            inverse = torch.empty(x.numel(), dtype=torch.int32)
            inverse[layout(x).flatten().long()] = torch.arange(x.numel(), dtype=torch.int32)
        self.values[storage(x)] = idx, inverse

    def join(self, tensors, dim, stack):
        if stack:
            tensors = [x.unsqueeze(dim) for x in tensors]
        a = self.read(tensors[0])
        shape = list(tensors[0].shape)
        for x in tensors[1:]:
            i = torch.arange(self.size(a), dtype=torch.int32).reshape(shape)
            j = torch.arange(x.numel(), dtype=torch.int32).reshape(x.shape) + self.size(a)
            index = torch.cat([i, j], dim)
            shape = index.shape
            a = self.remap(a, index, self.read(x))
        return a

    def update(self, op, args):
        dst = args[0]
        src = args[2] if op == 'index_put_' else args[-1]
        base = dst.as_strided((slots(dst),), (1,), 0)
        prev = self.read(base) if storage(dst) in self.values else self.read(torch.zeros_like(base))
        index = torch.arange(slots(dst), dtype=torch.int32)
        view = index.as_strided(dst.shape, dst.stride(), dst.storage_offset())
        new = torch.arange(src.numel(), dtype=torch.int32).reshape(src.shape) + slots(dst)
        if op == 'copy_':
            view.copy_(new)
        elif op == 'index_copy_':
            view.index_copy_(args[1], args[2], new)
        else:
            assert len(args) == 3 or not args[3]
            torch.ops.aten.index_put_(view, args[1], new)
        return base, self.remap(prev, index, self.read(src))

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tensors = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        if not any(storage(x) in self.values for x in tensors):
            return fn(*args, **kwargs)
        op = fn._schema.name.split('::')[1]
        if op in ('index_put_', 'index_copy_', 'copy_'):
            base, idx = self.update(op, args)
            result = fn(*args, **kwargs)
            self.bind(base, idx)
            return result
        result = fn(*args, **kwargs)
        if op in ('new_empty', 'new_zeros', 'zeros_like', 'empty_like', 'ones_like'):
            return result
        y = result[0] if isinstance(result, (list, tuple)) else result
        if not fn._schema.is_mutable and storage(y) in self.values:
            return result
        idx = self.lower(op, fn, args, kwargs, y)
        self.bind(y, idx)
        return result

    def lower(self, op, fn, args, kw, y):
        x = args[0]
        n = y.numel()
        if op in ('cat', 'stack'):
            return self.join(x, args[1] if len(args) > 1 else 0, op == 'stack')
        if op in ('clone', '_to_copy', 'contiguous'):
            assert x.dtype == y.dtype
            return self.read(x)
        if op in ('roll', 'pixel_shuffle', 'pixel_unshuffle', 'index_select',
                  'index', 'replication_pad2d', 'reflection_pad2d', 'constant_pad_nd', 'repeat', 'flip'):
            index = torch.arange(x.numel(), dtype=torch.int32).view(x.shape)
            if op == 'constant_pad_nd':
                assert len(args) == 2 or args[2] == 0
                index = fn(index, args[1], -1)
            else:
                index = fn(index, *args[1:], **kw)
            return self.remap(self.read(x), index)
        if op == '_upsample_bilinear2d_aa':
            assert x.shape == y.shape
            return self.read(x)
        if op == 'rsub':
            return self.emit('sub', n, [self.read(args[1]), self.read(x)])
        if op == 'sum':
            assert args[1] == [1] and x.shape[1] == 2
            return self.emit('add', n, [self.read(x[:, i]) for i in range(2)])
        if op in ('mm', 'addmm', 'bmm'):
            assert not kw
            a, b = args[-2:]
            m, k = a.shape[-2:]
            cols = b.shape[-1]
            batch = n // (m * cols)
            v = self.emit('mm', n, [self.read(a), self.read(b)], [batch, m, cols, k])
            if op == 'addmm':
                v = self.emit('add', n, [v, self.read(x)])
            return v
        if op in ('add', 'add_', 'mul', 'mul_', 'sub', 'div'):
            assert not kw
            def broadcast(t):
                if isinstance(t, torch.Tensor) and t.shape != y.shape and t.numel() > 1:
                    if tuple(t.shape) != tuple(y.shape[-t.ndim:]):
                        t = t.expand_as(y)
                return self.read(t)
            return self.emit(op.rstrip('_'), n, [broadcast(t) for t in args])
        if op in ('silu', 'neg', 'sigmoid', 'rsqrt', 'tanh', 'gelu', 'pow'):
            if op == 'pow':
                assert args[1] == 2
                op = 'square'
            if op == 'gelu' and kw.get('approximate') == 'tanh':
                op = 'gelu_tanh'
            return self.emit(op, n, [self.read(x)])
        if op == 'mean':
            assert args[1] in ([-1], [x.ndim - 1])
            return self.emit('mean', n, [self.read(x)], [x.shape[-1]])
        if op == 'native_layer_norm':
            _, shape, weight, bias, eps = args
            assert len(shape) == 1
            return self.emit('norm', n, [self.read(t) for t in (x, weight, bias)], shape, eps)
        if op == '_scaled_dot_product_flash_attention_for_cpu':
            q, k, v = args[:3]
            assert all(a == 0 for a in args[3:]) and k.shape == v.shape
            batch, heads, rows, width = q.shape
            cols = k.shape[-2]
            b = batch * heads
            score = self.emit('mm', b*rows*cols, [self.read(q), self.read(k.transpose(-1,-2))],
                              [b, rows, cols, width])
            mask = kw.get('attn_mask')
            m = 0. if mask is None else mask.expand(batch, heads, rows, cols)
            prob = self.emit('softmax', self.size(score), [score, self.read(m)], [cols],
                             kw.get('scale') or width ** -0.5)
            return self.emit('mm', n, [prob, self.read(v)], [b, rows, width, cols])
        if op == 'convolution':
            _, w, bias, stride, pad, dilation, transposed, out_pad, groups = args
            assert dilation == [1,1] and out_pad == [0,0] and x.ndim == 4
            assert stride[0] == stride[1] and pad[0] == pad[1] and w.shape[2] == w.shape[3]
            batch, ci, h, width = x.shape
            co, oh, ow = y.shape[1:]
            if bias is None:
                bias = torch.zeros(co)
            return self.emit('deconv' if transposed else 'conv', n,
                             [self.read(t) for t in (x, w, bias)],
                             [batch, ci, h, width, co, oh, ow, w.shape[2], stride[0], pad[0], groups])
        raise ValueError((op, str(fn), y.shape, kw))


def fixture(out, t, h, w, blue):
    images = []
    yy, xx = np.mgrid[:h, :w]
    for i in range(t):
        r = np.hypot(xx - w*(.35 + .3*i/max(t-1, 1)), yy - .5*h)
        a = np.clip(min(w,h)*.27 - r, 0, 1)[..., None]
        bg = [15, 40, 208] if blue else [15, 208, 40]
        frame = np.round(a*[235, 92, 34] + (1-a)*bg).astype(np.uint8)
        Image.fromarray(frame).save(out/f'{i:04}.png')
        images.append(frame)
    return torch.from_numpy(np.stack(images)).permute(0,3,1,2).contiguous()[None].float()/255


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--frames', type=int, default=2)
    p.add_argument('--height', type=int, default=128)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--blue', action='store_true', help='reference only, skip conversion')
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    t, h, w = args.frames, args.height, args.width
    assert 1 <= t <= 16 and h % 128 == w % 128 == 0 and 0 < t*h*w <= 2097152
    torch.set_num_threads(3)
    for line in Path(__file__).with_name('weights.sha256').read_text().splitlines():
        expected, name = line.split()
        path = args.root / Path(name).relative_to('upstream')
        with path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {path}")
    model = load_model(RuntimePaths.from_package(args.root), 'cpu').float()
    display = fixture(out, t, h, w, args.blue)
    rgb = cu.linear_to_asinh(cu.srgb_to_linear(display))
    radio, moge = _build_foundation_inputs(display)
    rvm = torch.nn.functional.interpolate(display[0], scale_factor=.25, mode='bilinear',
                                          align_corners=False).unsqueeze(0)
    state = torch.zeros(1, 1+h*w//4096, model.foundations.rvm_dim)
    hint = torch.zeros(1, t, 1, h, w)
    quality = -torch.ones(1,t)

    def forward():
        return model(rgb, hint, radio, moge, rgb_rvm=rvm, rvm_state=state, hint_quality=quality)

    if args.blue:
        y = forward()
    else:
        with (out/'weights.bin').open('wb') as stream:
            g = Graph(stream)
            for name, x in zip(('rgb','radio','moge','rvm','state'), (rgb,radio,moge,rvm,state)):
                g.bind(x, g.emit(name, x.numel()))
            with g:
                y = forward()
            outputs = {k:g.read(y[k]) for k in ('baton','alpha','fg','rvm_state')}
            manifest = dict(format='CorridorKey-2.0-f32-v1', frames=t, height=h, width=w,
                            sha256=g.digest.hexdigest(), nodes=g.nodes, outputs=outputs)
            (out/'graph.json').write_text(json.dumps(manifest, allow_nan=False))
            print(len(g.nodes), 'nodes, weights bytes', stream.tell())
    for key in ('alpha','fg','baton','rvm_state'):
        value = y[key].numpy()
        print(key, value.shape, value.min(), value.max())
        value.tofile(out/f'{key}.f32')


if __name__ == '__main__':
    main()
