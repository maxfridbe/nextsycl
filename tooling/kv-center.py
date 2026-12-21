# kv-center.py OUT LAYERS HKV TAPDIR..: a calibration pass's key means for an engine's key centring (museglimmer:
# NS_MG_KV_CENTER). Each TAPDIR holds one pass's taps (NS_TAP_SAVE) Kcur_normed-L.f32 [t][HKV][128]; OUT = float32
# [len(LAYERS)][HKV][128], the mean over every row of every TAPDIR, the layers in the order given (the full-attention
# layers in order). Use held-out text, not the gate's.
import struct, sys
out, layers, hkv, dirs = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), sys.argv[4:]
D = 128
res = []
for l in layers:
    acc, n = [0.0] * (hkv * D), 0
    for d in dirs:
        raw = open(f"{d}/Kcur_normed-{l}.f32", "rb").read()
        vals = struct.unpack(f"<{len(raw) // 4}f", raw)
        t = len(vals) // (hkv * D)
        for i in range(t):
            row = vals[i * hkv * D:(i + 1) * hkv * D]
            for j in range(hkv * D):
                acc[j] += row[j]
        n += t
    res += [a / n for a in acc]
    print(f"layer {l}: {n} rows, |mean| a head {[round(sum(x * x for x in res[-hkv * D:][h * D:(h + 1) * D]) ** 0.5, 3) for h in range(hkv)]}")
open(out, "wb").write(struct.pack(f"<{len(res)}f", *res))
