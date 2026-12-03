# detok.py GGUF IDS-FILE: the text of token ids (one a line, the first column; ink-dump's gen.txt or tokens.txt) by the
# GGUF's own vocabulary (byte-level BPE: GPT-2's byte alphabet), to compare a greedy run's text with the reference's
import struct, sys

f = open(sys.argv[1], 'rb')
def rd(fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def rs():
    (n,) = rd('Q'); return f.read(n).decode('utf-8', 'replace')
SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    if t == 8: return rs()
    if t == 9:
        (et, n) = rd('IQ'); return [val(et) for _ in range(n)]
    return rd(SZ[t])[0]
f.read(4); rd('I'); nt, nkv = rd('QQ')
tokens = None
for _ in range(nkv):
    k = rs(); (t,) = rd('I'); v = val(t)
    if k == 'tokenizer.ggml.tokens':
        tokens = v; break
bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}
ids = [int(l.split()[0]) for l in open(sys.argv[2]) if l.strip()]
out = bytearray()
for i in ids:
    s = tokens[i]
    if s.startswith('<') and s.endswith('>') and len(s) > 2 and any(ch not in dec for ch in s):
        out += s.encode()
        continue
    for ch in s:
        out += bytes([dec[ch]]) if ch in dec else ch.encode()
sys.stdout.write(out.decode('utf-8', 'replace'))
