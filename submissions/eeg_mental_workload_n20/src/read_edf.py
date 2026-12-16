"""Minimal EDF reader (no external dependency) + quick signal check for the N20 lab recordings."""
import numpy as np, glob, re, sys, json

def read_edf(path, want):
    raw = open(path, "rb").read()
    h = raw[:256]
    ns = int(h[252:256]); nrec = int(h[236:244]); dur = float(h[244:252]); hdr_bytes = int(h[184:192])
    def field(off, size, n):
        return [raw[256 + off + i * size:256 + off + (i + 1) * size].decode("latin1").strip() for i in range(n)]
    o = 0
    labels = field(o, 16, ns); o += 16 * ns
    o += 80 * ns  # transducer
    o += 8 * ns   # dimension
    pmin = np.array(field(o, 8, ns), float); o += 8 * ns
    pmax = np.array(field(o, 8, ns), float); o += 8 * ns
    dmin = np.array(field(o, 8, ns), float); o += 8 * ns
    dmax = np.array(field(o, 8, ns), float); o += 8 * ns
    o += 80 * ns  # prefilter
    nsamp = np.array(field(o, 8, ns), int)
    rec_len = int(nsamp.sum())
    data = np.frombuffer(raw[hdr_bytes:hdr_bytes + nrec * rec_len * 2], dtype="<i2").reshape(nrec, rec_len)
    starts = np.concatenate([[0], np.cumsum(nsamp)[:-1]])
    out = {}
    for name in want:
        i = labels.index(name)
        d = data[:, starts[i]:starts[i] + nsamp[i]].reshape(-1).astype(float)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[name] = (d - dmin[i]) * gain + pmin[i]
    # annotations (TAL)
    ann = []
    if "EDF Annotations" in labels:
        i = labels.index("EDF Annotations")
        txt = data[:, starts[i]:starts[i] + nsamp[i]].tobytes().decode("latin1")
        for m in re.finditer(r"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x14\x00]*)\x14", txt):
            if m.group(3).strip():
                ann.append((float(m.group(1)), m.group(3).strip()))
    fs = nsamp[labels.index(want[0])] / dur
    return out, fs, nrec * dur, ann, h[168:184].decode()

if __name__ == "__main__":
    CH = ["F3", "F4", "F7", "F8", "P7", "P8", "Fz", "Pz", "O1", "O2", "A1", "A2"]
    for f in sorted(glob.glob(sys.argv[1] + "/*.edf")):
        sig, fs, T, ann, start = read_edf(f, CH)
        print(f.split("/")[-1][9:30], start, f"fs={fs} T={T}s", "ann:", ann[:12])
        print("   std uV:", {k: round(float(np.std(v)), 1) for k, v in sig.items()})
