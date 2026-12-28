# === 12c. What do colour spaces add ON TOP OF the same backbone? Paired bootstrap vs R0 (RGB-only control) ===
yt = test_data.quality.values
def cnt(p, i):
    y, q = yt[i], p[i]
    return np.array([((y == REJ) & (q != REJ)).sum(), ((y == REJ) & (q == 0)).sum(),
                     ((y == 1) & (q == REJ)).sum(), 0])
rng = np.random.default_rng(SEED); idx = [rng.integers(0, len(yt), len(yt)) for _ in range(N_BOOT)]
full = np.arange(len(yt)); rows_c = []
for mode in ['argmax', 'gated']:
    load = (lambda n: np.load(os.path.join(OUT_DIR, f'e6_{n}_test_logits.npy')).argmax(1)) if mode == 'argmax' \
           else (lambda n: np.load(os.path.join(OUT_DIR, f'e6_{n}_test_pred_gated.npy')))
    ref = load('R0')
    for n in ['A0', 'A1', 'A2', 'A3']:
        p = load(n); diff = cnt(p, full) - cnt(ref, full)
        f1d = [macro_f1(yt[i], p[i]) - macro_f1(yt[i], ref[i]) for i in idx]
        d = np.array([cnt(p, i) - cnt(ref, i) for i in idx]); lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        flo, fhi = np.percentile(f1d, [2.5, 97.5]); f0 = macro_f1(yt, p) - macro_f1(yt, ref)
        row = {'model': f'{n} {mode}', 'macro-F1': f"{f0:+.4f} [{flo:+.4f}, {fhi:+.4f}]{'*' if flo > 0 or fhi < 0 else ''}"}
        for j, name in enumerate(['leak', 'R->Good', 'Usable blocked']):
            row[name] = f"{int(diff[j]):+d} [{lo[j]:+.0f}, {hi[j]:+.0f}]{'*' if hi[j] < 0 or lo[j] > 0 else ''}"
        rows_c.append(row)
tc = pd.DataFrame(rows_c)
print('Difference vs R0, same mode (negative counts = fewer errors), 95% paired-bootstrap CI, * = CI excludes 0')
print(tc.to_string(index=False)); tc.to_csv(os.path.join(OUT_DIR, 'e6_vs_R0_bootstrap.csv'), index=False)
