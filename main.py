import json, math, os
from statistics import median
from bisect import bisect_left as bl


def md(xs):
    if not xs:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def solve(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -9.0 for x in v]
    srt = sorted(v)
    p90 = srt[min(n - 1, int(0.9 * n))]
    cut = min(0.25, 0.35 * p90)
    act = [x >= cut for x in v]
    ta = [t[k] for k in range(n) if act[k]]
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    bn = {}
    for k in range(n):
        if act[k]:
            bn.setdefault(int(math.floor(t[k])), []).append((t[k], y[k]))
    if len(bn) < 6:
        return "insufficient_data", None
    bt, bm = [], []
    for b in sorted(bn):
        p = bn[b]
        bt.append(median([q[0] for q in p]))
        bm.append(median([q[1] for q in p]))
    B = len(bt)
    sm = [median(bm[max(0, j - 1):min(B, j + 2)]) for j in range(B)]
    P = [0.0]
    for s in sm:
        P.append(P[-1] + s)

    def wm(lo, hi):
        a, b = bl(bt, lo), bl(bt, hi)
        return ((P[b] - P[a]) / (b - a), b - a) if b - a >= 1 else (None, 0)

    tau0 = L0 = S0 = None
    for pw in (7.0, 14.0):
        for j in range(B):
            tau = bt[j]
            a0, b0 = bl(bt, tau - 28.0), j
            if b0 - a0 < 6 or bt[b0 - 1] - bt[a0] < 14.0:
                continue
            pre = sm[a0:b0]
            l0 = median(pre)
            s0 = max(0.02, md(pre))
            thr = max(0.07, 2.5 * s0)
            L1, n1 = wm(tau, tau + pw)
            if L1 is None or n1 < 3:
                continue
            ok = False
            if L1 - l0 >= thr:
                z = (L1 - l0) / (s0 * math.sqrt(1.0 / (b0 - a0) + 1.0 / n1))
                ok = z >= 3.0
            if not ok and pw == 7.0:
                a1, b1 = bl(bt, tau), bl(bt, tau + 7.0)
                ok = sum(1 for q in range(a1, b1) if sm[q] >= l0 + thr) >= 3
            if not ok:
                continue
            tau0, L0, S0 = tau, l0, s0
            break
        if tau0 is not None:
            break
    if tau0 is None:
        return rule_c(t, y, act)
    Lp14, _ = wm(tau0, tau0 + 14.0)
    if Lp14 is None:
        Lp14 = L0
    mid = L0 + 0.6 * max(0.0, Lp14 - L0)
    on_p = tau0
    for j in range(bl(bt, tau0 - 14.0), B):
        if sm[j] >= mid:
            on_p = bt[j]
            break
    aE, bE = bl(bt, on_p), bl(bt, on_p + 14.0)
    aL = bl(bt, max(on_p, bt[-1] - 14.0))
    E1 = (P[bE] - P[aE]) / (bE - aE) if bE > aE else Lp14
    E2 = (P[B] - P[aL]) / (B - aL) if B > aL else Lp14
    jp = bl(bt, on_p)
    post = sm[jp:]
    Lk = sorted(post)[min(len(post) - 1, int(0.9 * len(post)))] if post else Lp14
    lab = None
    if (E2 - L0) < 0.50 * max(0.0, Lk - L0) and (E2 - L0) < 0.15 and Lk - L0 >= 0.07:
        th = L0 + 0.5 * (Lk - L0)
        el = [t[q] for q in range(n) if act[q] and t[q] >= on_p and y[q] >= th]
        if len(el) >= 3 and el[-1] - el[0] >= 2.0:
            lab = "spike_recovery"
    if lab is None:
        Lp, np_ = wm(tau0 + 14.0, tau0 + 28.0)
        if Lp is None or np_ < 3:
            Lp, np_ = wm(tau0 + 14.0, bt[-1] + 1.0)
        if Lp is not None and np_ >= 3 and Lp - L0 < 0.5 * max(0.07, 2.5 * S0):
            return rule_c(t, y, act)
        a = bl(bt, on_p + 7.0)
        xs, ys = bt[a:], sm[a:]
        if len(xs) >= 5:
            mx = sum(xs) / len(xs)
            my = sum(ys) / len(ys)
            den = sum((x - mx) ** 2 for x in xs)
            if den > 0:
                sl = sum((x - mx) * (w - my) for x, w in zip(xs, ys)) / den
                rs = [w - (my + sl * (x - mx)) for x, w in zip(xs, ys)]
                sg = (sum(r * r for r in rs) / max(1, len(xs) - 2)) ** 0.5
                se = sg / (den ** 0.5)
                lab = "sustained_rise" if (sl >= max(0.002, 3.0 * se)
                        and sl * (xs[-1] - xs[0]) >= 0.05) else "step_stable"
        if lab is None:
            lab = ("sustained_rise" if E2 - E1 > max(0.05, 0.30 * max(0.0, E2 - L0))
                   else "step_stable")
    if lab == "sustained_rise":
        on = rise_on(bt, sm, tau0, on_p, L0, S0)
    elif lab == "spike_recovery":
        pk = max(range(jp, B), key=lambda q: sm[q]) if jp < B else jp
        th = L0 + 0.3 * (Lk - L0)
        q = pk
        while q - 1 >= 0 and sm[q - 1] >= th:
            q -= 1
        on = bt[q]
    else:
        on = on_p
    on = min(max(on, t[0]), t[-1])
    pr = [t[q] for q in range(n) if act[q] and t[q] < on]
    po = [t[q] for q in range(n) if act[q] and t[q] >= on]
    if not (len(pr) >= 6 and pr[-1] - pr[0] >= 10.0
            and len(po) >= 7 and po[-1] - po[0] >= 14.0):
        return rule_c(t, y, act)
    return lab, on


def rise_on(bt, sm, tau0, on_p, L0, S0=0.05):
    B = len(bt)
    lo = bl(bt, tau0 - 21.0)
    hi = bl(bt, on_p + 7.0)
    tl = L0 + max(0.05, 1.5 * S0)

    def slp(a, b):
        xs, ys = bt[a:b], sm[a:b]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den <= 0:
            return 0.0, my
        return sum((x - mx) * (w - my) for x, w in zip(xs, ys)) / den, my

    for j in range(max(0, lo), min(B - 3, hi + 1)):
        b = bl(bt, bt[j] + 7.0)
        if b - j < 4:
            b = bl(bt, bt[j] + 14.0)
        if b - j < 4:
            continue
        s, m = slp(j, b)
        if s >= 0.010 and m >= tl:
            return bt[j]
    return on_p


def rule_c(t, y, act):
    n = len(t)
    idx = [q for q in range(n) if act[q]]
    if len(idx) < 10:
        return "no_change", None
    base = median([y[q] for q in idx[:-5]]) if len(idx) > 5 else median([y[q] for q in idx])
    run = []
    for q in reversed(idx):
        if y[q] >= base + 0.07:
            run.append(q)
        else:
            break
    run.reverse()
    if 2 <= len(run) <= 5:
        tf = t[run[0]]
        pv = None
        for q in range(n):
            if act[q] and t[q] < tf:
                pv = t[q]
        tl = max(t[q] for q in range(n) if act[q])
        if pv is not None and tl - 0.5 * (pv + tf) < 7.0:
            er = [y[q] for q in idx if t[q] < t[0] + 28.0]
            tm = median([y[q] for q in run])
            if er and abs(median(er) - tm) < 0.07:
                return "no_change", None
            return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for fn in sorted(os.listdir(ind)):
        if not fn.endswith(".in"):
            continue
        lab, on = "insufficient_data", None
        try:
            with open(os.path.join(ind, fn), "r", encoding="utf-8") as f:
                d = json.load(f)
            ts, vs = d["timestamps"], d["values"]
            if len(ts) == len(vs) and len(ts) > 0:
                lab, on = solve(ts, vs)
        except Exception:
            lab, on = "insufficient_data", None
        with open(os.path.join(outd, fn[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": lab, "onset_time": on}) + "\n")


if __name__ == "__main__":
    main()
