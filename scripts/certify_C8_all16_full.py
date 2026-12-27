#!/usr/bin/env python3
"""
Standalone Deterministic Certification of Stamminger Fake 8-Selmer & All 16 C_8^+- Coverings
for Artigo 9 (requires only sibling modules in the same directory):
  - Calls pari.setrand(1) before each prime for 100% deterministic, reproducible models.
  - Enforces exact theoretical local-image completeness #im(delta_fake, v) == sqrt(#H_v)
    (by local Tate duality / maximal isotropy on H_v = ker(N : M_{2,v}*/(M_{2,v}*^2 Q_v*) -> Q_v*/Q_v*^2))
    via hard assertions at EVERY place v in S_bad.
  - Certifies p = 2113 (|Sel_fake| = 0, bnfcertify = 1), p = 19753 (|Sel_fake| = 4, 8 curves C_8^+-),
    and p = 27409 (|Sel_fake| = 4, 8 curves C_8^+-) across S_bad, all primes <= 10^6 dividing det(M_ell1),
    all primes dividing c_Q, and R.
  - Saves full defining equations/matrices (pol_M2, S1, S2, ell1, Q_vec, c_Q, xi, a_xi) of all 16
    explicit curves to C8_certified_all16_a4.json.
"""
import json, math, os, random, sys, time
import cypari

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

pari = cypari.pari
pari.allocatemem(512 * 10**6, 2 * 10**9, silent=True)

import stamminger_C8 as sc


def expected_local_image_size(M2_bnf, ell: int) -> int:
    """Exact theoretical cardinality sqrt(#H_v) of im(D_2(Q_v) -> M_{2,v}*/(M_{2,v}*^2 Q_v*))
    by local Tate duality (maximal isotropy inside H_v = ker(N_{M_{2,v}/Q_v}))."""
    prs = pari.idealprimedec(M2_bnf, ell)
    degs = [(int(pr[2]), int(pr[3])) for pr in prs]
    if ell == 2:
        m2_sq_dim = sum(e * f + 2 for e, f in degs)
        bid_list = [pari.idealstar(M2_bnf, pari.idealpow(M2_bnf, pr, 2 * int(pr[2]) + 1), 2) for pr in prs]
        def is_sq_all_2(k):
            for pr, bid in zip(prs, bid_list):
                v = int(pari.idealval(M2_bnf, k, pr))
                if v % 2 != 0: return False
                pi_p = pari.nfbasistoalg(M2_bnf, pr[1])
                u = pari(k) * (pi_p ** (-v))
                lg, cy = pari.ideallog(M2_bnf, u, bid), bid[1][1]
                if any(int(cy[i]) % 2 == 0 and int(lg[i]) % 2 != 0 for i in range(len(cy))): return False
            return True
        ker_q = sum(1 for k in (1, -1, 3, -3, 2, -2, 6, -6) if is_sq_all_2(k))
        quot_sz = 1 << (m2_sq_dim - (3 - (ker_q.bit_length() - 1)))
        norm_gens = set()
        for pr, bid in zip(prs, bid_list):
            gens = [pari.nfbasistoalg(M2_bnf, pr[1])] + [pari.nfbasistoalg(M2_bnf, g) for g in bid[1][2]]
            for g in gens:
                r = pari.norm(g)
                val = int(pari.numerator(r)) * int(pari.denominator(r))
                vv = v_p(val, 2)
                norm_gens.add((vv % 2, (val // (2 ** vv)) % 8))
        grp = {(0, 1)}
        changed = True
        while changed:
            changed = False
            for x in list(grp):
                for y in norm_gens:
                    z = ((x[0] + y[0]) % 2, (x[1] * y[1]) % 8)
                    if z not in grp:
                        grp.add(z); changed = True
        H_sz = quot_sz // len(grp)
    else:
        m2_sq_dim = 2 * len(degs)
        nr = next(g for g in range(2, ell) if pow(g, (ell - 1) // 2, ell) == ell - 1)
        bid_list = [pari.idealstar(M2_bnf, pr, 2) for pr in prs]
        def is_sq_all_odd(k):
            for pr, bid in zip(prs, bid_list):
                v = int(pari.idealval(M2_bnf, k, pr))
                if v % 2 != 0: return False
                pi_p = pari(ell) if int(pr[2]) == 1 else pari.nfbasistoalg(M2_bnf, pr[1])
                u = pari(k) * (pi_p ** (-v))
                lg, cy = pari.ideallog(M2_bnf, u, bid), bid[1][1]
                if any(int(cy[i]) % 2 == 0 and int(lg[i]) % 2 != 0 for i in range(len(cy))): return False
            return True
        ker_q = sum(1 for k in (1, nr, ell, nr * ell) if is_sq_all_odd(k))
        quot_dim = m2_sq_dim - (2 - (ker_q.bit_length() - 1))
        im_N_dim = 2 if any((e * f) % 2 == 1 for e, f in degs) else 1
        H_sz = 1 << (quot_dim - im_N_dim)
    s = math.isqrt(H_sz)
    assert s * s == H_sz
    return s


def v_p(n: int, ell: int) -> int:
    if n == 0:
        return 999
    v = 0
    while n % ell == 0:
        n //= ell
        v += 1
    return v


def mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mt(A):
    return [[A[j][i] for j in range(4)] for i in range(4)]


def rat_sqrt(r):
    num, den = int(pari.numerator(r)), int(pari.denominator(r))
    sn, sd = math.isqrt(num), math.isqrt(den)
    assert sn * sn == num and sd * sd == den
    return pari(sn) / pari(sd)


def full_minimize_at_q(M1i, M2i, q: int):
    """CFS minimization of a quadric pencil (S_1, S_2) at an odd prime q:
    alternates removing proportional combinations modulo q and blowing up the common kernel modulo q."""
    T_tot = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    Q1, Q2 = [list(r) for r in M1i], [list(r) for r in M2i]
    for _ in range(10):
        for Q in (Q1, Q2):
            vc = min(v_p(Q[r][c], q) for r in range(4) for c in range(4) if Q[r][c] != 0)
            if vc > 0:
                for r in range(4):
                    for c in range(4):
                        Q[r][c] //= q ** vc
        nz = next(((r, c) for r in range(4) for c in range(4) if Q2[r][c] % q != 0), None)
        if nz is not None:
            lam = (-Q1[nz[0]][nz[1]] * pow(Q2[nz[0]][nz[1]] % q, -1, q)) % q
            if all((Q1[r][c] + lam * Q2[r][c]) % q == 0 for r in range(4) for c in range(4)):
                Q1 = [[(Q1[r][c] + lam * Q2[r][c]) // q for c in range(4)] for r in range(4)]
                continue
        Pstack = pari.matrix(8, 4, [Q1[r][c] if r < 4 else Q2[r - 4][c] for r in range(8) for c in range(4)])
        K = pari.matker(pari.Mod(Pstack, q))
        dimK = len(K)
        if dimK == 0:
            break
        cols = [[int(pari.lift(K[c][r])) for r in range(4)] for c in range(dimK)]
        basis = list(cols)
        for e_i in range(4):
            cand = [1 if r == e_i else 0 for r in range(4)]
            test_M = pari.matrix(
                4, len(basis) + 1,
                [basis[c][r] if c < len(basis) else cand[r] for r in range(4) for c in range(len(basis) + 1)],
            )
            if int(pari.matrank(pari.Mod(test_M, q))) == len(basis) + 1:
                basis.append(cand)
            if len(basis) == 4:
                break
        Ti = [[basis[c][r] * (1 if c < dimK else q) for c in range(4)] for r in range(4)]
        Q1 = mm(mm(mt(Ti), Q1), Ti)
        Q2 = mm(mm(mt(Ti), Q2), Ti)
        T_tot = mm(T_tot, Ti)
    return Q1, Q2, T_tot


def lift_py(A1, A2, x0, ell: int, prec: int = 24):
    """Pure-Python multivariate Hensel lifting on {x^T A1 x = 0, x^T A2 x = 0}."""
    f_idx = next((i for i in range(4) if x0[i] % ell != 0), None)
    if f_idx is None:
        return None
    free = [i for i in range(4) if i != f_idx]

    def Fv(x):
        return (
            sum(A1[i][j] * x[i] * x[j] for i in range(4) for j in range(4)),
            sum(A2[i][j] * x[i] * x[j] for i in range(4) for j in range(4)),
        )

    def Jm(x):
        return (
            [2 * sum(A1[i][j] * x[j] for j in range(4)) for i in free],
            [2 * sum(A2[i][j] * x[j] for j in range(4)) for i in free],
        )

    r1, r2 = Jm(x0)
    best_pair, best_v = None, 999
    for a in range(3):
        for b in range(a + 1, 3):
            vd = v_p(r1[a] * r2[b] - r1[b] * r2[a], ell)
            if vd < best_v:
                best_v, best_pair = vd, (a, b)
    if best_pair is None or best_v >= 10:
        return None
    v1, v2 = Fv(x0)
    k0 = min(v_p(v1, ell), v_p(v2, ell))
    if k0 <= 2 * best_v:
        return None
    i1, i2 = free[best_pair[0]], free[best_pair[1]]
    a, b = best_pair
    x = list(x0)
    mod_cur = ell ** k0
    target_mod = ell ** prec
    while mod_cur < target_mod:
        next_mod = min(target_mod, mod_cur * mod_cur // (ell ** (2 * best_v)))
        if next_mod <= mod_cur:
            next_mod = mod_cur * ell
        v1, v2 = Fv(x)
        r1, r2 = Jm(x)
        det = r1[a] * r2[b] - r1[b] * r2[a]
        d_scale = ell ** best_v
        inv_det = pow((det // d_scale) % next_mod, -1, next_mod)
        dx1 = (((r2[b] * v1 - r1[b] * v2) // d_scale) * inv_det) % next_mod
        dx2 = (((-r2[a] * v1 + r1[a] * v2) // d_scale) * inv_det) % next_mod
        x[i1] = (x[i1] - dx1) % next_mod
        x[i2] = (x[i2] - dx2) % next_mod
        mod_cur = next_mod
    v1, v2 = Fv(x)
    return x if min(v_p(v1, ell), v_p(v2, ell)) >= prec - 2 else None


def sample_minimized_odd(data, ell: int, max_pts: int = 80):
    M1i = [[int(data["M1"][r][c]) for c in range(4)] for r in range(4)]
    M2i = [[int(data["M2"][r][c]) for c in range(4)] for r in range(4)]
    Q1, Q2, T_tot = full_minimize_at_q(M1i, M2i, ell)
    pts = list(orig_sampler(data, ell, max_pts=40))
    f1s = "+".join(f"({Q1[r][c] % ell})*v{r}*v{c}" for r in range(4) for c in range(4))
    f2s = "+".join(f"({Q2[r][c] % ell})*v{r}*v{c}" for r in range(4) for c in range(4))
    rng = random.Random(2026 + ell)
    found = 0
    for trial in range(120):
        if found >= max_pts:
            break
        t = rng.randrange(ell)
        sl = [f"x,{t},y,1", f"x,y,{t},1", f"1,x,{t},y", f"{t},x,1,y"][trial % 4]
        p1 = pari(f"substvec({f1s}, [v0,v1,v2,v3], [{sl}])")
        p2 = pari(f"substvec({f2s}, [v0,v1,v2,v3], [{sl}])")
        res = pari.polresultant(p1, p2, pari("x"))
        if pari.Mod(res, ell) == 0:
            continue
        for yr in pari.polrootsmod(res, ell):
            yi = int(pari.lift(yr))
            f1x = pari.subst(p1, pari("y"), yi)
            if pari.Mod(f1x, ell) == 0:
                continue
            for xr in pari.polrootsmod(f1x, ell):
                xi = int(pari.lift(xr))
                if int(pari.lift(pari.subst(pari.subst(p2, pari("y"), yi), pari("x"), xi))) % ell == 0:
                    y0 = [[xi, t, yi, 1], [xi, yi, t, 1], [1, xi, t, yi], [t, xi, 1, yi]][trial % 4]
                    yl = lift_py(Q1, Q2, y0, ell, prec=14)
                    if yl is not None:
                        x_int = [sum(T_tot[r][c] * yl[c] for c in range(4)) for r in range(4)]
                        gv = min(v_p(c, ell) for c in x_int if c != 0)
                        pts.append([c // (ell ** gv) for c in x_int])
                        found += 1
    return pts


def sample_full_2(data):
    M1i = [[int(data["M1"][r][c]) for c in range(4)] for r in range(4)]
    M2i = [[int(data["M2"][r][c]) for c in range(4)] for r in range(4)]
    c1 = min(v_p(M1i[r][c], 2) for r in range(4) for c in range(4) if M1i[r][c] != 0)
    c2 = min(v_p(M2i[r][c], 2) for r in range(4) for c in range(4) if M2i[r][c] != 0)
    A1 = [[M1i[r][c] >> c1 for c in range(4)] for r in range(4)]
    A2 = [[M2i[r][c] >> c2 for c in range(4)] for r in range(4)]
    pts = list(orig_sampler(data, 2, max_pts=60))
    rng = random.Random(2026)
    for f_idx in range(4):
        free = [i for i in range(4) if i != f_idx]
        cnt = 0
        for _ in range(30000):
            x0 = [0, 0, 0, 0]
            x0[f_idx] = 1
            for fi in free:
                x0[fi] = rng.randrange(128)
            v1 = sum(A1[i][j] * x0[i] * x0[j] for i in range(4) for j in range(4))
            if v1 & 31:
                continue
            v2 = sum(A2[i][j] * x0[i] * x0[j] for i in range(4) for j in range(4))
            if v2 & 31:
                continue
            pl = lift_py(A1, A2, x0, 2, prec=30)
            if pl is not None:
                pts.append(pl)
                cnt += 1
                if cnt >= 120:
                    break
    return pts


def certify_local_signs_ell(M2_bnf, val, target_norm_val, ell: int, prs_ell, bid_cache):
    """Return certified signs in {'+', '-'} of N(Y)/target_norm_val where Y^2 = val in M_2 tensor Q_ell."""
    # If any prime pr | ell has odd local degree e*f, flipping Y_pr -> -Y_pr flips N(Y) -> -N(Y)!
    if any((int(pr[2]) * int(pr[3])) % 2 == 1 for pr in prs_ell):
        return ["+", "-"]
    # Otherwise every local factor has even degree (e.g., e=4,f=1 at ell=2, or two f=2 primes at ell=q):
    # compute exact square root modulo pr^(2e+1) at each pr | ell via ideallog and multiply their norms!
    if len(prs_ell) == 1:
        pr = prs_ell[0]
        e_pr = int(pr[2])
        v = int(pari.idealval(M2_bnf, val, pr))
        if v % 2 != 0:
            return []
        pi_pr = pari.nfbasistoalg(M2_bnf, pr[1])
        u = val * (pi_pr ** (-v))
        key = (ell, str(pr[1]))
        if key not in bid_cache:
            mod_id = pari.idealpow(M2_bnf, pr, 2 * e_pr + 1) if ell == 2 else pr
            bid_cache[key] = pari.idealstar(M2_bnf, mod_id, 2)
        bid = bid_cache[key]
        log_u = pari.ideallog(M2_bnf, u, bid)
        cyc_u, gens_u = bid[1][1], bid[1][2]
        mod_q = 16 if ell == 2 else ell
        NY_u = 1
        for idx in range(len(cyc_u)):
            c_i, l_i = int(cyc_u[idx]), int(log_u[idx])
            if c_i % 2 == 0:
                if l_i % 2 != 0:
                    return []
                ex = l_i // 2
            else:
                ex = (l_i * pow(2, -1, c_i)) % c_i
            if ex:
                ng = pari.norm(pari.nfbasistoalg(M2_bnf, gens_u[idx]))
                ng_m = (int(pari.numerator(ng)) * pow(int(pari.denominator(ng)) % mod_q, -1, mod_q)) % mod_q
                NY_u = (NY_u * pow(ng_m, ex, mod_q)) % mod_q
        npi = pari.norm(pi_pr) ** (v // 2)
        rat_unit = pari(NY_u) * npi / target_norm_val
        num_r, den_r = int(pari.numerator(rat_unit)), int(pari.denominator(rat_unit))
        assert v_p(num_r, ell) == v_p(den_r, ell)
        vr = v_p(num_r, ell)
        nu, du = (num_r // (ell ** vr)) % mod_q, (den_r // (ell ** vr)) % mod_q
        r_mod = (nu * pow(du, -1, mod_q)) % mod_q
        if r_mod == 1:
            return ["+"]
        if r_mod == mod_q - 1:
            return ["-"]
        return []
    # Multiple even-degree primes (e.g., two f=2 unramified primes at ell=q or odd primes):
    mod_id = pari.matid(4)
    v_list = []
    for pr in prs_ell:
        v = int(pari.idealval(M2_bnf, val, pr))
        if v % 2 != 0:
            return []
        v_list.append(v)
        mod_id = pari.idealmul(M2_bnf, mod_id, pr)
    if len(set(v_list)) == 1:
        v0 = v_list[0]
        u = val / (pari(ell) ** v0)
        key = (ell, "ALL_PR")
        if key not in bid_cache:
            bid_cache[key] = pari.idealstar(M2_bnf, mod_id, 2)
        bid = bid_cache[key]
        log_u = pari.ideallog(M2_bnf, u, bid)
        cyc_u, gens_u = bid[1][1], bid[1][2]
        NY_u = 1
        for idx in range(len(cyc_u)):
            c_i, l_i = int(cyc_u[idx]), int(log_u[idx])
            if c_i % 2 == 0:
                if l_i % 2 != 0:
                    return []
                ex = l_i // 2
            else:
                ex = (l_i * pow(2, -1, c_i)) % c_i
            if ex:
                ng = pari.norm(pari.nfbasistoalg(M2_bnf, gens_u[idx]))
                ng_m = (int(pari.numerator(ng)) * pow(int(pari.denominator(ng)) % ell, -1, ell)) % ell
                NY_u = (NY_u * pow(ng_m, ex, ell)) % ell
        rat_unit = pari(NY_u) * (pari(ell) ** (2 * v0)) / target_norm_val
        num_r, den_r = int(pari.numerator(rat_unit)), int(pari.denominator(rat_unit))
        vr = v_p(num_r, ell)
        assert vr == v_p(den_r, ell)
        r_mod = ((num_r // (ell ** vr)) * pow((den_r // (ell ** vr)) % ell, -1, ell)) % ell
        if r_mod == 1:
            return ["+"]
        if r_mod == ell - 1:
            return ["-"]
    return []


orig_sampler = sc.sample_local_points_D2


def complete_sampler(data, ell, max_pts=200):
    if ell == 2:
        return sample_full_2(data)
    if ell == data["q"]:
        return sample_minimized_odd(data, ell, max_pts=80)
    pts = list(orig_sampler(data, ell, max_pts=max_pts))
    if ell != data["p"]:
        pts.extend(sample_minimized_odd(data, ell, max_pts=80))
    return pts


sc.sample_local_points_D2 = complete_sampler


def assert_all_local_images_complete(data):
    M2_bnf, ell1 = data["M2_bnf"], data["ell1"]
    bid_cache = {}
    sizes = {}
    for ell in data["S_bad"]:
        exp_sz = expected_local_image_size(M2_bnf, ell)
        prs_ell = pari.idealprimedec(M2_bnf, ell)
        pts_ell = complete_sampler(data, ell)
        classes = []
        for pt in pts_ell:
            val = sum(ell1[i] * pt[i] for i in range(4))
            if val == 0:
                continue
            if not any(sc.same_class_local(M2_bnf, val, c, ell, prs_ell, bid_cache) for c in classes):
                classes.append(val)
        assert len(classes) == exp_sz, (
            f"Incomplete local image at p={data['p']}, v={ell}: got {len(classes)}, expected sqrt(#H_v)={exp_sz}"
        )
        sizes[str(ell)] = {"sampled": len(classes), "theoretical_sqrt_Hv": exp_sz}
    return sizes


def main():
    out = {}
    for p in (2113, 19753, 27409):
        t0 = time.time()
        pari.setrand(1)
        print(f"\n================ DETERMINISTIC FULL CERTIFICATION: p = {p} ================")
        data = sc.build_D2_and_ell1(p)
        cert = int(pari.bnfcertify(data["M2_bnf"]))
        assert cert == 1
        loc_sizes = assert_all_local_images_complete(data)
        print(f"  [PASS] Local-image completeness ASSERTED at ALL v in S_bad: {loc_sizes}")
        sel = sc.compute_fake_8selmer(data)
        print(f"  p={p}: bnfcertify(M2)={cert}, |Sel_fake^(2)(D2/Q)| = {len(sel)}")

        entry = {
            "p": p,
            "q": data["q"],
            "pari_seed": 1,
            "bnfcertify_M2": cert,
            "pol_M2": str(data["pol_M2"]),
            "S_bad_D2": list(data["S_bad"]),
            "local_image_sizes_verified": loc_sizes,
            "S1": [[int(data["M1"][r][c]) for c in range(4)] for r in range(4)],
            "S2": [[int(data["M2"][r][c]) for c in range(4)] for r in range(4)],
            "ell1": [str(pari.lift(e)) for e in data["ell1"]],
            "Q_vec": [str(z) for z in data["Q_vec"]],
            "c_Q": str(data["c_Q"]),
            "num_Sel_fake": len(sel),
            "xi_certificates": [],
        }

        if p == 2113:
            assert len(sel) == 0
            entry["elapsed_s"] = round(time.time() - t0, 2)
            out[str(p)] = entry
            continue

        assert len(sel) == 4
        # Collect ALL primes <= 10^6 dividing det(M_ell) AND ALL primes dividing c_Q (exact!)
        M_ell_det = abs(int(pari.numerator(pari.matdet(data["M_ell"])))) * abs(int(pari.denominator(pari.matdet(data["M_ell"]))))
        fac_det = pari.factor(M_ell_det, 10**6)
        det_primes = {int(fac_det[0][i]) for i in range(len(fac_det[0])) if int(fac_det[0][i]) <= 10**6}
        cQ_num_den = abs(int(pari.numerator(data["c_Q"]))) * abs(int(pari.denominator(data["c_Q"])))
        fac_cQ = pari.factor(cQ_num_den)
        cQ_primes = {int(fac_cQ[0][i]) for i in range(len(fac_cQ[0]))}
        check_primes = sorted(set(data["S_bad"]) | det_primes | cQ_primes)
        entry["det_Mell_primes_le_1e6"] = sorted(det_primes)
        entry["c_Q_primes"] = sorted(cQ_primes)
        entry["S_model_checked"] = check_primes
        print(f"  Model extra primes: det(M_ell)<=1e6={sorted(det_primes)}, c_Q={sorted(cQ_primes)}")
        print(f"  Checking ALL 8 curves C_8^+- across primes {check_primes} + R ...")

        M2_bnf, ell1, Q_vec, c_Q = data["M2_bnf"], data["ell1"], data["Q_vec"], data["c_Q"]
        # Pre-sample points at every prime in check_primes
        pts_by_ell = {}
        for ell in check_primes:
            if ell == 2:
                pts_by_ell[ell] = sample_full_2(data)
            else:
                pts_by_ell[ell] = sample_minimized_odd(data, ell, max_pts=80)

        # Sample real points on D_2(R) via C3_data stereographic map
        Q1c, Q2c, Q3c, pi_zi, c0_c, d0_c, Z0_c, p1_c, p2_c = data["C3_data"]
        # Quick real check: evaluate Q_vec on integer approximations of D_2(R) via orig_sampler at v = 101?
        # Even better: directly solve F_2(x)=G_2(x)=0 over R by fixing x3=1, x2=t in [-5, 5]!
        M1f = [[float(data["M1"][r][c]) for c in range(4)] for r in range(4)]
        M2f = [[float(data["M2"][r][c]) for c in range(4)] for r in range(4)]
        # Use PARI real roots of resultant for real points on D_2(R)!
        real_signs_Q = set()
        f1r = "+".join(f"({int(data['M1'][r][c])})*v{r}*v{c}" for r in range(4) for c in range(4))
        f2r = "+".join(f"({int(data['M2'][r][c])})*v{r}*v{c}" for r in range(4) for c in range(4))
        for t in range(-15, 16):
            p1_r = pari(f"substvec({f1r}, [v0,v1,v2,v3], [x,{t},y,1])")
            p2_r = pari(f"substvec({f2r}, [v0,v1,v2,v3], [x,{t},y,1])")
            res_r = pari.polresultant(p1_r, p2_r, pari("x"))
            if res_r == 0:
                continue
            for yr in pari.polrootsreal(res_r):
                f1x = pari.subst(p1_r, pari("y"), yr)
                if pari.poldegree(f1x) < 1:
                    continue
                for xr in pari.polrootsreal(f1x):
                    v2r = pari.abs(pari.subst(pari.subst(p2_r, pari("y"), yr), pari("x"), xr))
                    scale_r = pari.abs(pari.subst(pari.subst(p1_r, pari("y"), yr), pari("x"), xr)) + pari(1)
                    if v2r < pari("1e-6") * scale_r:
                        qv = sc.eval_qvec(Q_vec, [xr, pari(t), yr, pari(1)])
                        sg = int(pari.sign(qv))
                        if sg > 0:
                            real_signs_Q.add("+")
                        elif sg < 0:
                            real_signs_Q.add("-")
            if len(real_signs_Q) == 2:
                break
        assert real_signs_Q == {"+", "-"}, f"Real Q signs incomplete: {real_signs_Q}"
        entry["real_signs_certified"] = sorted(real_signs_Q)

        bid_cache = {}
        for idx, xi in enumerate(sel):
            a_xi = rat_sqrt(pari.norm(xi) / c_Q)
            loc_cert = {}
            for ell in check_primes:
                prs_ell = pari.idealprimedec(M2_bnf, ell)
                if ell == 2:
                    k_list = (1, -1, 3, -3, 2, -2, 6, -6)
                else:
                    nr = next(g for g in range(2, ell) if pow(g, (ell - 1) // 2, ell) == ell - 1)
                    k_list = (1, nr, ell, nr * ell)
                signs_seen = set()
                for pt in pts_by_ell[ell]:
                    el_v = sum(ell1[i] * pt[i] for i in range(4))
                    if el_v == 0:
                        continue
                    for k in k_list:
                        val = el_v * k / xi
                        if all(sc.is_square_in_M2_pr(M2_bnf, val, pr, bid_cache) for pr in prs_ell):
                            Q_val = sc.eval_qvec(Q_vec, pt)
                            target = pari(k * k) * pari(Q_val) / a_xi
                            for sg in certify_local_signs_ell(M2_bnf, val, target, ell, prs_ell, bid_cache):
                                signs_seen.add(sg)
                            if len(signs_seen) == 2:
                                break
                    if len(signs_seen) == 2:
                        break
                assert signs_seen == {"+", "-"}, f"p={p}, xi[{idx}], ell={ell}: only got {signs_seen}!"
                loc_cert[str(ell)] = sorted(signs_seen)
            entry["xi_certificates"].append({
                "index": idx,
                "xi": str(pari.lift(xi)),
                "a_xi": str(a_xi),
                "local_signs_certified": loc_cert,
            })
            print(f"    xi[{idx}]: ALL {len(check_primes)} primes + R certified BOTH ['+', '-']!")

        entry["elapsed_s"] = round(time.time() - t0, 2)
        out[str(p)] = entry

    out_path = os.path.join(HERE, "C8_certified_all16_a4.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n=== SAVED COMPLETE 16-CURVE CERTIFICATE TO {out_path} (100% PASS) ===")


if __name__ == "__main__":
    main()
