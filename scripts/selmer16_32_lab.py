#!/usr/bin/env python3
"""
Laboratory for explicit unconditional 16-Selmer and 32-Selmer descent on the
twin-prime elliptic curve E_p : y^2 = x(x - 2)(x - p), p = 1 (mod 8), q = p - 2 prime.
"""
import sys, math, time
from cypari import pari

sys.path.insert(0, r"C:\Users\Leo\Desktop\Control Number Theory\estudo_2026-12-25")
from verify_beers_joshi_chen_8selmer import (
    is_prime, rep_a2_b2, is_x2_32y2, law1_ct, decoupled_ct8, make_g2, quartic_IJ
)

# =============================================================================
# 1. Unconditional 6D Z[i]-LLL conic solver (Cremona-Rusin / Simon over Z[i])
# =============================================================================

def round_div(num: int, den: int) -> int:
    if den < 0:
        num, den = -num, -den
    return (2 * num + den) // (2 * den)

def zi_divmod(a, b):
    ar, ai = int(pari.real(a)), int(pari.imag(a))
    br, bi = int(pari.real(b)), int(pari.imag(b))
    n = br * br + bi * bi
    qr = round_div(ar * br + ai * bi, n)
    qi = round_div(ai * br - ar * bi, n)
    q = pari(f"{qr} + ({qi})*I")
    return q, a - q * b

def zi_mod(a, b):
    return zi_divmod(a, b)[1]

def zi_gcdext(a, b):
    r0, r1 = a, b
    u0, u1 = pari(1), pari(0)
    v0, v1 = pari(0), pari(1)
    while r1 != 0:
        q, r2 = zi_divmod(r0, r1)
        r0, r1 = r1, r2
        u0, u1 = u1, u0 - q * u1
        v0, v1 = v1, v0 - q * v1
    return r0, u0, v0

def zi_sqrt_mod_prime(val_zi, pr_zi):
    pr_r, pr_i = int(pari.real(pr_zi)), int(pari.imag(pr_zi))
    norm_pr = pr_r * pr_r + pr_i * pr_i
    vr, vi = int(pari.real(val_zi)), int(pari.imag(val_zi))
    if norm_pr == 2:
        return pari(1) if ((vr + vi) % 2 == 1) else pari(0)
    if pr_r != 0 and pr_i != 0:
        ell = norm_pr
        i_mod = (-pr_r * pow(pr_i % ell, -1, ell)) % ell
        v_mod = (vr + vi * i_mod) % ell
        if v_mod == 0:
            return pari(0)
        return pari(int(pari.lift(pari.sqrt(pari(f"Mod({v_mod}, {ell})")))))
    else:
        ell = max(abs(pr_r), abs(pr_i))
        pol_t = pari.Mod(pari.Mod(1, ell) * ((vr % ell) + (vi % ell) * pari("t")), pari("t^2 + 1"))
        if pol_t == 0:
            return pari(0)
        q_ff = ell * ell
        Q_ts, s_ts = q_ff - 1, 0
        while Q_ts % 2 == 0:
            Q_ts //= 2
            s_ts += 1
        z = None
        for a0 in range(1, ell):
            for a1 in range(1, ell):
                cand = pari.Mod(pari.Mod(1, ell) * (a0 + a1 * pari("t")), pari("t^2 + 1"))
                if cand ** ((q_ff - 1) // 2) == -1:
                    z = cand
                    break
            if z is not None:
                break
        M_ts, c_ts, t_ts, R_ts = s_ts, z ** Q_ts, pol_t ** Q_ts, pol_t ** ((Q_ts + 1) // 2)
        while t_ts != 1:
            i_ts, tmp = 1, t_ts * t_ts
            while tmp != 1:
                tmp = tmp * tmp
                i_ts += 1
            b_ts = c_ts ** (1 << (M_ts - i_ts - 1))
            M_ts, c_ts, t_ts, R_ts = i_ts, b_ts * b_ts, t_ts * b_ts * b_ts, R_ts * b_ts
        rl = pari.lift(pari.lift(R_ts))
        return pari(f"{int(pari.polcoef(rl, 0))} + ({int(pari.polcoef(rl, 1))})*I")

def solve_diag_conic_Zi_LLL(a_zi, b_zi, c_zi):
    def gprimes(z):
        f = pari.factor(z)
        return [f[0][k] for k in range(len(f[0])) if int(pari.norm(f[0][k])) > 1]

    def inv_mod_zi(val, m):
        g, u, _ = zi_gcdext(val, m)
        assert int(pari.norm(g)) == 1
        return zi_mod(u / g, m)

    def crt_zi(mods_rems):
        if not mods_rems:
            return pari(1), pari(0)
        M, R = pari(1), pari(0)
        for m, r in mods_rems:
            g, u, _ = zi_gcdext(M, m)
            assert int(pari.norm(g)) == 1
            k = zi_mod((r - R) * u / g, m)
            R = zi_mod(R + M * k, M * m)
            M = M * m
        return M, R

    mc_list = [(pr, zi_sqrt_mod_prime(zi_mod(-b_zi * inv_mod_zi(a_zi, pr), pr), pr)) for pr in gprimes(c_zi)]
    mb_list = [(pr, zi_sqrt_mod_prime(zi_mod(-a_zi * inv_mod_zi(c_zi, pr), pr), pr)) for pr in gprimes(b_zi)]
    ma_list = [(pr, zi_sqrt_mod_prime(zi_mod(-c_zi * inv_mod_zi(b_zi, pr), pr), pr)) for pr in gprimes(a_zi)]
    Mc, Rc = crt_zi(mc_list)
    Mb, Rb = crt_zi(mb_list)
    Ma, Ra = crt_zi(ma_list)

    def zi_mat2(z):
        re, im = int(pari.real(z)), int(pari.imag(z))
        return [[re, -im], [im, re]]

    Cmat = [[0] * 12 for _ in range(6)]
    def put2(mat, r, c, z):
        m2 = zi_mat2(z)
        for dr in range(2):
            for dc in range(2):
                mat[r + dr][c + dc] += m2[dr][dc]
    put2(Cmat, 0, 0, pari(1)); put2(Cmat, 0, 2, -Rc); put2(Cmat, 0, 6, -Mc)
    put2(Cmat, 2, 0, -Rb); put2(Cmat, 2, 4, pari(1)); put2(Cmat, 2, 8, -Mb)
    put2(Cmat, 4, 2, pari(1)); put2(Cmat, 4, 4, -Ra); put2(Cmat, 4, 10, -Ma)

    C_pari = pari.matrix(6, 12, [Cmat[r][c] for r in range(6) for c in range(12)])
    K_pari = pari.matkerint(C_pari)
    B_cols = [[int(K_pari[col][row]) for row in range(6)] for col in range(6)]
    B_pari = pari.matrix(6, 6, [B_cols[col][row] for row in range(6) for col in range(6)])

    wa = max(1, int(round(math.sqrt(float(pari.norm(a_zi))) * 10**6)))
    wb = max(1, int(round(math.sqrt(float(pari.norm(b_zi))) * 10**6)))
    wc = max(1, int(round(math.sqrt(float(pari.norm(c_zi))) * 10**6)))
    W = pari.matdiagonal([wa, wa, wb, wb, wc, wc])
    G = B_pari.mattranspose() * W * B_pari
    U = pari.qflllgram(G)
    R = B_pari * U

    def to_zi3(vec):
        return (pari(f"{vec[0]}+({vec[1]})*I"), pari(f"{vec[2]}+({vec[3]})*I"), pari(f"{vec[4]}+({vec[5]})*I"))

    def is_zi_indep(basis, cand):
        M = pari.matrix(3, len(basis) + 1, [v[r] for r in range(3) for v in basis + [cand]])
        return int(pari.matrank(M)) == len(basis) + 1

    vecs = [to_zi3([int(R[col][row]) for row in range(6)]) for col in range(6)]
    zbasis = []
    for v in vecs:
        if is_zi_indep(zbasis, v):
            zbasis.append(v)
            if len(zbasis) == 3:
                break
    assert len(zbasis) == 3

    abc = a_zi * b_zi * c_zi
    def Bq(u, v):
        return a_zi * u[0] * v[0] + b_zi * u[1] * v[1] + c_zi * u[2] * v[2]

    Mtiny = [[Bq(zbasis[j], zbasis[k]) / abc for k in range(3)] for j in range(3)]
    for j in range(3):
        if Mtiny[j][j] == 0:
            return zbasis[j]

    # Try small Z[i] combinations; if needed, diagonalize Mtiny and recurse!
    small_zi = [pari(f"{r}+({im})*I") for r in range(-3, 4) for im in range(-3, 4)]
    for u0 in [pari(1), pari(0)]:
        for u1 in small_zi:
            for u2 in small_zi:
                if u0 == 0 and u1 == 0 and u2 == 0:
                    continue
                us = (u0, u1, u2)
                if sum(Mtiny[j][k] * us[j] * us[k] for j in range(3) for k in range(3)) == 0:
                    x = sum(us[j] * zbasis[j][0] for j in range(3))
                    y = sum(us[j] * zbasis[j][1] for j in range(3))
                    z = sum(us[j] * zbasis[j][2] for j in range(3))
                    assert a_zi * x * x + b_zi * y * y + c_zi * z * z == 0
                    return (x, y, z)
    raise RuntimeError(f"Mtiny had no small isotropic vector: {Mtiny}")

def solve_conic_Qi_LLL(A, B, C):
    Ap = pari(f"{A[0]} + ({A[1]})*I")
    Bp = pari(f"{B[0]} + ({B[1]})*I")
    Cp = pari(f"{C[0]} + ({C[1]})*I")
    Dp = Bp * Bp - 4 * Ap * Cp

    def div_sq(z):
        f = pari.factor(z)
        sq, sf = pari(1), z
        for k in range(len(f[0])):
            pr, ex = f[0][k], int(f[1][k])
            if ex >= 2:
                q_ex = ex // 2
                sq *= pr ** q_ex
                sf /= pr ** (2 * q_ex)
        return sf, sq

    D_sf, D_sq = div_sq(Dp)
    A_sf, A_sq = div_sq(Ap)
    g = pari.gcd(D_sf, A_sf)
    Wp, Y, U = solve_diag_conic_Zi_LLL(g, -D_sf / g, -A_sf / g)
    W = g * Wp
    d0 = 2 * Ap * A_sq * Y
    c0 = A_sq * (D_sq * W - Bp * Y)
    Z0 = Ap * D_sq * U
    gg = pari.gcd(pari.gcd(c0, d0), Z0)
    c0, d0, Z0 = c0 / gg, d0 / gg, Z0 / gg
    assert Ap * c0 * c0 + Bp * c0 * d0 + Cp * d0 * d0 == Z0 * Z0
    return c0, d0, Z0, Ap, Bp, Cp

# =============================================================================
# 2. Universal C3 and exact locally soluble 4-covering D2 of E'_p
# =============================================================================

def universal_p123(p: int):
    q = p - 2
    a, b = rep_a2_b2(p)
    A1, B1 = a - b, -(a + b)
    c0, c1, c2 = p + 2 + 2 * B1, 4 * A1, p + 2 - 2 * B1
    l0, m0, s0 = a + 1, b - 1, q
    Lc = 2 * c0 * l0 + c1 * m0
    Ld = c1 * l0 + 2 * c2 * m0
    p1 = [l0 * c0 - Lc, l0 * c1 - Ld, l0 * c2]
    p2 = [m0 * c0, m0 * c1 - Lc, m0 * c2 - Ld]
    p3 = [s0 * c0, s0 * c1, s0 * c2]
    g = 0
    for row in (p1, p2, p3):
        for v in row:
            g = math.gcd(g, abs(v))
    return [v // g for v in p1], [v // g for v in p2], [v // g for v in p3]

def build_Q123(c0, d0, Z0, Ap, Bp, Cp):
    Lc = 2 * Ap * c0 + Bp * d0
    Ld = Bp * c0 + 2 * Cp * d0
    Q1 = [c0 * Ap - Lc, c0 * Bp - Ld, c0 * Cp]
    Q2 = [d0 * Ap, d0 * Bp - Lc, d0 * Cp - Ld]
    Q3 = [Z0 * Ap, Z0 * Bp, Z0 * Cp]
    g = pari(0)
    for Q in (Q1, Q2, Q3):
        for el in Q:
            g = pari.gcd(g, el)
    return [el / g for el in Q1], [el / g for el in Q2], [el / g for el in Q3]

def compute_f4_coeffs(Q1, Q2, Q3):
    # Solve r*Q1 + s*Q2 + t*Q3 = mu^2 over Q(i)
    i_el = pari("Mod(t, t^2+1)")
    def to_nf(z):
        return int(pari.real(z)) + int(pari.imag(z)) * i_el
    M = pari.matrix(3, 3, [
        to_nf(Q1[0]), to_nf(Q2[0]), to_nf(Q3[0]),
        to_nf(Q1[1]), to_nf(Q2[1]), to_nf(Q3[1]),
        to_nf(Q1[2]), to_nf(Q2[2]), to_nf(Q3[2]),
    ])
    sol = pari.matsolve(M, pari.Col([0, 0, 1]))
    r, s, t_c = sol[0], sol[1], sol[2]
    def parts(el):
        el_l = pari.lift(el)
        return pari.polcoef(el_l, 0), pari.polcoef(el_l, 1)
    den = 1
    for el in (r, s, t_c):
        a0, a1 = parts(el)
        den = math.lcm(den, int(pari.denominator(a0)), int(pari.denominator(a1)))
    r, s, t_c = r * den, s * den, t_c * den
    vals = [int(parts(el)[k]) for el in (r, s, t_c) for k in (0, 1)]
    g = 0
    for v in vals:
        g = math.gcd(g, abs(v))
    return [v // g for v in vals]

def find_C3_local_f4(p1, p2, f4c, v):
    r0, r1, s0, s1, t0, t1 = f4c
    def eval_p(poly, c, d):
        return poly[0] * c * c + poly[1] * c * d + poly[2] * d * d
    if v == 2:
        def is_sq2(n):
            if n == 0:
                return False
            while n % 4 == 0:
                n //= 4
            return (n % 8) == 1
        for c in range(0, 64):
            for d in range(0, 64):
                if c % 2 == 0 and d % 2 == 0:
                    continue
                A = -eval_p(p2, c, d)
                B = eval_p(p1, c, d)
                N = A * A + B * B
                if not is_sq2(N):
                    continue
                sN = pari.sqrt(pari(f"{N} + O(2^28)"))
                for sgn in (1, -1):
                    w0_sq = (A + sgn * sN) / 2
                    vw = int(pari.valuation(w0_sq, 2))
                    if vw >= 22 or vw % 2 != 0:
                        continue
                    wu = int(pari.lift(w0_sq / pari(2) ** vw)) % 8
                    if wu == 1:
                        w0 = pari.sqrt(w0_sq)
                        w1 = B / (2 * w0)
                        re = r0 * c + s0 * d + t0 * w0 - t1 * w1
                        im = r1 * c + s1 * d + t1 * w0 + t0 * w1
                        f4v = re * re + im * im
                        fv = int(pari.valuation(f4v, 2))
                        if fv < 18:
                            unit = int(pari.lift(f4v / pari(2) ** fv)) % 8
                            return (2 ** (fv % 2)) * unit
        raise RuntimeError("No Q_2 point")
    else:
        prec = 16
        lim = max(60, min(v, 300))
        cands = [(1, 0), (0, 1)] + [(c, 1) for c in range(1, lim)] + [(1, d) for d in range(1, lim)]
        for c, d in cands:
            A = -eval_p(p2, c, d)
            B = eval_p(p1, c, d)
            N = A * A + B * B
            if N == 0:
                continue
            vN = int(pari.valuation(N, v))
            if vN % 2 != 0:
                continue
            Nu = (N // (v ** vN)) % v
            if pow(Nu, (v - 1) // 2, v) != 1:
                continue
            sN = pari.sqrt(pari(f"{N} + O({v}^{prec})"))
            for sgn in (1, -1):
                w0_sq = (A + sgn * sN) / 2
                vw = int(pari.valuation(w0_sq, v))
                if vw >= prec - 2 or vw % 2 != 0:
                    continue
                wu = int(pari.lift(w0_sq / pari(v) ** vw)) % v
                if wu == 0 or pow(wu, (v - 1) // 2, v) != 1:
                    continue
                w0 = pari.sqrt(w0_sq)
                w1 = B / (2 * w0)
                re = r0 * c + s0 * d + t0 * w0 - t1 * w1
                im = r1 * c + s1 * d + t1 * w0 + t0 * w1
                f4v = re * re + im * im
                fv = int(pari.valuation(f4v, v))
                if fv < prec - 4:
                    unit = int(pari.lift(f4v / pari(v) ** fv)) % v
                    if unit != 0:
                        if pow(unit, (v - 1) // 2, v) == 1:
                            return v ** (fv % 2)
                        else:
                            nr = 2
                            while pow(nr, (v - 1) // 2, v) == 1:
                                nr += 1
                            return (v ** (fv % 2)) * nr
        raise RuntimeError(f"No Q_{v} point")

def find_pi_for_D2(p: int):
    """Build Q1, Q2, Q3 and find exact pi in Z[i] making D2 everywhere locally soluble."""
    q = p - 2
    p1, p2, p3 = universal_p123(p)
    c0, d0, Z0, Ap, Bp, Cp = solve_conic_Qi_LLL((-p2[0], p1[0]), (-p2[1], p1[1]), (-p2[2], p1[2]))
    Q1, Q2, Q3 = build_Q123(c0, d0, Z0, Ap, Bp, Cp)
    f4c = compute_f4_coeffs(Q1, Q2, Q3)
    r0, r1, s0, s1, t0, t1 = f4c
    bad = {2, p, q}
    for num in (r0 * r0 + r1 * r1, s0 * s0 + s1 * s1, t0 * t0 + t1 * t1):
        if num > 1:
            fac = pari.factor(num)
            for k in range(len(fac[0])):
                bad.add(int(fac[0][k]))
    pair_q = 1
    odd_extras = []
    f4_2 = f4_p = f4_q = None
    for v in sorted(bad):
        fv = find_C3_local_f4(p1, p2, f4c, v)
        pair_q *= int(pari.hilbert(fv, q, v))
        if v == 2:
            f4_2 = fv
        elif v == p:
            f4_p = fv
        elif v == q:
            f4_q = fv
        elif fv % v == 0:
            odd_extras.append(v)
    return Q1, Q2, Q3, pair_q, f4_2, f4_p, f4_q, odd_extras, (c0, d0, Z0, p1, p2)

if __name__ == "__main__":
    for p in [313, 1153, 1321, 2113, 2593, 4273, 4801, 19753, 27409]:
        t0 = time.time()
        Q1, Q2, Q3, pq, f2, fp, fq, ex = find_pi_for_D2(p)
        ct8 = decoupled_ct8(p, use_plus_y=True)
        assert pq == ct8, f"MISMATCH at p={p}: {pq} vs {ct8}"
        print(f"p={p:5d} [{time.time()-t0:.2f}s]: <C3,q>={pq:+d}==CT8 OK | f2={f2}, fp={fp}, fq={fq}, extras={ex}")
