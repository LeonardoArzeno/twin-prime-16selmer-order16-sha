#!/usr/bin/env python3
"""
Explicit Stamminger 8-descent on D_2:
  1. Computes Stamminger's fake 8-Selmer set Sel_fake^(2)(D_2 / Q) <= M_2^* / M_2^{*2} Q^*
  2. Constructs the explicit 8-coverings C_8^+ and C_8^- = {G_1 = G_2 = G_3^{+-} = 0} in P^3_Q
     with explicit degree-4 covering morphism phi_8 : C_8^{+-} -> D_2 (representing elements of
     order 8 in Sha(E'_p/Q) and order 16 in Sha(E_p/Q) for p = 19753, 27409!).
"""
import os, sys, math, time
from cypari import pari

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selmer16_32_lab import find_pi_for_D2, rep_a2_b2
from test_16selmer_v2 import zi_sq
from solve_gamma1_fast import reduce_D_in_M2, solve_norm_L8_M2
from run_16selmer import (
    MONOMS2, MONOM2_IDX, MONOMS4, MONOM4_IDX,
    mat4_to_qvec, mul_qvec, eval_qvec,
    check_in_ideal_deg4, build_M1_M2_exact
)


def build_D2_and_ell1(p: int, bach_bound=0.01):
    """Build D_2 = {F_2 = G_2 = 0}, M2_bnf, tangent plane ell1 in M2[x], Q in Q[x], c_Q in Q_{>0}^*
    satisfying N_{M2/Q}(ell1) == c_Q * Q^2 (mod <F_2, G_2>)."""
    t0 = time.time()
    q = p - 2
    a, b = rep_a2_b2(p)
    A1, B1 = a - b, -(a + b)

    Q1, Q2, Q3, pq, f2, fp, fq, ex, (c0_c, d0_c, Z0_c, p1, p2) = find_pi_for_D2(p)
    assert pq == 1
    pi_zi = pari(1)
    for ell in ex:
        f = pari.factor(pari(ell) + pari("0*I"))
        pi_zi *= f[0][0]
    M1, M2 = build_M1_M2_exact(Q1, Q2, pi_zi)
    f2_q, g2_q = mat4_to_qvec(M1), mat4_to_qvec(M2)

    X_var = pari("X")
    F_pol = pari.matdet(pari.matrix(4, 4, [M1[r][c]*X_var + M2[r][c] for r in range(4) for c in range(4)]))
    aF, bF, cF, dF, eF = [pari.polcoef(F_pol, 4-k) for k in range(5)]
    IF = 12*aF*eF - 3*bF*dF + cF*cF
    JF = 72*aF*cF*eF - 27*aF*dF*dF - 27*bF*bF*eF + 9*bF*cF*dF - 2*cF*cF*cF
    IE = 16*(4*(p+2)**2 - 3*q*q)
    JE = 128*(p+2)*(9*q*q - 8*(p+2)**2)
    scale_phi = (JF * IE) / (JE * IF)
    S_bad = {2, p, q}
    for num in (abs(int(pari.numerator(scale_phi))), abs(int(pari.denominator(scale_phi)))):
        if num > 1:
            fs = pari.factor(num)
            for k in range(len(fs[0])):
                S_bad.add(int(fs[0][k]))

    c2_q = 4*Q1[0]*Q1[2] - Q1[1]*Q1[1]
    c1_q = 4*Q1[0]*Q2[2] + 4*Q2[0]*Q1[2] - 2*Q1[1]*Q2[1]
    c0_q = 4*Q2[0]*Q2[2] - Q2[1]*Q2[1]
    disc_q = c1_q*c1_q - 4*c2_q*c0_q
    delta_zi = pari(f"{-A1} + ({B1})*I")
    for u_d in [pari(1), pari(-1), pari("I"), pari("-I")]:
        sr = zi_sq(disc_q / (u_d * delta_zi))
        if sr is not None:
            delta_zi = u_d * delta_zi
            sqrt_ratio = sr
            break
    dr, di = int(pari.real(delta_zi)), int(pari.imag(delta_zi))
    pol_M2 = f"y^4 - ({2*dr})*y^2 + {2*p}"
    M2_bnf = pari.bnfinit(pol_M2, 1)
    s_el = pari(f"Mod(y, {pol_M2})")
    i_M2 = (s_el*s_el - dr) / di
    def zi_to_M2(z): return pari.real(z) + pari.imag(z)*i_M2
    def conj_zi(z): return pari.real(z) - pari.imag(z)*pari("I")

    lam1 = (-zi_to_M2(c1_q) + zi_to_M2(sqrt_ratio)*s_el) / (2 * zi_to_M2(c2_q))
    pi_M2 = zi_to_M2(pi_zi)
    bpi_M2 = zi_to_M2(conj_zi(pi_zi))

    A_tl = pi_M2 * (lam1 * zi_to_M2(Q1[0]) + zi_to_M2(Q2[0]))
    B_tl = pi_M2 * (lam1 * zi_to_M2(Q1[1]) + zi_to_M2(Q2[1]))
    C_tl = pi_M2 * (lam1 * zi_to_M2(Q1[2]) + zi_to_M2(Q2[2]))
    A_br = bpi_M2 * (lam1 * zi_to_M2(conj_zi(Q1[0])) + zi_to_M2(conj_zi(Q2[0])))
    B_br = bpi_M2 * (lam1 * zi_to_M2(conj_zi(Q1[1])) + zi_to_M2(conj_zi(Q2[1])))
    C_br = bpi_M2 * (lam1 * zi_to_M2(conj_zi(Q1[2])) + zi_to_M2(conj_zi(Q2[2])))

    D_cone = B_br*B_br - 4*A_br*C_br
    E_cone = A_br / A_tl
    D_red, D_sq = reduce_D_in_M2(M2_bnf, D_cone, q)
    x_M2, y_M2, w_M2 = solve_norm_L8_M2(M2_bnf, D_red, E_cone, bach_bound=bach_bound)

    X0, V0, W0 = x_M2, y_M2 / D_sq, w_M2
    U0 = (X0 - B_br * V0) / (2 * A_br)
    assert W0*W0 == 4*A_tl*(A_br*U0*U0 + B_br*U0*V0 + C_br*V0*V0)

    cz1, cz2 = W0, W0 * B_tl / (2 * A_tl)
    cbz1, cbz2 = -(2 * A_br * U0 + B_br * V0), -(B_br * U0 + 2 * C_br * V0)
    ell1 = [cz1 + cbz1, i_M2 * (cz1 - cbz1), cz2 + cbz2, i_M2 * (cz2 - cbz2)]
    I_ell = pari(0)
    for el in ell1:
        if el != 0:
            iel = pari.idealhnf(M2_bnf, el)
            I_ell = iel if I_ell == 0 else pari.idealadd(M2_bnf, I_ell, iel)
    red_ell = pari.idealred(M2_bnf, [pari.idealinv(M2_bnf, I_ell), pari(1)])
    sc_ell = pari.nfbasistoalg(M2_bnf, red_ell[1])
    ell1 = [el * sc_ell for el in ell1]
    den_ell = 1
    for el in ell1:
        l = pari.lift(el)
        for k in range(4):
            den_ell = math.lcm(den_ell, int(pari.denominator(pari.polcoef(l, k))))
    ell1 = [el * den_ell for el in ell1]
    g_ell = 0
    for el in ell1:
        l = pari.lift(el)
        for k in range(4):
            g_ell = math.gcd(g_ell, abs(int(pari.polcoef(l, k))))
    if g_ell > 1:
        ell1 = [el / g_ell for el in ell1]

    def zb_to_xyuv(z1, z2, bz1, bz2):
        return [(z1 + bz1)/2, (z1 - bz1)/(2*i_M2), (z2 + bz2)/2, (z2 - bz2)/(2*i_M2)]
    P1_xy = zb_to_xyuv(W0 / (2 * A_tl), pari(0), U0, V0)
    V1_xy = zb_to_xyuv(-B_tl, 2 * A_tl, pari(0), pari(0))

    f0_s = eval_qvec(f2_q, V1_xy)
    f2_s = eval_qvec(f2_q, P1_xy)
    if f2_s == 0:
        for k_sh in (1, 2, -1, 3):
            P_try = [P1_xy[r] + k_sh * V1_xy[r] for r in range(4)]
            if eval_qvec(f2_q, P_try) != 0:
                P1_xy = P_try
                f2_s = eval_qvec(f2_q, P1_xy)
                break
    f1_s = sum(2 * M1[r][c] * V1_xy[r] * P1_xy[c] for r in range(4) for c in range(4))
    eq0_M2, eq1_M2 = [], []
    for (i, j) in MONOMS2:
        m0 = V1_xy[i] * V1_xy[j]
        m1 = V1_xy[i] * P1_xy[j] + V1_xy[j] * P1_xy[i]
        m2 = P1_xy[i] * P1_xy[j]
        eq0_M2.append(f2_s * m0 - f0_s * m2)
        eq1_M2.append(f2_s * m1 - f1_s * m2)
    rows_Q = [[pari.polcoef(pari.lift(eq[m]), deg_k) for m in range(10)] for eq in (eq0_M2, eq1_M2) for deg_k in range(4)]
    ker_Q = pari.matker(pari.matrix(8, 10, [rows_Q[r][c] for r in range(8) for c in range(10)]))
    Q_vec = None
    for col in range(len(ker_Q)):
        cand = [ker_Q[col][r] for r in range(10)]
        M3 = pari.matrix(10, 3, [f2_q[r] if c == 0 else (g2_q[r] if c == 1 else cand[r]) for r in range(10) for c in range(3)])
        if int(pari.matrank(M3)) == 3:
            Q_vec = cand
            break
    den_Q = 1
    for el in Q_vec: den_Q = math.lcm(den_Q, int(pari.denominator(el)))
    Q_vec = [int(el * den_Q) for el in Q_vec]
    g_Q = 0
    for v in Q_vec: g_Q = math.gcd(g_Q, abs(v))
    Q_vec = [pari(v // g_Q) for v in Q_vec]

    def ell_split(el):
        l = pari.lift(el)
        m0, m1, m2, m3 = [pari.polcoef(l, k) for k in range(4)]
        return (m0 + dr*m2, di*m2), (m1 + dr*m3, di*m3)
    ab = [ell_split(ell1[k]) for k in range(4)]
    Re_q, Im_q = [pari(0)] * 10, [pari(0)] * 10
    for idx, (j, k) in enumerate(MONOMS2):
        (aj0, aj1), (bj0, bj1) = ab[j]
        (ak0, ak1), (bk0, bk1) = ab[k]
        aa0, aa1 = aj0*ak0 - aj1*ak1, aj0*ak1 + aj1*ak0
        bb0, bb1 = bj0*bk0 - bj1*bk1, bj0*bk1 + bj1*bk0
        mult = 1 if j == k else 2
        Re_q[idx] = mult * (aa0 - (dr*bb0 - di*bb1))
        Im_q[idx] = mult * (aa1 - (dr*bb1 + di*bb0))
    Re2, Im2 = mul_qvec(Re_q, Re_q), mul_qvec(Im_q, Im_q)
    N_ell4 = [Re2[r] + Im2[r] for r in range(35)]
    Q_sq4 = mul_qvec(Q_vec, Q_vec)
    cols21 = [Q_sq4]
    for base in (f2_q, g2_q):
        for k in range(10):
            ek = [pari(1 if j == k else 0) for j in range(10)]
            cols21.append(mul_qvec(base, ek))
    M_hom = pari.matrix(35, 22, [cols21[c][r] if c < 21 else -N_ell4[r] for r in range(35) for c in range(22)])
    ker_c = pari.matker(M_hom)
    c_Q = None
    for col in range(len(ker_c)):
        if ker_c[col][21] != 0:
            c_Q = ker_c[col][0] / ker_c[col][21]
            break
    assert c_Q is not None and c_Q > 0
    assert check_in_ideal_deg4([N_ell4[r] - c_Q * Q_sq4[r] for r in range(35)], f2_q, g2_q)

    M_ell = pari.matrix(4, 4, [pari.polcoef(pari.lift(ell1[c]), r) for r in range(4) for c in range(4)])
    assert pari.matdet(M_ell) != 0, "M_ell singular (four tangent planes intersect)!"

    print(f"p={p:5d} [{time.time()-t0:.2f}s]: D_2, ell1, Q, c_Q certified! S_bad={sorted(S_bad)}", flush=True)
    return {
        "p": p, "q": q, "M1": M1, "M2": M2, "f2_q": f2_q, "g2_q": g2_q,
        "M2_bnf": M2_bnf, "pol_M2": pol_M2, "dr": dr, "di": di,
        "ell1": ell1, "M_ell": M_ell, "Q_vec": Q_vec, "c_Q": c_Q, "S_bad": sorted(S_bad),
        "C3_data": (Q1, Q2, Q3, pi_zi, c0_c, d0_c, Z0_c, p1, p2),
    }


def is_square_in_M2_pr(M2_bnf, alpha, pr, bid_cache):
    v = int(pari.idealval(M2_bnf, alpha, pr))
    if v % 2 != 0:
        return False
    ell = int(pr[0])
    pi_pr = pari.nfbasistoalg(M2_bnf, pr[1])
    if int(pari.idealval(M2_bnf, pi_pr, pr)) != 1:
        pi_pr = pari(ell)
        assert int(pari.idealval(M2_bnf, pi_pr, pr)) == 1
    u = alpha * (pi_pr ** (-v))
    key = (ell, str(pr[1]))
    if key not in bid_cache:
        e_pr = int(pr[2])
        mod_id = pari.idealpow(M2_bnf, pr, 2 * e_pr + 1) if ell == 2 else pr
        bid_cache[key] = pari.idealstar(M2_bnf, mod_id, 2)
    bid = bid_cache[key]
    log_u = pari.ideallog(M2_bnf, u, bid)
    cyc_u = bid[1][1]
    for idx in range(len(cyc_u)):
        if int(cyc_u[idx]) % 2 == 0 and int(log_u[idx]) % 2 != 0:
            return False
    return True


def same_class_local(M2_bnf, a1, a2, ell, prs_ell, bid_cache):
    ratio = a1 / a2
    if ell == 2:
        k_list = [1, -1, 3, -3, 2, -2, 6, -6]
    else:
        nr = next(g for g in range(2, ell) if pow(g, (ell - 1)//2, ell) == ell - 1)
        k_list = [1, nr, ell, nr * ell]
    for k in k_list:
        val = ratio * k
        if all(is_square_in_M2_pr(M2_bnf, val, pr, bid_cache) for pr in prs_ell):
            return True
    return False


def sample_local_points_D2(data, ell, max_pts=60):
    M1, M2, f2_q, g2_q = data["M1"], data["M2"], data["f2_q"], data["g2_q"]
    Q1, Q2, Q3, pi_zi, c0_c, d0_c, Z0_c, p1, p2 = data["C3_data"]
    prec = 26 if ell == 2 else 20

    i_nf = pari("Mod(t, t^2+1)")
    def zi_nf(z): return pari.real(z) + pari.imag(z)*i_nf
    M_rst = pari.matrix(3, 3, [zi_nf(Q1[0]), zi_nf(Q2[0]), zi_nf(Q3[0]),
                               zi_nf(Q1[1]), zi_nf(Q2[1]), zi_nf(Q3[1]),
                               zi_nf(Q1[2]), zi_nf(Q2[2]), zi_nf(Q3[2])])
    sol_rst = pari.matsolve(M_rst, pari.Col([0, 0, 1]))
    def nf_parts(el_nf):
        l = pari.lift(el_nf)
        return pari.polcoef(l, 0), pari.polcoef(l, 1)
    r0, r1 = nf_parts(sol_rst[0])
    s0, s1 = nf_parts(sol_rst[1])
    t0, t1 = nf_parts(sol_rst[2])
    pi_r, pi_i = int(pari.real(pi_zi)), int(pari.imag(pi_zi))
    pi_N = pi_r*pi_r + pi_i*pi_i
    c0r, c0i = int(pari.real(c0_c)), int(pari.imag(c0_c))
    d0r, d0i = int(pari.real(d0_c)), int(pari.imag(d0_c))
    Z0r, Z0i = int(pari.real(Z0_c)), int(pari.imag(Z0_c))

    i_ell = pari.sqrt(pari(-1) + pari(f"O({ell}^{prec})")) if (ell % 4 == 1) else None
    nr_ell = next((g for g in range(2, ell) if pow(g, (ell - 1)//2, ell) == ell - 1), 1) if ell > 2 else 1

    def is_sq_Qell(val):
        vv = int(pari.valuation(val, ell))
        if vv >= prec - 4 or vv % 2 != 0: return False
        vu = int(pari.lift(val / pari(ell)**vv))
        return ((vu % 8) == 1) if ell == 2 else (pow(vu % ell, (ell - 1)//2, ell) == 1)

    def sqrts_Qell_i(Ar, Ai):
        if i_ell is not None:
            Ap, Am = Ar + i_ell * Ai, Ar - i_ell * Ai
            if not (is_sq_Qell(Ap) and is_sq_Qell(Am)): return []
            sp, sm = pari.sqrt(Ap), pari.sqrt(Am)
            inv2, inv2i = pari(1)/2, pari(1)/(2*i_ell)
            return [((sp + sm)*inv2, (sp - sm)*inv2i), ((sp - sm)*inv2, (sp + sm)*inv2i)]
        N = Ar*Ar + Ai*Ai
        if not is_sq_Qell(N): return []
        sN = pari.sqrt(N)
        for sgn in (1, -1):
            u2 = (Ar + sgn * sN) / 2
            if is_sq_Qell(u2):
                ur = pari.sqrt(u2)
                return [(ur, Ai / (2 * ur))]
            v2 = (-Ar + sgn * sN) / 2
            if is_sq_Qell(v2):
                ui = pari.sqrt(v2)
                return [(Ai / (2 * ui), ui)]
        return []

    def eval_p2(poly, c, d): return poly[0]*c*c + poly[1]*c*d + poly[2]*d*d

    pts = []
    if ell == 2:
        cands = [(c, d) for c in range(0, 32) for d in range(0, 32) if (c % 2 == 1 or d % 2 == 1)]
        k_scales = (1, -1, 3, -3, 2, -2, 6, -6)
    else:
        lim = min(max(80, ell), 250)
        cands = [(1, 0), (0, 1)] + [(c, 1) for c in range(1, lim)] + [(1, d) for d in range(1, lim)]
        cands += [(c * ell, 1) for c in range(1, 30)] + [(1, d * ell) for d in range(1, 30)]
        k_scales = (1, nr_ell, ell, nr_ell * ell)

    O_pad = pari(f"O({ell}^{prec})")
    for c, d in cands:
        if len(pts) >= max_pts:
            break
        A_c = -eval_p2(p2, c, d) + O_pad
        B_c = eval_p2(p1, c, d) + O_pad
        W_roots = sqrts_Qell_i(A_c, B_c)
        if not W_roots:
            continue
        for W_pair in W_roots:
            for w_sgn in (1, -1):
                W0p, W1p = w_sgn * W_pair[0], w_sgn * W_pair[1]
                er = r0*c + s0*d + t0*W0p - t1*W1p
                ei = r1*c + s1*d + t1*W0p + t0*W1p
                zr_sq0 = (er * pi_r + ei * pi_i) / pi_N
                zi_sq0 = (ei * pi_r - er * pi_i) / pi_N
                z2_roots = []
                for k_sc in k_scales:
                    z2_roots = sqrts_Qell_i(zr_sq0 * k_sc, zi_sq0 * k_sc)
                    if z2_roots:
                        break
                if not z2_roots:
                    continue
                nr = Z0r*c - (c0r*W0p - c0i*W1p)
                ni = Z0i*c - (c0r*W1p + c0i*W0p)
                dr_ = Z0r*d - (d0r*W0p - d0i*W1p)
                di_ = Z0i*d - (d0r*W1p + d0i*W0p)
                den_N = dr_*dr_ + di_*di_
                if int(pari.valuation(den_N, ell)) >= prec - 6:
                    continue
                qr = (nr*dr_ + ni*di_) / den_N
                qi = (ni*dr_ - nr*di_) / den_N
                for u_p, v_p in z2_roots:
                    x_p = u_p*qr - v_p*qi
                    y_p = u_p*qi + v_p*qr
                    pt_p = [x_p, y_p, u_p, v_p]
                    v_f2 = eval_qvec(f2_q, pt_p)
                    v_g2 = eval_qvec(g2_q, pt_p)
                    min_v = min(int(pari.valuation(coord, ell)) for coord in pt_p)
                    if int(pari.valuation(v_f2, ell)) - 2*min_v < prec - 10 or int(pari.valuation(v_g2, ell)) - 2*min_v < prec - 10:
                        continue
                    scale = pari(ell) ** (-min_v)
                    pt_int = [int(pari.lift(coord * scale)) for coord in pt_p]
                    pts.append(pt_int)
    return pts


def compute_fake_8selmer(data):
    t0 = time.time()
    p, q = data["p"], data["q"]
    M2_bnf = data["M2_bnf"]
    ell1 = data["ell1"]
    c_Q = data["c_Q"]
    S_bad = data["S_bad"]
    c_sf = int(pari.core(abs(int(pari.numerator(c_Q))) * abs(int(pari.denominator(c_Q)))))

    I_ell = pari(0)
    for el in ell1:
        if el != 0:
            iel = pari.idealhnf(M2_bnf, el)
            I_ell = iel if I_ell == 0 else pari.idealadd(M2_bnf, I_ell, iel)
    fac_ell = pari.idealfactor(M2_bnf, I_ell)
    I_odd_good = pari.matid(4)
    for k in range(len(fac_ell[0])):
        pr, ex = fac_ell[0][k], int(fac_ell[1][k])
        ell_p = int(pr[0])
        if ell_p not in S_bad and (ex % 2 == 1):
            I_odd_good = pari.idealmul(M2_bnf, I_odd_good, pr)

    S_prs = []
    for ell in S_bad:
        for pr in pari.idealprimedec(M2_bnf, ell):
            S_prs.append(pr)
    n_S = len(S_prs)

    cyc = [int(v) for v in M2_bnf[7][0][1]]
    gens = M2_bnf[7][0][2]
    r_cl = len(cyc)
    even_idx = [j for j in range(r_cl) if cyc[j] % 2 == 0]
    def cl_mod2(I_id):
        v = [int(x) for x in pari.bnfisprincipal(M2_bnf, I_id, 0)]
        return [v[j] % 2 for j in even_idx]

    target_cl2 = cl_mod2(I_odd_good)
    S_cl2 = [cl_mod2(pr) for pr in S_prs]

    if len(M2_bnf[7][4]) > 0:
        M2_fu = M2_bnf[7][4][0]
        if str(pari.type(M2_fu)) == "t_COL": M2_fu = pari.nfbasistoalg(M2_bnf, M2_fu)
    else:
        comp_M2 = M2_bnf[7][2]
        m2_base = [pari.nfbasistoalg(M2_bnf, comp_M2[0][i]) if str(pari.type(comp_M2[0][i])) == "t_COL" else comp_M2[0][i]
                   for i in range(len(comp_M2[0]))]
        m2_exp = comp_M2[1]
        M2_fu = pari(1)
        for i in range(len(m2_base)):
            if int(m2_exp[0][i]) & 1:
                M2_fu = M2_fu * m2_base[i]
    cl2_gens = []
    for j in even_idx:
        I2 = pari.idealpow(M2_bnf, gens[j], cyc[j])
        pr_res = pari.bnfisprincipal(M2_bnf, I2, 4)
        fac_mat = pr_res[1]
        if str(pari.type(fac_mat)) == "t_MAT":
            elts, exps = fac_mat[0], fac_mat[1]
            g_el = pari(1)
            for idx in range(len(elts)):
                if int(exps[idx]) & 1:
                    el = elts[idx]
                    g_el = g_el * (pari.nfbasistoalg(M2_bnf, el) if str(pari.type(el)) == "t_COL" else el)
        else:
            g_el = pari.nfbasistoalg(M2_bnf, fac_mat)
        cl2_gens.append(g_el)

    def make_principal_mod_sq(I_target):
        v = [int(x) for x in pari.bnfisprincipal(M2_bnf, I_target, 0)]
        J = pari.matid(4)
        for j in range(r_cl):
            if v[j] != 0:
                if cyc[j] % 2 == 0:
                    assert v[j] % 2 == 0
                    half = ((-v[j]) // 2) % cyc[j]
                else:
                    inv2 = (cyc[j] + 1) // 2
                    half = ((-v[j]) * inv2) % cyc[j]
                if half != 0:
                    J = pari.idealmul(M2_bnf, J, pari.idealpow(M2_bnf, gens[j], half))
        IJ2 = pari.idealmul(M2_bnf, I_target, pari.idealpow(M2_bnf, J, 2))
        pr_res = pari.bnfisprincipal(M2_bnf, IJ2, 4)
        assert all(int(x) == 0 for x in pr_res[0])
        fac_mat = pr_res[1]
        if str(pari.type(fac_mat)) == "t_MAT":
            elts, exps = fac_mat[0], fac_mat[1]
            res_el = pari(1)
            for idx in range(len(elts)):
                if int(exps[idx]) & 1:
                    el = elts[idx]
                    res_el = res_el * (pari.nfbasistoalg(M2_bnf, el) if str(pari.type(el)) == "t_COL" else el)
        else:
            res_el = pari.nfbasistoalg(M2_bnf, fac_mat)
        I_sq2 = pari.idealdiv(M2_bnf, pari.idealhnf(M2_bnf, res_el), I_target)
        fac_sq2 = pari.idealfactor(M2_bnf, I_sq2)
        I_sq = pari.matid(4)
        for k in range(len(fac_sq2[0])):
            assert int(fac_sq2[1][k]) % 2 == 0
            I_sq = pari.idealmul(M2_bnf, I_sq, pari.idealpow(M2_bnf, fac_sq2[0][k], int(fac_sq2[1][k]) // 2))
        red = pari.idealred(M2_bnf, [pari.idealinv(M2_bnf, I_sq), pari(1)])
        sc = pari.nfbasistoalg(M2_bnf, red[1])
        return res_el * sc * sc

    def norm_sf(el):
        nv = pari.norm(el)
        return int(pari.core(abs(int(pari.numerator(nv))) * abs(int(pari.denominator(nv)))))

    fixed_idx = set()
    for ell in S_bad:
        for idx, pr in enumerate(S_prs):
            if int(pr[0]) == ell and int(pr[2]) % 2 == 1:
                fixed_idx.add(idx)
                break
    free_idx = [idx for idx in range(n_S) if idx not in fixed_idx]

    good_norm_sf = int(pari.core(int(pari.idealnorm(M2_bnf, I_odd_good))))
    pr_norm_ell = [int(pr[0]) if int(pr[3]) % 2 == 1 else 1 for pr in S_prs]

    valid_masks = []
    for mask in range(1 << len(free_idx)):
        cur_n = good_norm_sf
        cur_cl = list(target_cl2)
        for bit, idx in enumerate(free_idx):
            if (mask >> bit) & 1:
                if pr_norm_ell[idx] > 1:
                    g_c = math.gcd(cur_n, pr_norm_ell[idx])
                    cur_n = (cur_n * pr_norm_ell[idx]) // (g_c * g_c)
                for r in range(len(even_idx)):
                    cur_cl[r] ^= S_cl2[idx][r]
        if cur_n == c_sf and all(v == 0 for v in cur_cl):
            valid_masks.append(mask)

    mult_gens = [M2_fu] + cl2_gens
    candidates = []
    for mask in valid_masks:
        I_cur = I_odd_good
        for bit, idx in enumerate(free_idx):
            if (mask >> bit) & 1:
                I_cur = pari.idealmul(M2_bnf, I_cur, S_prs[idx])
        base_el = make_principal_mod_sq(I_cur)
        for mm in range(1 << len(mult_gens)):
            xi = base_el
            for b2 in range(len(mult_gens)):
                if (mm >> b2) & 1:
                    xi = xi * mult_gens[b2]
            if norm_sf(xi) == c_sf:
                # Shrink xi modulo M2^{*2} via idealred on the square part of (xi)!
                fac_xi = pari.idealfactor(M2_bnf, xi)
                I_sq_x = pari.matid(4)
                for k_f in range(len(fac_xi[0])):
                    ex_f = int(fac_xi[1][k_f])
                    if ex_f // 2 != 0:
                        I_sq_x = pari.idealmul(M2_bnf, I_sq_x, pari.idealpow(M2_bnf, fac_xi[0][k_f], ex_f // 2))
                red_x = pari.idealred(M2_bnf, [pari.idealinv(M2_bnf, I_sq_x), pari(1)])
                sc_x = pari.nfbasistoalg(M2_bnf, red_x[1])
                xi = xi * sc_x * sc_x
                candidates.append(xi)

    print(f"  Global candidates after norm + Cl/2 filter: {len(candidates)} [{time.time()-t0:.2f}s]", flush=True)

    bid_cache = {}
    surv = list(candidates)
    for ell in S_bad:
        if not surv:
            break
        prs_ell = list(pari.idealprimedec(M2_bnf, ell))
        pts_ell = sample_local_points_D2(data, ell, max_pts=80 if ell == 2 else 60)
        img_reps = []
        for pt in pts_ell:
            val = sum(ell1[k] * pt[k] for k in range(4))
            if val == 0:
                continue
            if any(int(pari.idealval(M2_bnf, val, pr)) >= 12 for pr in prs_ell):
                continue
            if not any(same_class_local(M2_bnf, val, rep, ell, prs_ell, bid_cache) for rep in img_reps):
                img_reps.append(val)
        new_surv = [xi for xi in surv if any(same_class_local(M2_bnf, xi, rep, ell, prs_ell, bid_cache) for rep in img_reps)]
        print(f"    v={ell:5d}: |sampled pts|={len(pts_ell):2d}, |local image classes|={len(img_reps)}, surviving={len(surv)} -> {len(new_surv)}", flush=True)
        surv = new_surv

    dedup = []
    for xi in surv:
        is_dup = False
        for old in dedup:
            if all(same_class_local(M2_bnf, xi, old, ell_t, list(pari.idealprimedec(M2_bnf, ell_t)), bid_cache)
                   for ell_t in S_bad + [3, 5, 7, 11, 13]):
                is_dup = True
                break
        if not is_dup:
            dedup.append(xi)

    print(f"==> p={p:5d} [{time.time()-t0:.2f}s]: |Sel_fake^(2)(D_2 / Q)| = {len(dedup)}", flush=True)
    return dedup


def build_explicit_C8(data, xi):
    pol_M2 = data["pol_M2"]
    M_ell = data["M_ell"]
    f2_q, g2_q, Q_vec, c_Q = data["f2_q"], data["g2_q"], data["Q_vec"], data["c_Q"]

    n_xi = pari.norm(xi)
    a_sq = n_xi / c_Q
    a_num, a_den = int(pari.numerator(a_sq)), int(pari.denominator(a_sq))
    sa_num, sa_den = math.isqrt(a_num), math.isqrt(a_den)
    assert sa_num * sa_num == a_num and sa_den * sa_den == a_den
    a_xi = pari(sa_num) / pari(sa_den)
    assert a_xi * a_xi * c_Q == n_xi

    t_el = pari(f"Mod(y, {pol_M2})")
    basis_t = [t_el ** k for k in range(4)]
    q_forms = [[pari(0)] * 10 for _ in range(4)]
    for idx, (i, j) in enumerate(MONOMS2):
        mult = 1 if i == j else 2
        prod_el = xi * basis_t[i] * basis_t[j] * mult
        l = pari.lift(prod_el)
        for deg in range(4):
            q_forms[deg][idx] = pari.polcoef(l, deg)

    Minv = M_ell ** (-1)
    r_forms = [[sum(Minv[k, deg] * q_forms[deg][idx] for deg in range(4)) for idx in range(10)] for k in range(4)]

    def subst_quad(qvec):
        res = [pari(0)] * 35
        for idx, (i, j) in enumerate(MONOMS2):
            coef = qvec[idx]
            if coef == 0:
                continue
            prod4 = mul_qvec(r_forms[i], r_forms[j])
            for m in range(35):
                res[m] += coef * prod4[m]
        return res

    G1 = subst_quad(f2_q)
    G2 = subst_quad(g2_q)
    Q_of_r = subst_quad(Q_vec)

    dr, di = data["dr"], data["di"]
    a0_l = [pari(1), pari(0), pari(dr), pari(0)]
    a1_l = [pari(0), pari(0), pari(di), pari(0)]
    b0_l = [pari(0), pari(1), pari(0), pari(dr)]
    b1_l = [pari(0), pari(0), pari(0), pari(di)]
    def mul_lin(u, v):
        out = [pari(0)] * 10
        for idx, (i, j) in enumerate(MONOMS2):
            out[idx] = u[i]*v[j] if i == j else u[i]*v[j] + u[j]*v[i]
        return out
    aa0 = [mul_lin(a0_l, a0_l)[m] - mul_lin(a1_l, a1_l)[m] for m in range(10)]
    aa1 = [2 * mul_lin(a0_l, a1_l)[m] for m in range(10)]
    bb0 = [mul_lin(b0_l, b0_l)[m] - mul_lin(b1_l, b1_l)[m] for m in range(10)]
    bb1 = [2 * mul_lin(b0_l, b1_l)[m] for m in range(10)]
    Re_y = [aa0[m] - (dr*bb0[m] - di*bb1[m]) for m in range(10)]
    Im_y = [aa1[m] - (dr*bb1[m] + di*bb0[m]) for m in range(10)]
    N_y4 = [mul_qvec(Re_y, Re_y)[m] + mul_qvec(Im_y, Im_y)[m] for m in range(35)]

    test_y = [1, 2, 3, 5]
    test_el = sum(test_y[k] * basis_t[k] for k in range(4))
    val_poly = sum(N_y4[m] * test_y[MONOMS4[m][0]] * test_y[MONOMS4[m][1]] * test_y[MONOMS4[m][2]] * test_y[MONOMS4[m][3]] for m in range(35))
    assert val_poly == pari.norm(test_el), "N_y4 formula mismatch!"

    G3_plus = [a_xi * N_y4[m] - Q_of_r[m] for m in range(35)]
    G3_minus = [a_xi * N_y4[m] + Q_of_r[m] for m in range(35)]

    def prim_int(vec):
        d = 1
        for el in vec: d = math.lcm(d, int(pari.denominator(el)))
        iv = [int(el * d) for el in vec]
        g = 0
        for v in iv: g = math.gcd(g, abs(v))
        return [v // g for v in iv] if g > 1 else iv

    return prim_int(G1), prim_int(G2), prim_int(G3_plus), prim_int(G3_minus), r_forms


if __name__ == "__main__":
    import json
    sys.set_int_max_str_digits(0)
    pari.allocatemem(256*10**6, 10**9, silent=True)
    out = {}
    for p in [2113, 4273, 19753, 27409]:
        print(f"\n================ p = {p} ================", flush=True)
        data = build_D2_and_ell1(p)
        sel8 = compute_fake_8selmer(data)
        entry = {"p": p, "num_fake_8selmer": len(sel8), "coverings": []}
        for idx, xi in enumerate(sel8):
            G1, G2, G3p, G3m, r_forms = build_explicit_C8(data, xi)
            d1 = max(abs(v) for v in G1).bit_length()
            d2 = max(abs(v) for v in G2).bit_length()
            d3p = max(abs(v) for v in G3p).bit_length()
            d3m = max(abs(v) for v in G3m).bit_length()
            print(f"  [xi #{idx+1}] EXPLICIT C_8^{{+-}} BUILT! max bits: G1={d1}, G2={d2}, G3+={d3p}, G3-={d3m}", flush=True)
            entry["coverings"].append({
                "xi": str(pari.lift(xi)),
                "bits": [d1, d2, d3p, d3m],
                "G1": [str(v) for v in G1],
                "G2": [str(v) for v in G2],
                "G3_plus": [str(v) for v in G3p],
                "G3_minus": [str(v) for v in G3m],
            })
        out[str(p)] = entry
    with open(r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files\C8_explicit_certificates.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nSaved C8_explicit_certificates.json!", flush=True)
