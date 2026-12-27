#!/usr/bin/env python3
"""
Test Step 2A: Reduce D_cone and E_cone mod squares in M2 and solve Gamma_1 over M2!
"""
import sys, math, time
from cypari import pari

sys.path.insert(0, r"C:\Users\Leo\.copilot\session-state\cec332e1-9173-4fe3-8887-391c4ed2124a\files")
from selmer16_32_lab import find_pi_for_D2, rep_a2_b2, is_x2_32y2

def zi_sq(z):
    zr, zi = pari.real(z), pari.imag(z)
    den = math.lcm(int(pari.denominator(zr)), int(pari.denominator(zi)))
    nr, ni = int(zr * den * den), int(zi * den * den)
    N = nr * nr + ni * ni
    sN = math.isqrt(N)
    if sN * sN != N:
        return None
    for sgn in (1, -1):
        u2 = nr + sgn * sN
        if u2 >= 0 and u2 % 2 == 0:
            u = math.isqrt(u2 // 2)
            if 2 * u * u == u2 and (u == 0 or ni % (2 * u) == 0):
                v = math.isqrt(-nr) if u == 0 else ni // (2 * u)
                if u * u - v * v == nr and 2 * u * v == ni:
                    return pari(f"({u})+({v})*I") / den
    return None

def reduce_mod_squares_nf(bnf, el):
    """Given el in bnf, return (el_red, sq) with el == el_red * sq^2 and el_red small."""
    deg = int(pari.poldegree(bnf[6][0]))
    fac = pari.idealfactor(bnf, el)
    I_half = pari.matid(deg)
    for k in range(len(fac[0])):
        pr = fac[0][k]
        ex = int(fac[1][k])
        if ex >= 2 or ex <= -2:
            q_ex = ex // 2
            I_half = pari.idealmul(bnf, I_half, pari.idealpow(bnf, pr, q_ex))
    red = pari.idealred(bnf, [I_half, pari(1)])
    J, alpha = red[0], red[1]
    a1 = pari.nfbasistoalg(bnf, pari.nfeltmul(bnf, el, pari.nfeltpow(bnf, alpha, 2)))
    a2 = pari.nfbasistoalg(bnf, pari.nfeltdiv(bnf, el, pari.nfeltpow(bnf, alpha, 2)))
    na1 = abs(float(pari.norm(a1)))
    na2 = abs(float(pari.norm(a2)))
    if na1 < na2:
        sq_alg = pari.nfbasistoalg(bnf, pari.nfeltdiv(bnf, pari(1), alpha))
        el_red = a1
    else:
        sq_alg = pari.nfbasistoalg(bnf, alpha)
        el_red = a2
    assert el_red * sq_alg * sq_alg == el
    # Reduce by squares of fundamental units of bnf
    fu_list = bnf[7][4]  # fundamental units (basis or alg? convert via nfbasistoalg if t_COL)
    def size_el(x):
        lx = pari.lift(x)
        return sum(abs(float(pari.polcoef(lx, k))) for k in range(deg))
    for k in range(len(fu_list)):
        u = fu_list[k]
        if str(pari.type(u)) == "t_COL":
            u = pari.nfbasistoalg(bnf, u)
        improved = True
        while improved:
            improved = False
            cur = size_el(el_red)
            for sgn in (1, -1):
                u2 = u * u if sgn == 1 else (u ** (-2))
                nxt = el_red * u2
                if size_el(nxt) < cur * 0.9:
                    el_red = nxt
                    sq_alg = sq_alg / u if sgn == 1 else sq_alg * u
                    improved = True
                    break
    assert el_red * sq_alg * sq_alg == el
    return el_red, sq_alg

def solve_cone_Gamma1_M2(p: int):
    t0 = time.time()
    q = p - 2
    a, b = rep_a2_b2(p)
    A1, B1 = a - b, -(a + b)
    Q1, Q2, Q3, pq, f2, fp, fq, ex = find_pi_for_D2(p)
    assert pq == 1
    pi_zi = pari(1)
    for ell in ex:
        f = pari.factor(pari(ell) + pari("0*I"))
        pi_zi *= f[0][0]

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
    M2_bnf = pari.bnfinit(pol_M2)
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
    D_red, D_sq = reduce_mod_squares_nf(M2_bnf, D_cone)
    E_red, E_sq = reduce_mod_squares_nf(M2_bnf, E_cone)
    print(f"p={p:5d} [{time.time()-t0:.2f}s]: D_red={pari.lift(D_red)}, N(D_red)={pari.norm(D_red)}, N(E_red)={pari.norm(E_red)}")
    rel_pol = pari("x^2") - pari.lift(D_red)
    T = pari.rnfisnorminit(M2_bnf, rel_pol)
    res = pari.rnfisnorm(T, E_red)
    sol_x, rem = res[0], res[1]
    assert rem == 1, f"rnfisnorm failed at p={p}: rem={rem}"
    lx = pari.lift(sol_x)
    x_r = pari.polcoef(lx, 0)
    y_r = pari.polcoef(lx, 1)
    assert x_r*x_r - D_red*y_r*y_r == E_red
    X0 = x_r
    V0 = y_r / D_sq
    W0 = 1 / E_sq
    U0 = (X0 - B_br * V0) / (2 * A_br)
    assert W0*W0 == 4*A_tl*(A_br*U0*U0 + B_br*U0*V0 + C_br*V0*V0)
    print(f"   SOLVED Gamma_1 over M2 in {time.time()-t0:.2f}s! Exact cone identity VERIFIED!")
    return True

if __name__ == "__main__":
    for p in [2113, 2593, 4273, 4801, 19753, 27409]:
        solve_cone_Gamma1_M2(p)
