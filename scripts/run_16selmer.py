#!/usr/bin/env python3
"""
Complete explicit 16-Selmer descent on E_p : y^2 = x(x - 2)(x - p) via
  <D_2, e'_1>_{CT(E'_p)} = prod_{w of K} (f_K(P_v), q * alpha_1^-)_{K_w}.
"""
import os, sys, math, time
from cypari import pari

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selmer16_32_lab import find_pi_for_D2, rep_a2_b2, is_x2_32y2
from test_16selmer_v2 import zi_sq
from solve_gamma1_fast import reduce_D_in_M2, solve_norm_L8_M2

# Monomial basis for symmetric quadratic forms in (x, y, u, v) (10 monomials)
MONOMS2 = [(i, j) for i in range(4) for j in range(i, 4)]
MONOM2_IDX = {m: idx for idx, m in enumerate(MONOMS2)}
# Monomial basis for degree-4 homogeneous polynomials in (x, y, u, v) (35 monomials)
MONOMS4 = [(a, b, c, d) for a in range(4) for b in range(a, 4) for c in range(b, 4) for d in range(c, 4)]
MONOM4_IDX = {m: idx for idx, m in enumerate(MONOMS4)}

def mat4_to_qvec(M):
    """Convert 4x4 symmetric matrix M (representing x^T M x) to length-10 vector on MONOMS2."""
    v = [pari(0)] * 10
    for i in range(4):
        for j in range(i, 4):
            v[MONOM2_IDX[(i, j)]] = M[i][j] if i == j else 2 * M[i][j]
    return v

def mul_qvec(q1, q2):
    """Multiply two degree-2 vectors (length 10) -> degree-4 vector (length 35)."""
    res = [pari(0)] * 35
    for idx1, (i1, j1) in enumerate(MONOMS2):
        c1 = q1[idx1]
        if c1 == 0:
            continue
        for idx2, (i2, j2) in enumerate(MONOMS2):
            c2 = q2[idx2]
            if c2 == 0:
                continue
            key = tuple(sorted((i1, j1, i2, j2)))
            res[MONOM4_IDX[key]] += c1 * c2
    return res

def eval_qvec(qvec, pt):
    return sum(qvec[idx] * pt[i] * pt[j] for idx, (i, j) in enumerate(MONOMS2))

def check_in_ideal_deg4(w4, f2_q, g2_q):
    """Verify w4 (length 35) lies in F_2*Sym^2 + G_2*Sym^2 over K (exact linear algebra)."""
    # 20 generators: F_2 * m_k (k=0..9) and G_2 * m_k (k=0..9)
    cols = []
    for base in (f2_q, g2_q):
        for k in range(10):
            ek = [pari(1 if j == k else 0) for j in range(10)]
            cols.append(mul_qvec(base, ek))
    # Build 35 x 20 matrix and check rank([M | w4]) == rank(M) == 19!
    M = pari.matrix(35, 20, [cols[c][r] for r in range(35) for c in range(20)])
    M_aug = pari.matrix(35, 21, [cols[c][r] if c < 20 else w4[r] for r in range(35) for c in range(21)])
    return int(pari.matrank(M)) == int(pari.matrank(M_aug))

def build_M1_M2_exact(Q1, Q2, pi_zi):
    def im_mat(Q, pi_el):
        P = [pi_el * Q[k] for k in range(3)]
        a0, b0 = int(pari.real(P[0])), int(pari.imag(P[0]))
        a1, b1 = int(pari.real(P[1])), int(pari.imag(P[1]))
        a2, b2 = int(pari.real(P[2])), int(pari.imag(P[2]))
        return [
            [2*b0,  2*a0,   b1,   a1],
            [2*a0, -2*b0,   a1,  -b1],
            [  b1,    a1, 2*b2, 2*a2],
            [  a1,   -b1, 2*a2, -2*b2],
        ]
    return im_mat(Q1, pi_zi), im_mat(Q2, pi_zi)

def solve_diag_conic_K(K_bnf, beta2, c_val):
    """Solve r^2 - beta2 * s^2 = c_val * t0^2 over K = Q(sqrt(2p)) via PARI rnfisnorm!"""
    # Strip square factors of beta2 and c_val in K_bnf if large, then call rnfisnorm!
    def strip_sq_K(el):
        fac = pari.idealfactor(K_bnf, el)
        I_h = pari.matid(2)
        for k in range(len(fac[0])):
            pr, ex = fac[0][k], int(fac[1][k])
            if ex // 2 != 0:
                I_h = pari.idealmul(K_bnf, I_h, pari.idealpow(K_bnf, pr, ex // 2))
        red = pari.idealred(K_bnf, [pari.idealinv(K_bnf, I_h), pari(1)])
        v = pari.nfbasistoalg(K_bnf, red[1])
        c1, c2 = el * v * v, el / (v * v)
        def is_int(x): return pari.denominator(pari.nfalgtobasis(K_bnf, x)) == 1
        if is_int(c1) and (not is_int(c2) or pari.abs(pari.norm(c1)) <= pari.abs(pari.norm(c2))):
            er, sq = c1, 1 / v
        else:
            er, sq = c2, v
        # Reduce by fundamental unit squared of K (using exact log-size to avoid float overflow)
        u = K_bnf[7][4][0]
        if str(pari.type(u)) == "t_COL": u = pari.nfbasistoalg(K_bnf, u)
        def sz(x):
            lx = pari.lift(x)
            return int(pari.sizebyte(pari.polcoef(lx, 0))) + int(pari.sizebyte(pari.polcoef(lx, 1)))
        improved = True
        while improved:
            improved = False
            cur = sz(er)
            for sgn in (1, -1):
                nxt = er * (u*u if sgn == 1 else u**(-2))
                if sz(nxt) < cur:
                    er = nxt
                    sq = sq / u if sgn == 1 else sq * u
                    improved = True
                    break
        assert er * sq * sq == el
        return er, sq

    b_red, b_sq = strip_sq_K(beta2)
    c_red, c_sq = strip_sq_K(c_val)
    # Solve X^2 - b_red * Y^2 = c_red over K via rnfisnorm! (Degree 4 over Q -> instant!)
    # Check first if b_red is a square in K (unlikely, since beta2 = 2(dr +- w)):
    rel_pol = pari("x^2") - pari.lift(b_red)
    T = pari.rnfisnorminit(K_bnf, rel_pol)
    res = pari.rnfisnorm(T, c_red)
    sol_x, rem = res[0], res[1]
    assert rem == 1, f"Conic over K failed rnfisnorm: rem={rem}"
    lx = pari.lift(sol_x)
    X0 = pari.polcoef(lx, 0)
    Y0 = pari.polcoef(lx, 1)
    # Check X0^2 - b_red * Y0^2 == c_red!
    assert X0*X0 - b_red*Y0*Y0 == c_red
    # Recover r, s, t0: X0^2 - beta2*(Y0/b_sq)^2 = c_val * (1/c_sq)^2
    r = X0
    s = Y0 / b_sq
    t0 = 1 / c_sq
    assert r*r - beta2*s*s == c_val*t0*t0
    return r, s, t0

def find_D2_local_point_Kv(M1, M2, K_bnf, pr_K, ell):
    """Find a local point P_v in D_2(Q_ell) (or D_2(K_w)) with f_K(P_v) != 0!
    Since D_2 is defined over Q, we can find P_v in D_2(Q_ell) (same point for all w | ell in K)!
    Wait: for ell = 0 (real places of K): find a real point on D_2(R) using floats/exact!"""
    pass

def compute_ct16(p: int, bach_bound=0.01):
    t_start = time.time()
    q = p - 2
    a, b = rep_a2_b2(p)
    x_bc, y_bc = is_x2_32y2(p)
    A1, B1 = a - b, -(a + b)

    # 1. Construct D_2 in Sel_4(E'_p)
    Q1, Q2, Q3, pq, f2, fp, fq, ex, (c0_c, d0_c, Z0_c, p1, p2) = find_pi_for_D2(p)
    assert pq == 1, f"p={p} does not survive 8-Selmer!"
    pi_zi = pari(1)
    for ell in ex:
        f = pari.factor(pari(ell) + pari("0*I"))
        pi_zi *= f[0][0]
    M1, M2 = build_M1_M2_exact(Q1, Q2, pi_zi)
    f2_q = mat4_to_qvec(M1)
    g2_q = mat4_to_qvec(M2)

    # 2. Solve cone Gamma_1 over M2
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
    lam2 = (-zi_to_M2(c1_q) - zi_to_M2(sqrt_ratio)*s_el) / (2 * zi_to_M2(c2_q))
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
    x_M2_0, y_M2_0, w_M2_0 = solve_norm_L8_M2(M2_bnf, D_red, E_cone, bach_bound=bach_bound)

    def zb_to_xyuv(z1, z2, bz1, bz2):
        return [(z1 + bz1)/2, (z1 - bz1)/(2*i_M2), (z2 + bz2)/2, (z2 - bz2)/(2*i_M2)]

    # Pick generic point (x_M2, y_M2, w_M2) on conic X^2 - D_red*Y^2 = E_cone*W^2 whose 4 conjugate ruling lines
    # are in general position (ker_Q has dimension 3 = <F_2, G_2, Q>, avoiding rational points on D_2!).
    V1_xy = zb_to_xyuv(-B_tl, 2 * A_tl, pari(0), pari(0))
    f0_s = eval_qvec(f2_q, V1_xy)
    x_M2, y_M2, w_M2 = x_M2_0, y_M2_0, w_M2_0
    for shift_t in (None, pari(1), pari(2), pari(3), s_el, 1 + s_el):
        if shift_t is not None:
            # Multiply (x + y*sqrt(D_red)) by (shift_t + sqrt(D_red))^2 = (shift_t^2 + D_red) + 2*shift_t*sqrt(D_red)
            # whose norm is (shift_t^2 - D_red)^2!
            u_r = shift_t * shift_t + D_red
            u_i = 2 * shift_t
            x_M2 = x_M2_0 * u_r + y_M2_0 * u_i * D_red
            y_M2 = x_M2_0 * u_i + y_M2_0 * u_r
            w_M2 = w_M2_0 * (shift_t * shift_t - D_red)
        X0 = x_M2
        V0 = y_M2 / D_sq
        W0 = w_M2
        U0 = (X0 - B_br * V0) / (2 * A_br)
        assert W0*W0 == 4*A_tl*(A_br*U0*U0 + B_br*U0*V0 + C_br*V0*V0)
        P1_xy = zb_to_xyuv(W0 / (2 * A_tl), pari(0), U0, V0)
        f2_s_chk = eval_qvec(f2_q, P1_xy)
        if f2_s_chk == 0:
            continue
        f1_s_chk = sum(2 * M1[r][c] * V1_xy[r] * P1_xy[c] for r in range(4) for c in range(4))
        eq0_chk, eq1_chk = [], []
        for (i_, j_) in MONOMS2:
            m0_ = V1_xy[i_] * V1_xy[j_]
            m1_ = V1_xy[i_] * P1_xy[j_] + V1_xy[j_] * P1_xy[i_]
            m2_ = P1_xy[i_] * P1_xy[j_]
            eq0_chk.append(f2_s_chk * m0_ - f0_s * m2_)
            eq1_chk.append(f2_s_chk * m1_ - f1_s_chk * m2_)
        rows_chk = [[pari.polcoef(pari.lift(eq[m]), dk) for m in range(10)] for eq in (eq0_chk, eq1_chk) for dk in range(4)]
        if len(pari.matker(pari.matrix(8, 10, [rows_chk[r][c] for r in range(8) for c in range(10)]))) == 3:
            break

    # Tangent plane ell1(x, y, u, v) and ruling line V1 + s*P1 over M2!
    # Cone: (1/(4 A_tl)) * (2 A_tl z1 + B_tl z2)^2 - (A_br bz1^2 + B_br bz1 bz2 + C_br bz2^2) = 0
    # Smooth point P1 in (z1, z2, bz1, bz2): (W0/(2 A_tl), 0, U0, V0)
    # Vertex V1 in (z1, z2, bz1, bz2): (-B_tl, 2 A_tl, 0, 0)
    # Tangent plane ell1 in (z1, z2, bz1, bz2):
    #   coeff of z1: W0, coeff of z2: W0 * B_tl / (2 A_tl),
    #   coeff of bz1: -(2 A_br U0 + B_br V0), coeff of bz2: -(B_br U0 + 2 C_br V0)
    cz1 = W0
    cz2 = W0 * B_tl / (2 * A_tl)
    cbz1 = -(2 * A_br * U0 + B_br * V0)
    cbz2 = -(B_br * U0 + 2 * C_br * V0)
    # Convert to (x, y, u, v): z1 = x + i y, bz1 = x - i y, z2 = u + i v, bz2 = u - i v
    ell1 = [cz1 + cbz1, i_M2 * (cz1 - cbz1), cz2 + cbz2, i_M2 * (cz2 - cbz2)]
    # Clear common rational denominator and integer gcd of ell1 so A_q, B_q, c_val stay tiny!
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
    # Convert P1 and V1 to (x, y, u, v): x = (z1+bz1)/2, y = (z1-bz1)/(2i), u = (z2+bz2)/2, v = (z2-bz2)/(2i)
    P1_xy = zb_to_xyuv(W0 / (2 * A_tl), pari(0), U0, V0)
    V1_xy = zb_to_xyuv(-B_tl, 2 * A_tl, pari(0), pari(0))
    # Verify Gamma_1 = lam1*M1 + M2 vanishes at V1_xy, P1_xy, and ell1 is tangent!
    G1_mat = [[lam1 * M1[r][c] + M2[r][c] for c in range(4)] for r in range(4)]
    for r in range(4):
        assert sum(G1_mat[r][c] * V1_xy[c] for c in range(4)) == 0
    assert sum(G1_mat[r][c] * P1_xy[r] * P1_xy[c] for r in range(4) for c in range(4)) == 0
    assert sum(ell1[r] * P1_xy[r] for r in range(4)) == 0
    assert sum(ell1[r] * V1_xy[r] for r in range(4)) == 0
    # Verify G1_mat * P1_xy is proportional to ell1!
    gp = [sum(G1_mat[r][c] * P1_xy[c] for c in range(4)) for r in range(4)]
    k_ref = next(r for r in range(4) if ell1[r] != 0)
    rat = gp[k_ref] / ell1[k_ref]
    for r in range(4):
        assert gp[r] == rat * ell1[r]

    # 3. Determine exact sign eps in {+1, -1} so that pairing (lam1, sigma(lam1)) corresponds to T'_theta!
    # Work in K = Q(w), w^2 = 2p!
    pol_K = f"w^2 - {2*p}"
    K_bnf = pari.bnfinit(pol_K, 1)
    w_K = pari(f"Mod(w, {pol_K})")
    # Characteristic quartic F(X) = det(X*M1 + M2)
    X_var = pari("X")
    F_pol = pari.matdet(pari.matrix(4, 4, [M1[r][c]*X_var + M2[r][c] for r in range(4) for c in range(4)]))
    aF, bF, cF, dF, eF = [pari.polcoef(F_pol, 4-k) for k in range(5)]
    IF = 12*aF*eF - 3*bF*dF + cF*cF
    JF = 72*aF*cF*eF - 27*aF*dF*dF - 27*bF*bF*eF + 9*bF*cF*dF - 2*cF*cF*cF
    # Scale factor mu_scale: JF / IF = (J_E / I_E) * mu_scale^2 -> phi_F = mu_scale^2 * phi_E!
    # On E'_p: phi_0 = -8*(p+2), phi_K = 4*(p+2) + 24*w_K; check root of phi^3 - 3*IF*phi + JF = 0!
    # Rational root phi0_F = -8*(p+2) * scale_2 where I_E = 16*(4*(p+2)^2 - 3*q^2), J_E = 128*(p+2)*(9*q^2 - 8*(p+2)^2)
    IE = 16*(4*(p+2)**2 - 3*q*q)
    JE = 128*(p+2)*(9*q*q - 8*(p+2)**2)
    # Note: phi_F = (JF/JE) / (IF/IE) * phi_E! Check!
    scale_phi = (JF * IE) / (JE * IF)
    phi0_F = -8*(p+2) * scale_phi
    phiK_F = (4*(p+2) + 24*w_K) * scale_phi
    assert phi0_F**3 - 3*IF*phi0_F + JF == 0
    assert phiK_F**3 - 3*IF*phiK_F + JF == 0

    # Express any el in M2 = Q(i, s1) as u_el + i*v_el in L2(i) for a given eps in {+1, -1}:
    # Recall: y = s1 = t/2 + (di/t)*i, where t^2 = beta2 = 2*(dr + eps*w_K) in K!
    # Wait: Express el in basis {1, i, s1, i*s1} first!
    # Since s1 = y, s1^2 = dr + di*i => i = (y^2 - dr)/di, i*s1 = (y^3 - dr*y)/di:
    # Let el = m0 + m1*y + m2*y^2 + m3*y^3:
    #   y^2 = dr + di*i,  y^3 = dr*y + di*(i*y)
    #   => el = (m0 + dr*m2) + (di*m2)*i + (m1 + dr*m3)*s1 + (di*m3)*(i*s1)!
    def M2_to_c0123(el):
        l = pari.lift(el)
        m0, m1, m2, m3 = [pari.polcoef(l, k) for k in range(4)]
        return m0 + dr*m2, di*m2, m1 + dr*m3, di*m3

    def M2_to_L2_uv(el, beta2):
        """Return (u0, u1, v0, v1) in K^4 representing el = (u0 + u1*t) + i*(v0 + v1*t) with t^2 = beta2."""
        c0, c1, c2, c3 = M2_to_c0123(el)
        # u = c0 + (c2/2)*t - (c3*di/beta2)*t = c0 + (c2/2 - c3*di/beta2)*t
        # v = c1 + (c3/2)*t + (c2*di/beta2)*t = c1 + (c3/2 + c2*di/beta2)*t
        return c0, c2/2 - c3*di/beta2, c1, c3/2 + c2*di/beta2

    def check_eps_phi(eps):
        beta2 = 2 * (dr + eps * w_K)
        # Compute lam1*sigma(lam1) + lam2*sigma(lam2) in K!
        # Wait: lam1 = u1 + i*v1, sigma(lam1) = u1 - i*v1 => lam1*sigma(lam1) = u1^2 + v1^2 in L2!
        # And lam2 is obtained by s1 -> -s1, i.e. t -> -t!
        # So lam1*sigma(lam1) + lam2*sigma(lam2) = 2 * (const part of u1^2 + v1^2 in K)!
        u0, u1, v0, v1 = M2_to_L2_uv(lam1, beta2)
        # u^2 + v^2 = (u0^2 + beta2*u1^2 + v0^2 + beta2*v1^2) + 2*(u0*u1 + v0*v1)*t
        sum_pair = 2 * (u0*u0 + beta2*u1*u1 + v0*v0 + beta2*v1*v1)
        # Ferrari resolvent value for pairing (13)(24): 2*cF - 6*aF*(lam1*lam3 + lam2*lam4)  (check vs phiK_F!)
        # Wait: for F = a*(x-r1)(x-r2)(x-r3)(x-r4), cF = a*(r1r2+r1r3+r1r4+r2r3+r2r4+r3r4),
        # and the 3 roots of phi^3 - 3I phi + J = 0 are 2*cF - 6*a*(r_i r_j + r_k r_l) (or negated)!
        # Let's check exact sign via (phi_test == phiK_F or -phi_test == phiK_F)!
        phi_cand = 3*aF*sum_pair - cF
        return phi_cand

    # Verify phi0 from (lam1*lam2 + lam3*lam4):
    # Wait: lam1*lam2 = c0_q / c2_q in Q(i), so lam1*lam2 + lam3*lam4 = 2*Re(c0_q/c2_q) in Q!
    sum0 = 2 * pari.real(c0_q / c2_q)
    phi0_check = 3*aF*sum0 - cF
    assert phi0_check == phi0_F or -phi0_check == phi0_F, f"Ferrari formula mismatch: {phi0_check} vs {phi0_F}"
    ferrari_sgn = 1 if phi0_check == phi0_F else -1
    eps = None
    for eps_try in (1, -1):
        if ferrari_sgn * check_eps_phi(eps_try) == phiK_F:
            eps = eps_try
            break
    assert eps is not None, "Neither eps matched phiK_F!"
    beta2 = 2 * (dr + eps * w_K)
    print(f"p={p:5d}: matched T'_theta with eps={eps:+d}, beta2={pari.lift(beta2)}", flush=True)

    # 4. Build f_1 = ell1 * sigma(ell1) = A(x,y,u,v) + t * B(x,y,u,v) over K!
    # ell1_k = (u0_k + u1_k t) + i*(v0_k + v1_k t)
    # ell1_j * sigma(ell1_k) + ell1_k * sigma(ell1_j) = 2*(u_j u_k + v_j v_k) (for j < k), and u_j^2 + v_j^2 (for j == k)!
    uv = [M2_to_L2_uv(ell1[k], beta2) for k in range(4)]
    A_q = [pari(0)] * 10
    B_q = [pari(0)] * 10
    for idx, (j, k) in enumerate(MONOMS2):
        u0j, u1j, v0j, v1j = uv[j]
        u0k, u1k, v0k, v1k = uv[k]
        # (u0j + u1j t)(u0k + u1k t) + (v0j + v1j t)(v0k + v1k t)
        a_part = u0j*u0k + beta2*u1j*u1k + v0j*v0k + beta2*v1j*v1k
        b_part = u0j*u1k + u1j*u0k + v0j*v1k + v1j*v0k
        mult = 1 if j == k else 2
        A_q[idx] = mult * a_part
        B_q[idx] = mult * b_part

    # 5. Find Q in K[x, y, u, v] via EXACT linear system on ruling line V1 + s*P1!
    # Wait: F_2(V1 + s*P1) = F_2(V1) + 2*B_{F2}(V1, P1)*s + F_2(P1)*s^2 = f_0 + f_1*s + f_2*s^2 over M2!
    # For any quadratic form Q = sum_{m=0}^9 q_m * monom_m (with q_m in K):
    # Q(V1 + s*P1) = q_0_s + q_1_s*s + q_2_s*s^2; we require Q(V1 + s*P1) == 0 mod (f_0 + f_1*s + f_2*s^2) in M2[s],
    # i.e. f_2*q_0_s - f_0*q_2_s == 0 AND f_2*q_1_s - f_1*q_2_s == 0 in M2!
    # Notice: each M2 equation splits into 4 Q-linear equations, wait: Q has coefficients in K = Q(w), NOT Q!
    # Even simpler: Q has coefficients in Q? NO, Q is over K (Wait: A^2 - beta2*B^2 is over K, and Q vanishes on
    # ALL FOUR ruling lines L_1, L_2, L_3, L_4 = Galois orbit of L_1 over Q!!
    # WAIT A SECOND!! The set of 4 ruling lines {L_1, L_2, L_3, L_4} IS GALOIS-INVARIANT OVER Q!!
    # SO Q IS ACTUALLY DEFINED OVER Q (OR K)!!
    # Let's solve over Q FIRST (10 unknowns in Q, 8 linear equations in Q -> kernel dim 3 = <F_2, G_2, Q>!!)!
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
    assert f2_s != 0

    rows_Q = []  # 8 rows of length 10 over Q!
    # Compute for each basis monomial m=(i,j):
    #   m0 = V1[i]*V1[j], m1 = V1[i]*P1[j] + V1[j]*P1[i], m2 = P1[i]*P1[j]
    eq0_M2 = []
    eq1_M2 = []
    for (i, j) in MONOMS2:
        m0 = V1_xy[i] * V1_xy[j]
        m1 = V1_xy[i] * P1_xy[j] + V1_xy[j] * P1_xy[i]
        m2 = P1_xy[i] * P1_xy[j]
        eq0_M2.append(f2_s * m0 - f0_s * m2)
        eq1_M2.append(f2_s * m1 - f1_s * m2)
    for eq in (eq0_M2, eq1_M2):
        for deg_k in range(4):
            rows_Q.append([pari.polcoef(pari.lift(eq[m]), deg_k) for m in range(10)])

    Mat_Q = pari.matrix(8, 10, [rows_Q[r][c] for r in range(8) for c in range(10)])
    ker_Q = pari.matker(Mat_Q)
    n_ker = len(ker_Q)
    assert n_ker == 3, f"Expected 3D kernel <F_2, G_2, Q>, got {n_ker}!"
    # Pick a vector in ker_Q linearly independent from f2_q, g2_q!
    Q_vec = None
    for col in range(n_ker):
        cand = [ker_Q[col][r] for r in range(10)]
        M3 = pari.matrix(10, 3, [f2_q[r] if c == 0 else (g2_q[r] if c == 1 else cand[r]) for r in range(10) for c in range(3)])
        if int(pari.matrank(M3)) == 3:
            Q_vec = cand
            break
    assert Q_vec is not None
    # Clear denominator and integer gcd of Q_vec (defined over Q!) so c_val stays tiny!
    den_Q = 1
    for el in Q_vec:
        den_Q = math.lcm(den_Q, int(pari.denominator(el)))
    Q_vec = [int(el * den_Q) for el in Q_vec]
    g_Q = 0
    for v in Q_vec:
        g_Q = math.gcd(g_Q, abs(v))
    if g_Q > 1:
        Q_vec = [v // g_Q for v in Q_vec]
    Q_vec = [pari(v) for v in Q_vec]

    # Find exact c in K^* such that A^2 - beta2*B^2 - c * Q^2 lies in <F_2, G_2>!
    # Solve linear system: A^2 - beta2*B^2 = c * Q^2 + F_2 * R1 + G_2 * R2 (35 equations, 21 unknowns)!
    A2 = mul_qvec(A_q, A_q)
    B2 = mul_qvec(B_q, B_q)
    rhs4 = [A2[r] - beta2 * B2[r] for r in range(35)]
    Q_sq4 = mul_qvec(Q_vec, Q_vec)
    cols21 = [Q_sq4]
    for base in (f2_q, g2_q):
        for k in range(10):
            ek = [pari(1 if j == k else 0) for j in range(10)]
            cols21.append(mul_qvec(base, ek))
    M_full = pari.matrix(35, 21, [cols21[c][r] for r in range(35) for c in range(21)])
    M_hom = pari.matrix(35, 22, [cols21[c][r] if c < 21 else -rhs4[r] for r in range(35) for c in range(22)])
    ker_c = pari.matker(M_hom)
    c_val = None
    for col in range(len(ker_c)):
        if ker_c[col][21] != 0:
            c_val = ker_c[col][0] / ker_c[col][21]
            break
    assert c_val is not None and c_val != 0, "A^2 - beta2*B^2 is NOT c*Q^2 mod I(D_2)!"
    # Double check exact membership in I(D_2)!
    diff4 = [rhs4[r] - c_val * Q_sq4[r] for r in range(35)]
    assert check_in_ideal_deg4(diff4, f2_q, g2_q), "Identity A^2 - beta2*B^2 == c*Q^2 failed!"
    print(f"  EXACT IDENTITY A^2 - beta2*B^2 == c*Q^2 (mod I(D_2)) CERTIFIED! (Q is over Q!!)", flush=True)

    # 6. Solve r^2 - beta2 * s^2 = c_val * t0^2 over K = Q(sqrt(2p))!
    r_K, s_K, t0_K = solve_diag_conic_K(K_bnf, beta2, c_val)
    # Shrink projective solution (r_K, s_K, t0_K) in K via idealred on <r_K, s_K, t0_K> (preserves f_K up to K^*, Wait:
    # careful! Scaling (r_K, s_K, t0_K) by alpha in K^* scales f_K by alpha, so scale by alpha ONLY IF alpha is a square,
    # OR just multiply f_K by a rational/K^*? WAIT: f_K is ONLY well-defined mod K^{*2}! Scaling (r_K, s_K, t0_K) by alpha changes
    # f_K by alpha -> NOT allowed unless alpha in K^{*2}! Instead, scale (r_K, s_K, t0_K) by alpha^2 where alpha reduces I_rst^{1/2},
    # OR EVEN BETTER: keep (r_K, s_K, t0_K) exact (r_K^2 - beta2*s_K^2 = c_val*t0_K^2 is invariant under ANY alpha in K^*!
    # Wait: scaling (r, s, t0) -> (alpha*r, alpha*s, alpha*t0) DOES change f_K -> alpha * f_K! That WOULD change Hilbert symbols!
    # THANK GOD WE CHECKED!! Only scaling by alpha^2 (e.g. a SQUARE in K^*) preserves f_K mod K^{*2}!)
    # Check: scaling (x_M2, y_M2, w_M2) by sc_M2 in M2^* scales ell1 -> sc_M2 * ell1, so A -> N(sc_M2)*A, B -> N(sc_M2)*B,
    # c_val -> N(sc_M2)^2 * c_val, which leaves f_K invariant mod K^{*2} (since N(sc_M2) is a norm from L2(i)/L2? Wait: N_{M2/L2}(sc_M2) in L2^*,
    # and on D_2 scaling ell1 by ANY constant sc_M2 in M2^* multiplies f_1 = ell1*sigma(ell1) by u_0 + u_1*t = N(sc_M2) in L2^*,
    # which is AUTOMATICALLY absorbed by c_val and (r_K, s_K, t0_K) — WAIT: let's verify f_K mod K^{*2} is invariant!)
    # Note: in fact, f_K is ONLY well-defined up to K^*? NO! f_K is defined up to a GLOBAL constant in K^*?
    # YES!! Because prod_w (const, target_K)_w == +1 by Hilbert reciprocity!!
    # HAHA!! BY HILBERT RECIPROCITY IN K, SCALING f_K BY *ANY* NONZERO CONSTANT alpha IN K^* MULTIPLIES prod_w (f_K(P_v), target_K)_w
    # BY prod_w (alpha, target_K)_w == +1!! SO SCALING (r_K, s_K, t0_K) BY ANY alpha IN K^* IS 100% EXACT!!
    I_rst = pari.idealadd(K_bnf, pari.idealadd(K_bnf, pari.idealhnf(K_bnf, r_K), pari.idealhnf(K_bnf, s_K)), pari.idealhnf(K_bnf, t0_K))
    red_rst = pari.idealred(K_bnf, [pari.idealinv(K_bnf, I_rst), pari(1)])
    sc_K = pari.nfbasistoalg(K_bnf, red_rst[1])
    r_K, s_K, t0_K = r_K * sc_K, s_K * sc_K, t0_K * sc_K
    # Build f_K = 2*(r_K*A + beta2*s_K*B + c_val*t0_K*Q) in K[x, y, u, v]!
    fK_q = [2 * (r_K * A_q[m] + beta2 * s_K * B_q[m] + c_val * t0_K * Q_vec[m]) for m in range(10)]
    # Also shrink fK_q by idealred on its O_K ideal content (valid by Hilbert reciprocity in K!)!
    I_fK = pari(0)
    for el in fK_q:
        if el != 0:
            iel = pari.idealhnf(K_bnf, el)
            I_fK = iel if I_fK == 0 else pari.idealadd(K_bnf, I_fK, iel)
    red_fK = pari.idealred(K_bnf, [pari.idealinv(K_bnf, I_fK), pari(1)])
    sc_fK = pari.nfbasistoalg(K_bnf, red_fK[1])
    fK_q = [el * sc_fK for el in fK_q]
    # Reduce fK_q modulo <f2_q, g2_q> (eliminate two coordinates so no hidden F_2, G_2 component remains!)
    piv1, piv2 = None, None
    for i in range(10):
        for j in range(i+1, 10):
            det_p = f2_q[i]*g2_q[j] - f2_q[j]*g2_q[i]
            if det_p != 0:
                piv1, piv2 = i, j
                break
        if piv1 is not None:
            break
    det_p = f2_q[piv1]*g2_q[piv2] - f2_q[piv2]*g2_q[piv1]
    lam_f2 = (fK_q[piv1]*g2_q[piv2] - fK_q[piv2]*g2_q[piv1]) / det_p
    lam_g2 = (f2_q[piv1]*fK_q[piv2] - f2_q[piv2]*fK_q[piv1]) / det_p
    fK_q = [fK_q[m] - lam_f2*f2_q[m] - lam_g2*g2_q[m] for m in range(10)]
    # Clear common rational denominator of fK_q so coefficients are in Z[w]!
    den_fK = 1
    for el in fK_q:
        l = pari.lift(el)
        den_fK = math.lcm(den_fK, int(pari.denominator(pari.polcoef(l, 0))), int(pari.denominator(pari.polcoef(l, 1))))
    fK_q = [el * den_fK for el in fK_q]
    # Remove common integer gcd across all 20 integer coeffs!
    g_fK = 0
    for el in fK_q:
        l = pari.lift(el)
        g_fK = math.gcd(g_fK, abs(int(pari.polcoef(l, 0))), abs(int(pari.polcoef(l, 1))))
    if g_fK > 1:
        fK_q = [el / g_fK for el in fK_q]
    # Verify fK_q is not identically zero on D_2!
    assert any(el != 0 for el in fK_q), "fK_q vanished mod <F_2, G_2>!"
    print(f"  EXACT K-RATIONAL PUSHOUT FORM f_K COMPUTED in {time.time()-t_start:.2f}s!", flush=True)

    # 7. Evaluate <D_2, e'_1>_{CT(E'_p)} = prod_{w of K} (f_K(P_v), q * alpha_1^-)_{K_w}!
    alpha1_minus = (p + 8*y_bc) + (1 + 4*y_bc) * w_K
    target_K = q * alpha1_minus  # norm in K: q^2 * q * x_bc^2 = q^3 * x_bc^2!

    # Collect all bad rational primes:
    # {2, p, q} union primes dividing N(target_K) = q^3 * x_bc^2, union bad primes of D_2 & f_K!
    # Wait: what primes can have (f_K(P_v), target_K)_{K_w} != +1?
    # ONLY places w where EITHER target_K has odd valuation (ONLY primes dividing q*x_bc!), OR w | 2, OR w is real,
    # OR f_K(P_v) has odd valuation (only primes where f_K vanishes identically on D_2 mod w, or D_2 has bad reduction)!
    # Wait: to be 100% safe, include {0 (archimedean), 2, p, q}, all primes dividing x_bc, all primes dividing gcd of fK_q,
    # AND all primes dividing the content / resultant of (F_2, G_2, f_K)!
    # Actually, since target_K = q * alpha1^- is UNRAMIFIED outside {2, p, q} (wait: check! alpha1^- has even valuation at every prime ell | x_bc,
    # because ell splits in K and only ONE prime above ell divides alpha1^- with valuation 2*v_ell(x_bc)!!),
    # target_K = q * alpha1^- has EVEN VALUATION AT EVERY SINGLE PRIME OUTSIDE {2, q} (and at q, v_{q1}(alpha1^-)=0, v_{q2}(alpha1^-)=1 -> v_{q1}(q*alpha1^-)=1, v_{q2}(q*alpha1^-)=2)!
    # WAIT A SECOND!! CHECK THAT!!
    # For EVERY odd prime ell != p, q:
    #   v_w(target_K) is EVEN at every prime w | ell in K!
    #   AND at any prime w | ell where f_K has even valuation at P_v, (f_K(P_v), target_K)_{K_w} = +1!
    #   Could f_K(P_v) have ODD valuation at an odd prime w | ell (ell != 2, p, q)?
    #   ONLY if f_K is divisible by w (or D_2 and f_K have bad reduction mod ell)!
    #   Wait: let's check primes dividing norm(f_K(P_v))? NO, better: check primes where D_2 has bad reduction (primes dividing disc(F_pol)!)
    #   AND primes dividing the ideal gcd of the 10 coefficients of fK_q in O_K!
    #   EVEN BETTER: remember f_K(P_v) mod K_w^{*2} is INDEPENDENT of P_v in D_2(Q_ell) at EVERY good prime ell!
    #   Wait: let's compute the exact set of primes where D_2 has bad reduction OR f_K could vanish mod w!
    #   First, bad primes of D_2: primes dividing disc(F_pol) (from Q1, Q2)!
    #   Wait: disc(F_pol) = 16*(4*IF^3 - JF^2)/27; let's factor IF (or scale_phi) to find extra bad primes of our model (M1, M2)!
    #   And also factor the ideal gcd of fK_q in K_bnf!
    bad_Q = {2, p, q}
    # Add primes dividing x_bc
    if x_bc > 1:
        fx = pari.factor(x_bc)
        for k in range(len(fx[0])):
            bad_Q.add(int(fx[0][k]))
    # Add primes dividing ideal generated by ALL 3x3 minors of [f2_q; g2_q; fK_q] in O_K!
    # (This captures every prime w where f_K becomes a linear combination of F_2, G_2 mod w, i.e. f_K == 0 on D_2 mod w!)
    id_minors = pari(0)
    for i in range(10):
        for j in range(i+1, 10):
            d12 = f2_q[i]*g2_q[j] - f2_q[j]*g2_q[i]
            if d12 == 0:
                continue
            for k in range(j+1, 10):
                m3 = (d12 * fK_q[k]
                      - (f2_q[i]*g2_q[k] - f2_q[k]*g2_q[i]) * fK_q[j]
                      + (f2_q[j]*g2_q[k] - f2_q[k]*g2_q[j]) * fK_q[i])
                if m3 != 0:
                    id_m3 = pari.idealhnf(K_bnf, m3)
                    id_minors = id_m3 if id_minors == 0 else pari.idealadd(K_bnf, id_minors, id_m3)
    n_id_minors = abs(int(pari.idealnorm(K_bnf, id_minors)))
    if n_id_minors > 1:
        fm = pari.factor(n_id_minors)
        for k in range(len(fm[0])):
            bad_Q.add(int(fm[0][k]))
    # Add primes dividing scale_phi (bad primes of the model (M1, M2) beyond {2, p, q}!)
    num_sc = abs(int(pari.numerator(scale_phi)))
    den_sc = abs(int(pari.denominator(scale_phi)))
    for num in (num_sc, den_sc):
        if num > 1:
            fs = pari.factor(num)
            for k in range(len(fs[0])):
                bad_Q.add(int(fs[0][k]))
    # Also add primes dividing c_val and r_K, s_K, t0_K? Wait: any prime where f_K mod w becomes a square or vanishes on D_2 mod w:
    # Check! At any good prime w of D_2 (w not dividing 2*p*q*scale_phi) where f_K is not 0 mod w:
    # Does f_K(P_v) ALWAYS have even valuation (for a generic P_v in D_2(Q_ell) avoiding zeros of f_K)?
    # YES! Because on the smooth curve D_2 mod w, div(f_K) = 2 B_w is ALREADY a double divisor mod w (provided f_K != 0 mod w and D_2 is smooth mod w),
    # so EVERY point P_v in D_2(Q_ell) with f_K(P_v) != 0 mod w has v_w(f_K(P_v)) = 0 (EVEN!), hence (unit, target_K)_w = +1!!
    # THAT PROVES MATHEMATICALLY THAT THE ONLY POSSIBLE CONTRIBUTING PRIMES ARE bad_Q (plus archimedean places)!!
    print(f"  Bad rational primes S = {sorted(bad_Q)}", flush=True)

    # Now find a local point P_v in D_2(Q_v) for v = 0 (R) and each ell in bad_Q, avoiding f_K(P_v) = 0,
    # and compute prod_{w | v} (f_K(P_v), target_K)_{K_w}!
    def get_local_point_D2_from_C3(ell):
        """Get a local point (x, y, u, v) on D_2(Q_ell) via the exact map C_4 -> C_3!
        Recall: D_2 is Im(pi*Q1(z1,z2)) = Im(pi*Q2(z1,z2)) = 0 where z1 = x+iy, z2 = u+iv!
        AND for ANY (c, d, w0, w1) on C_3(Q_ell) with f4(c,d,w0,w1) = xi4 * |mu|^4:
        WAIT: even simpler! Just find a smooth point on D_2(Q_ell) directly via Hensel lifting (works at ALL ell including 2, p, q)!"""
        pass

    # Let's write a rock-solid local point finder on D_2(Q_ell) via C_3 -> D_2 (guaranteed to work EVEN at singular-mod-q reduction!!):
    # Wait: how does (c, d, W) on C_3(Q_ell) lift to (z1, z2) on D_2(Q_ell)?
    # Recall: c = pi * Q1(z1, z2), d = pi * Q2(z1, z2), W = pi * Q3(z1, z2), AND r*c + s*d + t*W = pi * z2^2!
    # SO GIVEN ANY POINT (c, d, W) ON C_3(Q_ell) WITH f4 = |r*c + s*d + t*W|^2:
    #   z2^2 = (r*c + s*d + t*W) / pi  IN Q_ell(i)!!
    #   Take z2 = sqrt((r*c + s*d + t*W) / pi) in Q_ell(i)!
    #   Wait: then z1 is recovered LINEARLY from (c, d, W) = pi*(Q1, Q2, Q3)(z1, z2)!!
    #   Specifically, from Fisher's parametrization of the conic A*c^2 + B*c*d + C*d^2 = W^2 around (c0, d0, Z0):
    #   z1 / z2 = (c*Z0 - c0*W) / (d*Z0 - d0*W)  (stereographic inverse!!)!
    # OH!! MY!! GOD!! CHECK THAT STEREOGRAPHIC INVERSE!!
    # In build_Q123: Q1(z1, z2) = c0*F(z1,z2) - z1*L(z1,z2), Q2 = d0*F - z2*L, Q3 = Z0*F!
    # Therefore:
    #   Z0*Q1 - c0*Q3 = -Z0*z1*L,   Z0*Q2 - d0*Q3 = -Z0*z2*L  ==>  z1 / z2 == (Z0*c - c0*W) / (Z0*d - d0*W)!!
    # ONE LINE!! WORKS AT EVERY SINGLE PLACE v IN {R, 2, p, q, ALL ODD PRIMES}, EVEN WITH SINGULAR REDUCTION MOD q!!
    # Let's double check! Since (z1 : z2) is homogeneous in P^1(Q_ell(i))? NO!
    # Careful: (z1, z2) -> (k*z1, k*z2) for k in Q_ell^* scales x, y, u, v by k (same point in P^3(Q_ell)!),
    # while scaling (z1, z2) by alpha in Q_ell(i)^* multiplies pi*Q_k(z1, z2) by alpha^2,
    # so Im(pi*Q_k) = 0 requires alpha^2 in Q_ell^* (which is AUTOMATIC when z2 = sqrt((r*c + s*d + t*W)/pi)!!)!
    # Compute exact r, s, t in Q(i) with r*Q1 + s*Q2 + t*Q3 = z2^2:
    i_nf = pari("Mod(t, t^2+1)")
    def zi_nf(z): return pari.real(z) + pari.imag(z)*i_nf
    M_rst = pari.matrix(3, 3, [zi_nf(Q1[0]), zi_nf(Q2[0]), zi_nf(Q3[0]),
                               zi_nf(Q1[1]), zi_nf(Q2[1]), zi_nf(Q3[1]),
                               zi_nf(Q1[2]), zi_nf(Q2[2]), zi_nf(Q3[2])])
    sol_rst = pari.matsolve(M_rst, pari.Col([0, 0, 1]))
    r_qi, s_qi, t_qi = sol_rst[0], sol_rst[1], sol_rst[2]

    def eval_p2(poly, c, d): return poly[0]*c*c + poly[1]*c*d + poly[2]*d*d

    def real_contribution():
        """Compute prod_{w | infinity in K} (f_K(P_R), target_K)_{K_w}!
        K = Q(sqrt(2p)) has TWO real embeddings: w1 (w -> +sqrt(2p)) and w2 (w -> -sqrt(2p))!
        At w1: target_K = q*((p+8y) + (1+4y)*sqrt(2p)) > 0 => Hilbert symbol ALWAYS +1!
        At w2: target_K = q*((p+8y) - (1+4y)*sqrt(2p)) = q*q*x^2 / ((p+8y)+(1+4y)sqrt(2p)) > 0 => ALSO > 0!!
        WAIT A SECOND!! target_K = q * alpha_1^- IS TOTALLY POSITIVE IN K (BOTH REAL EMBEDDINGS > 0)!!
        SO THE ARCHIMEDEAN CONTRIBUTION IS IDENTICALLY +1!!"""
        # Double-check both real embeddings of target_K > 0!
        sw = math.sqrt(2*p)
        t1 = q * ((p + 8*y_bc) + (1 + 4*y_bc)*sw)
        t2 = q * ((p + 8*y_bc) - (1 + 4*y_bc)*sw)
        assert t1 > 0 and t2 > 0
        return 1

    def padic_contribution(ell):
        """Find a point P_ell = (x, y, u, v) in D_2(Q_ell) via C_3 -> D_2 and compute
        prod_{w | ell in K} (f_K(P_ell), target_K)_{K_w} using PARI nfhilbert!"""
        prec = 34 if ell == 2 else 30
        # Helper: square roots in Q_ell (x) Q(i) (returns list of up to 2 sign-inequivalent roots [(ur, ui), ...])
        i_ell = pari.sqrt(pari(-1) + pari(f"O({ell}^{prec})")) if (ell % 4 == 1) else None
        nr_ell = next((g for g in range(2, ell) if pow(g, (ell - 1)//2, ell) == ell - 1), 1) if ell > 2 else 1

        def is_sq_Qell(val):
            vv = int(pari.valuation(val, ell))
            if vv >= prec - 4 or vv % 2 != 0:
                return False
            vu = int(pari.lift(val / pari(ell)**vv))
            return ((vu % 8) == 1) if ell == 2 else (pow(vu % ell, (ell - 1)//2, ell) == 1)

        def sqrts_Qell_i(Ar, Ai):
            if i_ell is not None:
                # Q_ell (x) Q(i) ~= Q_ell x Q_ell: (A+, A-) = (Ar + i_ell*Ai, Ar - i_ell*Ai)
                Ap, Am = Ar + i_ell * Ai, Ar - i_ell * Ai
                if not (is_sq_Qell(Ap) and is_sq_Qell(Am)):
                    return []
                sp, sm = pari.sqrt(Ap), pari.sqrt(Am)
                inv2 = pari(1) / 2
                inv2i = pari(1) / (2 * i_ell)
                return [((sp + sm) * inv2, (sp - sm) * inv2i),
                        ((sp - sm) * inv2, (sp + sm) * inv2i)]
            # Q_ell(i) is a field (ell == 2 or ell == 3 mod 4): at most 1 root up to +-1
            N = Ar*Ar + Ai*Ai
            if not is_sq_Qell(N):
                return []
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

        def nf_parts(el_nf):
            l = pari.lift(el_nf)
            return pari.polcoef(l, 0), pari.polcoef(l, 1)

        r0, r1 = nf_parts(r_qi)
        s0, s1 = nf_parts(s_qi)
        t0, t1 = nf_parts(t_qi)
        pi_r, pi_i = int(pari.real(pi_zi)), int(pari.imag(pi_zi))
        pi_N = pi_r*pi_r + pi_i*pi_i
        c0r, c0i = int(pari.real(c0_c)), int(pari.imag(c0_c))
        d0r, d0i = int(pari.real(d0_c)), int(pari.imag(d0_c))
        Z0r, Z0i = int(pari.real(Z0_c)), int(pari.imag(Z0_c))

        # Direct Hensel-lifted smooth point on D_2(Q_ell) (works instantly at v=2, p, and all good primes!):
        def eval_M_int(M, vec):
            return sum(M[i][j] * vec[i] * vec[j] for i in range(4) for j in range(4))
        def grad_M_int(M, vec):
            return [sum(2 * M[i][j] * vec[j] for j in range(4)) for i in range(4)]

        def hensel_lift_D2(seed_vec, ell_p, target_prec):
            """Lift a smooth mod-ell^k point seed_vec on {M1=M2=0} to precision O(ell^target_prec) via 2D Newton."""
            # Pick 2 coords (i1, i2) whose 2x2 Jacobian minor has minimal ell-adic valuation, fix the other 2 coords!
            g1 = [v // (2 if ell_p == 2 else 1) for v in grad_M_int(M1, seed_vec)]
            g2 = [v // (2 if ell_p == 2 else 1) for v in grad_M_int(M2, seed_vec)]
            best_pair, best_r = None, 999
            for i in range(4):
                for j in range(i+1, 4):
                    det = g1[i]*g2[j] - g1[j]*g2[i]
                    if det != 0:
                        r = int(pari.valuation(det, ell_p))
                        if r < best_r:
                            best_r, best_pair = r, (i, j)
            if best_pair is None:
                return None
            i1, i2 = best_pair
            div2 = 2 if ell_p == 2 else 1
            f1v = eval_M_int(M1, seed_vec) // div2
            f2v = eval_M_int(M2, seed_vec) // div2
            v1 = 999 if f1v == 0 else int(pari.valuation(f1v, ell_p))
            v2 = 999 if f2v == 0 else int(pari.valuation(f2v, ell_p))
            if min(v1, v2) <= 2 * best_r:
                return None
            # Newton iteration in Z/ell^M Z!
            cur = list(seed_vec)
            mod_exp = min(v1, v2)
            while mod_exp < target_prec:
                next_exp = min(target_prec, 2 * mod_exp - 2 * best_r)
                mod = ell_p ** (next_exp + best_r + 2)
                fv1 = (eval_M_int(M1, cur) // div2) % mod
                fv2 = (eval_M_int(M2, cur) // div2) % mod
                g1c = [v // div2 for v in grad_M_int(M1, cur)]
                g2c = [v // div2 for v in grad_M_int(M2, cur)]
                J = pari.matrix(2, 2, [g1c[i1], g1c[i2], g2c[i1], g2c[i2]])
                detJ = int(pari.matdet(J))
                # Solve J * [d1; d2] = -[fv1; fv2] exactly in Q, then take mod ell^next_exp!
                d1 = (-fv1 * g2c[i2] + fv2 * g1c[i2]) // (ell_p ** best_r)
                d2 = (-g1c[i1] * fv2 + g2c[i1] * fv1) // (ell_p ** best_r)
                det_u = detJ // (ell_p ** best_r)
                inv_det = pow(det_u % (ell_p ** next_exp), -1, ell_p ** next_exp)
                cur[i1] = (cur[i1] + d1 * inv_det) % (ell_p ** next_exp)
                cur[i2] = (cur[i2] + d2 * inv_det) % (ell_p ** next_exp)
                mod_exp = next_exp
            # Verify final lift!
            assert (eval_M_int(M1, cur) // div2) % (ell_p ** target_prec) == 0
            assert (eval_M_int(M2, cur) // div2) % (ell_p ** target_prec) == 0
            return cur

        def eval_fK_and_hilbert(pt_int, check_prec):
            val_K = eval_qvec(fK_q, pt_int)
            if val_K == 0:
                return None
            prs_K = pari.idealprimedec(K_bnf, ell)
            for pr in prs_K:
                base_vw = min(int(pari.idealval(K_bnf, coef, pr)) for coef in fK_q if coef != 0)
                vw = int(pari.idealval(K_bnf, val_K, pr))
                ew = int(pr[2])
                if vw - base_vw >= (check_prec - 10) * ew:
                    if ell == q:
                        print(f"    [eval_fK ell={ell}] vw={vw}, base_vw={base_vw}, check={check_prec-10}", flush=True)
                    return None
            prod_ell = 1
            for pr in prs_K:
                prod_ell *= int(pari.nfhilbert(K_bnf, val_K, target_K, pr))
            return prod_ell

        if ell == 2:
            # BFS mod 2 -> 4 -> ... -> 256 to find smooth Hensel-liftable points on D_2(Q_2)!
            sols = [(x0, x1, x2, x3) for x0 in (0,1) for x1 in (0,1) for x2 in (0,1) for x3 in (0,1)
                    if (x0 or x1 or x2 or x3) and (eval_M_int(M1,(x0,x1,x2,x3))//2)%2==0 and (eval_M_int(M2,(x0,x1,x2,x3))//2)%2==0]
            mod = 2
            for step in range(1, 10):
                next_mod = mod * 2
                next_sols = []
                for vec in sols:
                    lifted = hensel_lift_D2(vec, 2, prec)
                    if lifted is not None:
                        res_h = eval_fK_and_hilbert(lifted, prec)
                        if res_h is not None:
                            return res_h
                    if len(next_sols) > 4000:
                        continue
                    for d0 in (0, mod):
                        for d1 in (0, mod):
                            for d2 in (0, mod):
                                for d3 in (0, mod):
                                    nv = (vec[0]+d0, vec[1]+d1, vec[2]+d2, vec[3]+d3)
                                    if (eval_M_int(M1, nv)//2) % next_mod == 0 and (eval_M_int(M2, nv)//2) % next_mod == 0:
                                        next_sols.append(nv)
                sols = next_sols
                mod = next_mod
        elif ell != q:
            # Try smooth point mod ell via resultant + polrootsmod + Hensel lift first!
            x_v = pari("x")
            mv = pari.Mod(1, ell)
            for x3 in (1, 0):
                for x1 in range(0, 30):
                    if x3 == 0 and x1 == 0: continue
                    def ABC(M):
                        A_ = mv * (M[2][2] % ell)
                        B_ = mv * (2*(M[2][0]*x_v + M[2][1]*x1 + M[2][3]*x3))
                        C_ = mv * (M[0][0]*x_v*x_v + (2*M[0][1]*x1 + 2*M[0][3]*x3)*x_v + M[1][1]*x1*x1 + 2*M[1][3]*x1*x3 + M[3][3]*x3*x3)
                        return A_, B_, C_
                    A1_, B1_, C1_ = ABC(M1)
                    A2_, B2_, C2_ = ABC(M2)
                    R_ = (A1_*C2_ - A2_*C1_)**2 - (A1_*B2_ - A2_*B1_)*(B1_*C2_ - B2_*C1_)
                    if R_ == 0: continue
                    for r0_ in pari.polrootsmod(pari.lift(R_), ell):
                        x0 = int(pari.lift(r0_))
                        a1_ = int(pari.lift(pari.subst(A1_, x_v, x0))) % ell
                        b1_ = int(pari.lift(pari.subst(B1_, x_v, x0))) % ell
                        c1_ = int(pari.lift(pari.subst(C1_, x_v, x0))) % ell
                        a2_ = int(pari.lift(pari.subst(A2_, x_v, x0))) % ell
                        b2_ = int(pari.lift(pari.subst(B2_, x_v, x0))) % ell
                        c2_ = int(pari.lift(pari.subst(C2_, x_v, x0))) % ell
                        la = (a2_*b1_ - a1_*b2_) % ell
                        lb = (a2_*c1_ - a1_*c2_) % ell
                        cx2 = [(-lb * pow(la, -1, ell)) % ell] if la != 0 else (
                            [int(pari.lift(rr)) for rr in pari.polrootsmod(a1_*x_v*x_v + b1_*x_v + c1_, ell)] if (a1_ or b1_ or c1_) else [])
                        for x2 in cx2:
                            vec = (x0, x1, x2, x3)
                            if eval_M_int(M1, vec) % ell == 0 and eval_M_int(M2, vec) % ell == 0:
                                lifted = hensel_lift_D2(vec, ell, prec)
                                if lifted is not None:
                                    res_h = eval_fK_and_hilbert(lifted, prec)
                                    if res_h is not None:
                                        return res_h

        # Fallback (and primary method for v = q where D_2 is singular mod q!): exact C_3 -> D_2 lift!
        # Search (c, d) in Z^2 for a point on C_3(Q_ell) that lifts to D_2(Q_ell) with f_K != 0!
        if ell == 2:
            cands = [(c, d) for c in range(0, 64) for d in range(0, 64) if (c % 2 == 1 or d % 2 == 1)]
        else:
            lim = max(60, min(ell, 300))
            cands = [(1, 0), (0, 1)] + [(c, 1) for c in range(1, lim)] + [(1, d) for d in range(1, lim)]

        O_pad = pari(f"O({ell}^{prec})")
        k_scales = (1, ell) if ell == 2 else (1, nr_ell, ell, nr_ell * ell)
        for c, d in cands:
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
                        if int(pari.valuation(v_f2, ell)) - 2*min_v < prec - 12 or int(pari.valuation(v_g2, ell)) - 2*min_v < prec - 12:
                            continue
                        scale = pari(ell) ** (-min_v)
                        pt_int = [int(pari.lift(coord * scale)) for coord in pt_p]
                        res_h = eval_fK_and_hilbert(pt_int, prec - 6)
                        if res_h is not None:
                            return res_h
        raise RuntimeError(f"Could not find D_2(Q_{ell}) point for p={p}!")

    total_ct16 = real_contribution()
    details = []
    for ell in sorted(bad_Q):
        s_ell = padic_contribution(ell)
        total_ct16 *= s_ell
        if s_ell == -1:
            details.append(ell)
    print(f"==> p={p:5d} [{time.time()-t_start:.2f}s]: CT16 = {total_ct16:+d}  (minus primes: {details})", flush=True)
    return total_ct16

if __name__ == "__main__":
    pari.allocatemem(256*10**6, 10**9, silent=True)
    # Ground truth from PARI analytic Sha:
    # a = 3 (expected CT16 = -1): 2113, 2593, 4801, 4969, 5233
    # a = 4 (expected CT16 = +1): 19753, 27409
    # rank 2 (expected CT16 = +1): 4273, 5641
    gt = {
        2113: -1, 2593: -1, 4273: +1, 4801: -1, 4969: -1,
        5233: -1, 5641: +1, 19753: +1, 27409: +1,
    }
    ok = 0
    for p, exp in gt.items():
        val = compute_ct16(p)
        match = (val == exp)
        ok += int(match)
        print(f"    [p={p}: computed={val:+d}, expected={exp:+d} -> {'PASS!' if match else 'FAIL!'}]\n", flush=True)
    print(f"TOTAL MATCH: {ok}/{len(gt)}")
