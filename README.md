# Explicit 16-Selmer Descent, Closed-Form Quartic Splitting, and Order-16 Elements of Sha on Twin-Prime and Thickened Frey Elliptic Curves

**Author:** Leonardo Arzeno ([ORCID 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 27, 2026 (`v1.0.1`)  
**MSC 2020:** `Primary 11G05; Secondary 11G40, 11R16, 11Y50`  
**Repository:** https://github.com/LeonardoArzeno/twin-prime-16selmer-order16-sha  
**Zenodo DOI:** [10.5281/zenodo.25700041](https://doi.org/10.5281/zenodo.25700041) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25700041.svg)](https://doi.org/10.5281/zenodo.25700041)

## Overview

Pushes explicit descent on the twin-prime elliptic curve $E_p : y^2 = x(x - 2)(x - p)$ and the thickened Frey family $E^{(p, q_0)} : y^2 = x(x - p)(x + 2q_0)$ ($r = p + 2q_0$) to purely algebraic $16$-Selmer descent and explicit Stamminger $8$-coverings $C_8^\pm \subset \mathbb{P}^3_{\mathbb{Q}}$ of $E'_p$, completely free of GRH, BSD, or any open conjecture:

1. **Closed-form $\mathbb{Q}(i)$-splitting and $\alpha$-cancellation (Theorem 1.1):** On both $E_p$ and the Law 1 cells of $E^{(p, q_0)}$, the universal binary quartic $g_2^{(q_0)}(u, v)$ has exact discriminant $\Delta_t = -16p^2$ and defines $L_4^{(q_0)} = \mathbb{Q}(i, \sqrt{(1+i)\overline{\pi_{q_0}}\pi_r})$, ramified at most above $\{2, q_0, r\}$ (always unramified at $p$).
2. **Purely algebraic $16$-Selmer descent (Theorem 1.2 & Lemma 3.2):** Via the étale-algebra $\mathbb{Q} \times K$ Weil-pairing decomposition ($K = \mathbb{Q}(\sqrt{2p})$), computes $\mathrm{CT}_{16}(E_p) = \langle [D_2], e'_1 \rangle_{\mathrm{CT}(E'_p)} = \prod_{w \mid K}(f_K(P_v), q\alpha_1^-)_{K_w}$ across all $40/40$ surviving curves $p \equiv 1 \pmod 8$, $p \le 50{,}000$: exactly $24$ have $\mathrm{CT}_{16} = -1$ (proving $\operatorname{rank} E_p(\mathbb{Q}) = 0$ and $\mathrm{Sha}(E_p/\mathbb{Q})[2^\infty] \cong (\mathbb{Z}/8\mathbb{Z})^2$, raising algebraic rank-$0$ resolution in $p \equiv 1 \pmod 8$ from $75.76\%$ to **$90.30\%$** [$149/165$], and algebraic $2^\infty$-Selmer corank resolution across all $704$ twin primes $7 \le p \le 50{,}000$ to **$99.72\%$** [$702/704$]). Independently certifies $|\mathrm{Sel}_{\mathrm{fake}}^{(2)}(D_2/\mathbb{Q})| = 0$ (GRH-free via `bnfcertify = 1` and exact local-image completeness $\#\operatorname{im}_v = \sqrt{\#H_v}$) on **all $24/24$** $a = 3$ primes.
3. **Explicit Stamminger $8$-coverings $C_8^\pm \subset \mathbb{P}^3_{\mathbb{Q}}$, order-$16$ elements of $\mathrm{Sha}$, and $704/704$ unconditional exact ranks (Theorem 1.3 & Corollary 1.4):** For $p = 19753$ and $p = 27409$, certifies $|\mathrm{Sel}_{\mathrm{fake}}^{(2)}(D_2/\mathbb{Q})| = 4$ and $16$ fixed everywhere-locally-soluble coverings $C_8^\pm \subset \mathbb{P}^3_{\mathbb{Q}}$ ($8$ per prime, both signs certified $2$-adically by Hensel), proving unconditionally $\operatorname{rank} E_p(\mathbb{Q}) = 0$, $\mathrm{Sha}(E'_p/\mathbb{Q})[2^\infty] \supseteq (\mathbb{Z}/8\mathbb{Z})^2$, $\mathrm{Sha}(E_p/\mathbb{Q})[2^\infty] \supseteq (\mathbb{Z}/16\mathbb{Z})^2$ ($\#\mathrm{Sha}_{\mathrm{an}} = 256$), and $C_8^\pm(\mathbb{Q}) = \emptyset$. Using CFS-minimized, LLL-reduced $4$-coverings of $E'_p$, finds new high-height second generators on $p = 31849, 34129, 47713$ ($\hat{h}_{E'} = 81.29, 70.16, 70.93$, exact BSD regulator ratio $1.000000$), closing **all $165/165$ ($100\%$)** exact Mordell–Weil ranks in $p \equiv 1 \pmod 8$, $p \le 50{,}000$ (resolving all five curves without generators in Joshi `arXiv:2508.12340`) and—together with $174$ curves in $p \equiv 7 \pmod 8$ and $365$ curves in $p \equiv 3, 5 \pmod 8$ ($71$ explicit points + $294$ via Gross–Zagier–Kolyvagin with $L'(E_p, 1) \ge 2.19938 > 0$)—**all $704/704$ ($100\%$)** exact Mordell–Weil ranks across $7 \le p \le 50{,}000$.
4. **Universal $E_p[4]$ action, local Kummer extensions, $32$-Selmer reduction, and thickened Frey transfer (Proposition 1.5 & Theorem 1.6):** Exhibits the universal $\mathrm{Gal}(\mathbb{Q}(E_p[4])/\mathbb{Q})$ matrices, verifies the local Kummer-killing extensions $E_w$, proves the pullback identity on $C_8^\pm$ and $\langle [C_8^\pm], e'_1 \rangle_{\mathrm{CT}} = \langle [D_2], [D_1] \rangle_{\mathrm{CT}}$, and verifies the Theorem 1.1 transfer on $24/24$ thickened triples (identifying the first thickened analytic $a_{\mathrm{an}} = 3$ curve $(7927, 5, 7937)$ with $L_4^{(5)} = \mathbb{Q}(i, \sqrt{271 - 77i})$).

## Scope and Dependencies

Companion to Artigo 7 ([doi:10.5281/zenodo.25648943](https://doi.org/10.5281/zenodo.25648943)) and Artigo 8 ([doi:10.5281/zenodo.25649329](https://doi.org/10.5281/zenodo.25649329)), building on Cassels (1965, 1998), Gross–Zagier (1986), Kolyvagin (1989), Qiu–Zhang (2001), Stamminger (2005), Cremona–Fisher–O'Neil–Simon–Stoll (2015), and Fisher (2017, 2022). AI coding and writing assistants were used during computation, code generation, and manuscript drafting; all theorems, proofs, and computational certificates were independently audited and verified.

## Repository Contents & MD5 Checksums (`v1.0.1`)

| File | Size (bytes) | MD5 |
|---|---:|---|
| `paper/Artigo9_Explicit_16Selmer_Order16_Sha_TwinPrime_Frey_Curves.pdf` | 641,554 | `8B53A4E1E814C9305943D76D5B1DB26F` |
| `paper/Artigo9_Explicit_16Selmer_Order16_Sha_TwinPrime_Frey_Curves.tex` | 70,538 | `056C7512511C00292B7AE1C8CEEC0265` |
| `scripts/C8_certified_all16_a4.json` | 54,771 | `AD67A6C663204B0E01B4B3B7921779DD` |
| `scripts/a3_all24_selfake_zero.json` | 18,999 | `719E402F6C74AB4E7742B66E3D32CD3A` |
| `scripts/census_16selmer_50k.json` | 5,295 | `874D9F0AE85AD004D2D6E954BE337F0B` |
| `scripts/certify_C8_all16_full.py` | 24,628 | `2AE9BA5674C2C60E03EA11C89C698017` |
| `scripts/certify_a3_all24_selfake.py` | 3,345 | `D0D3DCF05DEFBE31F295D3F2FF842B8F` |
| `scripts/certify_rank1_odd_365.py` | 3,922 | `539FE52B293FD751CB574097A2BB21FE` |
| `scripts/prototype_frente1_ew_selmer.py` | 17,046 | `2E2F67E9D40EF58879664E843D33DBDA` |
| `scripts/rank1_odd_365_generators.json` | 105,017 | `CF955D59A6C00173DD497567D744F595` |
| `scripts/rank2_new_generators_31849_34129_47713.json` | 3,670 | `48C302C69C2973A5D08C88F44DB514F8` |
| `scripts/run_16selmer.py` | 48,826 | `108CBDCD4C05B936EC5EECE0521CB19B` |
| `scripts/selmer16_32_lab.py` | 15,374 | `CF93EB1D5F77409BA4E004B4D2300B05` |
| `scripts/solve_gamma1_fast.py` | 27,659 | `49CF78E9305BDC918CA260560EC0F63B` |
| `scripts/stamminger_C8.py` | 27,910 | `F3C7687D007F645F84CFA1081F4EE266` |
| `scripts/test_16selmer_v2.py` | 5,743 | `7B6248E4331F3A735AB2831FBD198E60` |
| `scripts/test_thick_frey_8_16selmer.py` | 7,547 | `A393A8366494111634384F74C7CAB1E5` |
| `scripts/verify_artigo9_16selmer.py` | 14,649 | `ED6089C328AECCA6317B4394ADDDEC11` |

## Reproducing Verification & PDF

Requires Python 3 with `sympy` and `cypari` (PARI/GP bindings).

```bash
python scripts/verify_artigo9_16selmer.py
python scripts/certify_C8_all16_full.py
python scripts/certify_a3_all24_selfake.py
python scripts/certify_rank1_odd_365.py
python scripts/test_thick_frey_8_16selmer.py
pdflatex -interaction=nonstopmode paper/Artigo9_Explicit_16Selmer_Order16_Sha_TwinPrime_Frey_Curves.tex
pdflatex -interaction=nonstopmode paper/Artigo9_Explicit_16Selmer_Order16_Sha_TwinPrime_Frey_Curves.tex
```

## License

Preprint and accompanying documentation are released under **CC BY 4.0**; verification scripts are released under **MIT**.
