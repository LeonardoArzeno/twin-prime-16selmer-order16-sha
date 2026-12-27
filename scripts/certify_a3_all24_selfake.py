#!/usr/bin/env python3
"""
Independent second proof of |Sel_fake^(2)(D_2 / Q)| = 0 (Stamminger 8-descent)
for ALL 24 twin primes p == 1 (mod 8), p <= 50,000 with a = 3 (CT_16 = -1),
certifying:
  - bnfcertify(M_2) == 1 (unconditional, GRH-free),
  - exact local-image completeness #im_v == sqrt(#H_v) at every v in S_bad,
  - |Sel_fake^(2)(D_2 / Q)| == 0.
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

A3_24 = [
    2113, 2593, 4801, 4969, 5233, 8089, 10009, 11353, 14449, 18313, 19081, 20641,
    23689, 27529, 31081, 31153, 33769, 34513, 35593, 36529, 38329, 39241, 41761, 42409,
]


def certify_one_a3(p: int):
    t0 = time.time()
    import cypari
    pari = cypari.pari
    pari.allocatemem(256 * 10**6, 1500 * 10**6, silent=True)
    pari.setrand(1)
    import stamminger_C8 as sc
    import certify_C8_all16_full as cert

    sc.sample_local_points_D2 = cert.complete_sampler
    data = sc.build_D2_and_ell1(p)
    bnf_ok = int(pari.bnfcertify(data["M2_bnf"]))
    assert bnf_ok == 1, f"p={p}: bnfcertify failed!"
    clgp = [int(v) for v in data["M2_bnf"][7][0][1]]
    loc_sizes = cert.assert_all_local_images_complete(data)
    sel8 = sc.compute_fake_8selmer(data)
    assert len(sel8) == 0, f"p={p}: expected |Sel_fake|=0, got {len(sel8)}!"
    dt = round(time.time() - t0, 2)
    return {
        "p": p,
        "q": p - 2,
        "pol_M2": data["pol_M2"],
        "clgp_M2": clgp,
        "bnfcertify_M2": bnf_ok,
        "S_bad": data["S_bad"],
        "local_image_sizes_verified": loc_sizes,
        "num_Sel_fake": 0,
        "elapsed_s": dt,
        "status": "PASS",
    }


def main():
    t0 = time.time()
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    out_path = os.path.join(HERE, "a3_all24_selfake_zero.json")
    results = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            results = json.load(fh)

    todo = [p for p in A3_24 if str(p) not in results or results[str(p)].get("status") != "PASS"]
    print(f"Certifying |Sel_fake| = 0 on {len(todo)}/{len(A3_24)} a=3 primes using {n_workers} workers...", flush=True)

    if todo:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(certify_one_a3, p): p for p in todo}
            for fut in as_completed(futs):
                p = futs[fut]
                rec = fut.result()
                results[str(p)] = rec
                print(
                    f"  [PASS] p={p:5d} ({rec['elapsed_s']:6.2f}s): bnfcertify=1, Cl={rec['clgp_M2']}, "
                    f"S_bad={rec['S_bad']}, |Sel_fake|=0  [{len(results)}/{len(A3_24)}]",
                    flush=True,
                )
                with open(out_path, "w", encoding="utf-8") as fh:
                    json.dump({str(k): results[str(k)] for k in A3_24 if str(k) in results}, fh, indent=2)

    assert len(results) == 24 and all(results[str(p)]["num_Sel_fake"] == 0 and results[str(p)]["bnfcertify_M2"] == 1 for p in A3_24)
    print(f"\nALL 24/24 a=3 PRIMES INDEPENDENTLY CERTIFIED |Sel_fake| = 0 IN {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
