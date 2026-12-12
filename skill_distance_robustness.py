"""
Robustness checks for the skill distance validation.

Requires an IPUMS CPS ASEC extract (2020-2026) with these variables:
  YEAR, SERIAL, PERNUM, CPSIDP, ASECWT, AGE, EMPSTAT, OCC, OCCLY, QOCCLY
The extract is not redistributed (IPUMS CPS terms of use).

Specifications
  baseline     all employed workers aged 18-64 in mapped occupations
  no_alloc     drop records whose OCCLY was allocated by the Census Bureau (QOCCLY != 0)
  one_per_id   keep one record per person (first ASEC year in which CPSIDP appears)
  main         no_alloc and one_per_id together
  weighted     main, with move counts weighted by ASECWT (scaled to mean 1)
  one_to_one   main, restricted to Census codes that map to exactly one O*NET SOC

Run
  python skill_distance_robustness.py --onet-dir . --cps cps_00003.csv.gz \
      --crosswalk census_occ_2018_crosswalk.txt --out validation_results --seeds 5
"""
import argparse
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sdv", os.path.join(HERE, "skill_distance_validation.py"))
sdv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sdv)

DISTS = ["dist_chc", "dist_equal", "dist_angular"]


def build_pairs(cps, codes, mats, weight=None):
    movers = cps[cps.mover == 1]
    if weight is None:
        counts = movers.groupby(["OCCLY", "OCC"]).size()
    else:
        counts = movers.groupby(["OCCLY", "OCC"])[weight].sum()
    grid = pd.MultiIndex.from_product([codes, codes], names=["origin", "dest"])
    pt = pd.DataFrame(index=grid).reset_index()
    pt = pt[pt.origin != pt.dest]
    pt["n"] = [float(counts.get((o, d), 0.0)) for o, d in zip(pt.origin, pt.dest)]
    ko = pt.groupby("origin").n.sum()
    kd = pt.groupby("dest").n.sum()
    pt = pt[pt.origin.isin(ko[ko > 0].index) & pt.dest.isin(kd[kd > 0].index)].reset_index(drop=True)
    for name in DISTS:
        pt = sdv.attach(pt, mats[name].loc[codes, codes], name)
        pt[name + "_z"] = (pt[name] - pt[name].mean()) / pt[name].std()
    return pt


def cv_dev(pt, cols, seed, k=5):
    x = sdv.design(pt, cols)
    y = pt.n.values
    total = 0.0
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(x):
        keep = x.columns[(x.iloc[tr] != 0).any(axis=0)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = sm.GLM(y[tr], x.iloc[tr][keep], family=sm.families.Poisson()).fit()
            mu = m.predict(x.iloc[te][keep])
        total += sdv.poisson_deviance(y[te], mu)
    return total


def run_spec(label, cps, codes, mats, seeds, weight=None):
    pt = build_pairs(cps, codes, mats, weight)
    row = {"spec": label, "workers": len(cps), "movers": int(cps.mover.sum()),
           "mover_rate": cps.mover.mean(), "pairs": len(pt), "pairs_with_moves": int((pt.n > 0).sum())}
    for name in DISTS:
        r = sdv.fit_ppml(pt, [name + "_z"])
        row[name + "_coef"] = r.params[name + "_z"]
        row[name + "_se"] = r.bse[name + "_z"]
        row[name + "_p"] = r.pvalues[name + "_z"]
        row[name + "_dev"] = r.deviance
    cv = pd.DataFrame([{**{name: cv_dev(pt, [name + "_z"], s) for name in DISTS},
                        "fe_only": cv_dev(pt, [], s)} for s in range(seeds)])
    for c in cv.columns:
        row["cv_mean_" + c] = cv[c].mean()
    row["seeds_chc_beats_equal"] = int((cv.dist_chc < cv.dist_equal).sum())
    row["seeds_angular_best"] = int(((cv.dist_angular < cv.dist_chc) & (cv.dist_angular < cv.dist_equal)).sum())
    row["seeds"] = seeds
    return row, pt


def bands(pt, cps):
    size = cps.groupby("OCCLY").size()
    pt = pt.copy()
    pt["rate_per_1000"] = 1000 * pt.n / pt.origin.map(size)
    pt["band"] = pd.cut(pt.dist_chc, [-np.inf, 10, 12, np.inf], labels=["<10", "10-12", ">12"])
    return pt.groupby("band", observed=True).agg(pairs=("n", "size"), moves=("n", "sum"),
                                                 mean_rate_per_1000=("rate_per_1000", "mean"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onet-dir", default=".")
    ap.add_argument("--cps", required=True)
    ap.add_argument("--crosswalk", required=True)
    ap.add_argument("--out", default="robustness_output")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--specs", default="baseline,no_alloc,one_per_id,main,weighted,one_to_one",
                    help="comma-separated subset of specifications to run")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    _, df, _, _, dz, dist_w, _, _ = sdv.load_framework(a.onet_dir)
    dist_eq, dist_ang = sdv.alt_distances(df, dz)
    soc2cen = sdv.map_soc_to_census(dist_w.index, sdv.read_crosswalk(a.crosswalk))
    mats = {"dist_chc": sdv.to_census(dist_w, soc2cen),
            "dist_equal": sdv.to_census(dist_eq, soc2cen),
            "dist_angular": sdv.to_census(dist_ang, soc2cen)}
    codes = sorted(mats["dist_chc"].index)
    one_to_one = sorted(c for c, k in soc2cen.value_counts().items() if k == 1)

    raw = pd.read_csv(a.cps)
    raw.columns = [c.upper() for c in raw.columns]
    base = sdv.load_cps(a.cps, codes, clean=False)
    miss = [c for c in ["CPSIDP", "QOCCLY"] if c not in base.columns]
    if miss:
        raise SystemExit(f"CPS extract is missing columns: {miss}")

    # Integrity checks on the extract itself
    emp = raw[(raw.AGE.between(18, 64)) & raw.EMPSTAT.isin([10, 12])]
    chk = pd.DataFrame({
        "share_occly_allocated": emp.groupby("YEAR").QOCCLY.apply(lambda s: (s != 0).mean()),
        "mover_rate_allocated": emp.assign(m=emp.OCC != emp.OCCLY).groupby(["YEAR"]).apply(
            lambda g: g.loc[g.QOCCLY != 0, "m"].mean(), include_groups=False),
        "mover_rate_reported": emp.assign(m=emp.OCC != emp.OCCLY).groupby(["YEAR"]).apply(
            lambda g: g.loc[g.QOCCLY == 0, "m"].mean(), include_groups=False),
        "share_repeat_person": emp.groupby("YEAR").CPSIDP.apply(
            lambda s: s.isin(emp.loc[emp.YEAR != s.name, "CPSIDP"]).mean()),
    })
    chk.to_csv(os.path.join(a.out, "extract_integrity_by_year.csv"))
    print("Extract integrity by year")
    print(chk.round(4).to_string())

    no_alloc = base[base.QOCCLY == 0]
    first = base.sort_values("YEAR").drop_duplicates("CPSIDP", keep="first")
    main_s = no_alloc.sort_values("YEAR").drop_duplicates("CPSIDP", keep="first").copy()
    main_s["w"] = main_s.ASECWT / main_s.ASECWT.mean()
    oto = main_s[main_s.OCC.isin(one_to_one) & main_s.OCCLY.isin(one_to_one)]

    specs = [("baseline", base, codes, None), ("no_alloc", no_alloc, codes, None),
             ("one_per_id", first, codes, None), ("main", main_s, codes, None),
             ("weighted", main_s, codes, "w"), ("one_to_one", oto, one_to_one, None)]
    wanted = a.specs.split(",")
    rows, keep_pt = [], None
    for label, d, cds, wt in specs:
        if label not in wanted:
            continue
        row, pt = run_spec(label, d, cds, mats, a.seeds, wt)
        rows.append(row)
        pd.DataFrame([row]).to_csv(os.path.join(a.out, f"robustness_{label}.csv"), index=False)
        print(f"done {label}", flush=True)
        if label == "main":
            keep_pt = pt
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "robustness_summary.csv"), index=False)
    show = ["spec", "workers", "movers", "pairs_with_moves",
            "dist_chc_coef", "dist_chc_se", "dist_equal_coef", "dist_angular_coef",
            "cv_mean_dist_chc", "cv_mean_dist_equal", "cv_mean_dist_angular", "cv_mean_fe_only",
            "seeds_chc_beats_equal", "seeds_angular_best"]
    print("\nRobustness summary")
    print(res[show].round(3).to_string(index=False))

    if keep_pt is None:
        return
    b = bands(keep_pt, main_s)
    b.to_csv(os.path.join(a.out, "distance_bands_main.csv"))
    print("\nMove rate by distance band (main specification)")
    print(b.round(3).to_string())
    print(f"\nOne-to-one Census codes: {len(one_to_one)} of {len(codes)}")


if __name__ == "__main__":
    main()
