"""
Skill Distance Validation: do O*NET skill distances predict observed occupation moves?

Data needed (all free and public; the CPS extract itself is not redistributed here,
per the IPUMS CPS terms of use, so rebuild it with the specification below)

  1. O*NET Abilities.xlsx and Skills.xlsx, in the Skill-Distance-Explorer folder
     (already in this repository).
  2. IPUMS CPS extract (https://cps.ipums.org), saved as CSV:
       Samples:   ASEC (March supplement) 2020, 2021, 2022, 2023, 2024, 2025, 2026
                  (no Basic Monthly samples)
       Variables: YEAR, CPSIDP, ASECWT, AGE, EMPSTAT, OCC, OCCLY, QOCCLY
                  (IPUMS adds identifiers such as SERIAL and PERNUM automatically;
                  QOCCLY is the data quality flag for OCCLY)
       Cases:     AGE 18-64 and EMPSTAT 10 or 12 (optional; the script filters again)
       Structure: rectangular, person records
     OCC is the current job; OCCLY is the longest job held last year. Both use the
     2018 Census occupation codes from survey year 2020 onward.
  3. U.S. Census Bureau, "2018 Census Occupation Code List with Crosswalk" (xlsx),
     from the Industry and Occupation Code Lists page at census.gov.

Design
  - Unit: ordered pair of Census occupations (origin = OCCLY, destination = OCC).
  - Outcome: number of workers aged 18-64, employed at the survey, who moved from
    origin to destination (OCC != OCCLY).
  - Data quality: records whose OCCLY was allocated by the Census Bureau (QOCCLY != 0)
    are dropped, because allocated codes produce many moves that did not happen; each
    person (CPSIDP) is kept once, in the first ASEC year observed. If these two columns
    are missing the script warns and keeps all records.
  - Model: Poisson pseudo-maximum likelihood with origin and destination fixed
    effects; standard errors clustered by origin.
  - Comparison: CHC-weighted distance vs equal-weight distance vs angular distance,
    in-sample and with 5-fold out-of-sample deviance.
  - Exploratory: implied weights by dimension group; distance bands; age and CTI change.
  - Robustness checks (allocation, repeat persons, survey weights, one-to-one codes):
    see skill_distance_robustness.py.

Run
  python skill_distance_validation.py --onet-dir . --cps cps_00003.csv.gz \
      --crosswalk census_occ_2018_crosswalk.txt --out validation_results

Citation for the CPS data: see https://cps.ipums.org/cps/citation.shtml
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold

SEED = 42
FIRST_YEAR = 2020  # CPS uses the 2018 Census occupation codes from survey year 2020


# ---------------------------------------------------------------------------
# 1. Distances from the existing framework
# ---------------------------------------------------------------------------
def load_framework(onet_dir):
    sys.path.insert(0, os.path.abspath(onet_dir))
    import skill_distance_final as sdf
    cwd = os.getcwd()
    os.chdir(onet_dir)
    try:
        df, titles = sdf.load_onet()
        gf, gc, cti, dz, dist_w, w, dims = sdf.compute(df)
    finally:
        os.chdir(cwd)
    return sdf, df, titles, cti, dz, dist_w, np.asarray(w), dims


def alt_distances(df, dz):
    z = dz.values
    diff = z[:, None, :] - z[None, :, :]
    equal = np.sqrt((diff ** 2).sum(axis=2))
    raw = df.values
    norm = np.linalg.norm(raw, axis=1)
    cos = (raw @ raw.T) / np.outer(norm, norm)
    angular = 1.0 - np.clip(cos, -1, 1)
    idx = dz.index
    return (pd.DataFrame(equal, index=idx, columns=idx),
            pd.DataFrame(angular, index=idx, columns=idx))


def group_sq_diffs(sdf, dz, dims):
    """Sum of squared z-differences by dimension group, for implied-weight checks."""
    def group_of(d):
        if d in sdf.AB_NAMES:
            if d in sdf.Gf_EL: return "ab_gf"
            if d in sdf.Gc_EL: return "ab_gc"
            if d in sdf.PHYS: return "ab_physical"
            if d in sdf.SENS: return "ab_sensory"
            return "ab_other"
        if d in sdf.SK_Gf: return "sk_gf"
        if d in sdf.SK_Gc: return "sk_gc"
        if d in sdf.SK_PHYS: return "sk_physical"
        return "sk_other"
    groups = pd.Series([group_of(d) for d in dims], index=dims)
    z = dz.values
    out = {}
    for g in sorted(groups.unique()):
        cols = np.where(groups.values == g)[0]
        d = z[:, None, cols] - z[None, :, cols]
        out[g] = pd.DataFrame((d ** 2).sum(axis=2), index=dz.index, columns=dz.index)
    return out, groups


# ---------------------------------------------------------------------------
# 2. SOC -> Census occupation crosswalk
# ---------------------------------------------------------------------------
SOC_RE = re.compile(r"^\d{2}-\d[0-9X]{3}$")
CEN_RE = re.compile(r"^\d{4}$")


def _crosswalk_rows(path):
    """Yield cell lists from the 2018 Census Occ Code List sheet only.

    Accepts the original .xlsx, or a plain-text export where each sheet starts
    with a line '## Sheet: <name>' and cells are tab separated. Other sheets
    (for example the 2010 to 2018 crosswalk) hold 2010 codes and are skipped.
    """
    target = "2018 census occ code list"
    if str(path).lower().endswith((".xlsx", ".xls")):
        book = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
        names = [n for n in book if n.strip().lower() == target]
        if not names:
            names = [n for n in book if "2010" not in n]
            print("  Warning: sheet '2018 Census Occ Code List' not found; "
                  f"scanning {names}")
        for name in names:
            for row in book[name].itertuples(index=False):
                yield [str(c).strip() for c in row if isinstance(c, str) or pd.notna(c)]
        return
    keep = False
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("## Sheet:"):
                keep = line.split(":", 1)[1].strip().lower() == target
                continue
            if keep:
                yield [c.strip() for c in line.rstrip("\n").split("\t") if c.strip()]


def read_crosswalk(path):
    pairs = []
    for cells in _crosswalk_rows(path):
        cen = [c for c in cells if CEN_RE.match(c)]
        soc = [c for c in cells if SOC_RE.match(c)]
        if cen and soc:
            pairs.append((int(cen[0]), soc[0]))
    xw = pd.DataFrame(pairs, columns=["census", "soc_pattern"]).drop_duplicates()
    if xw.empty:
        sys.exit("No Census-SOC rows found in the crosswalk file. Check the file.")
    return xw


def _soc_prefix(pattern):
    """Prefix a detailed SOC must start with to fall under a Census code.

    'X' marks a wildcard digit (51-91XX). A trailing zero marks a broad or
    minor SOC group when no detailed code ends that way, so '11-2030' covers
    11-203x and '47-4090' covers 47-409x.
    """
    p = pattern.rstrip("X")
    if p != pattern:
        return p
    if pattern.endswith("00"):
        return pattern[:-2]
    if pattern.endswith("0"):
        return pattern[:-1]
    return None


def map_soc_to_census(socs, xw):
    exact = dict(zip(xw.soc_pattern, xw.census))
    groups = []
    for p, c in zip(xw.soc_pattern, xw.census):
        pre = _soc_prefix(p)
        if pre:
            groups.append((pre, c))
    groups.sort(key=lambda t: -len(t[0]))
    out = {}
    for s in socs:
        if s in exact:
            out[s] = exact[s]
            continue
        for pre, c in groups:
            if s.startswith(pre):
                out[s] = c
                break
    return pd.Series(out, name="census")


def to_census(mat, soc2cen):
    socs = [s for s in mat.index if s in soc2cen.index]
    m = mat.loc[socs, socs].copy()
    lab = soc2cen.loc[socs].values
    m.index, m.columns = lab, lab
    return m.groupby(level=0).mean().T.groupby(level=0).mean().T


# ---------------------------------------------------------------------------
# 3. CPS moves
# ---------------------------------------------------------------------------
def load_cps(path, codes, clean=True):
    cps = pd.read_csv(path)
    cps.columns = [c.upper() for c in cps.columns]
    need = ["YEAR", "ASECWT", "AGE", "EMPSTAT", "OCC", "OCCLY"]
    miss = [c for c in need if c not in cps.columns]
    if miss:
        sys.exit(f"CPS extract is missing columns: {miss}")
    if "ASECFLAG" in cps.columns:
        cps = cps[cps.ASECFLAG == 1]
    cps = cps[(cps.YEAR >= FIRST_YEAR) & cps.AGE.between(18, 64) & cps.EMPSTAT.isin([10, 12])]
    cps = cps[cps.OCC.isin(codes) & cps.OCCLY.isin(codes)].copy()
    cps["mover"] = (cps.OCC != cps.OCCLY).astype(int)
    if clean:
        if "QOCCLY" in cps.columns:
            n0 = len(cps)
            cps = cps[cps.QOCCLY == 0]
            print(f"Dropped {n0 - len(cps):,} records with allocated OCCLY")
        else:
            print("Warning: QOCCLY not in extract; allocated OCCLY records are kept")
        if "CPSIDP" in cps.columns:
            n0 = len(cps)
            cps = cps[cps.CPSIDP > 0].sort_values("YEAR").drop_duplicates("CPSIDP", keep="first")
            print(f"Dropped {n0 - len(cps):,} repeat records of the same person")
        else:
            print("Warning: CPSIDP not in extract; repeat records of the same person are kept")
    return cps


def closed_set_coverage(path, codes):
    """Share of occupation changers (origin in the set) whose new job is outside the set."""
    cps = pd.read_csv(path)
    cps.columns = [c.upper() for c in cps.columns]
    cps = cps[(cps.YEAR >= FIRST_YEAR) & cps.AGE.between(18, 64) & cps.EMPSTAT.isin([10, 12])]
    cps = cps[cps.OCCLY.isin(codes)]
    if "QOCCLY" in cps.columns:
        cps = cps[cps.QOCCLY == 0]
    if "CPSIDP" in cps.columns:
        cps = cps[cps.CPSIDP > 0].sort_values("YEAR").drop_duplicates("CPSIDP", keep="first")
    changers = cps[cps.OCC != cps.OCCLY]
    out = (~changers.OCC.isin(codes)).sum()
    return pd.DataFrame([{"workers_with_origin_in_set": len(cps),
                          "occupation_changers": len(changers),
                          "changers_leaving_set": int(out),
                          "share_leaving_set": out / len(changers) if len(changers) else np.nan}])


def pair_table(cps, codes):
    movers = cps[cps.mover == 1]
    counts = movers.groupby(["OCCLY", "OCC"]).size()
    grid = pd.MultiIndex.from_product([codes, codes], names=["origin", "dest"])
    pt = pd.DataFrame(index=grid).reset_index()
    pt = pt[pt.origin != pt.dest]
    pt["n"] = [counts.get((o, d), 0) for o, d in zip(pt.origin, pt.dest)]
    keep_o = pt.groupby("origin").n.sum()
    keep_d = pt.groupby("dest").n.sum()
    pt = pt[pt.origin.isin(keep_o[keep_o > 0].index) & pt.dest.isin(keep_d[keep_d > 0].index)]
    return pt.reset_index(drop=True)


def attach(pt, mat, name):
    s = mat.stack()
    s.index.names = ["origin", "dest"]
    return pt.merge(s.rename(name).reset_index(), on=["origin", "dest"], how="left")


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
def design(pt, cols):
    fe = pd.get_dummies(pt[["origin", "dest"]].astype(str), drop_first=True, dtype=float)
    x = pd.concat([pt[cols].astype(float), fe], axis=1)
    return sm.add_constant(x, has_constant="add")


def fit_ppml(pt, cols):
    x = design(pt, cols)
    res = sm.GLM(pt.n.values, x, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": pt.origin.values})
    return res


def poisson_deviance(y, mu):
    mu = np.clip(mu, 1e-12, None)
    term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return 2.0 * np.sum(term - (y - mu))


def cv_deviance(pt, cols, k=5):
    x = design(pt, cols)
    y = pt.n.values
    total = 0.0
    for tr, te in KFold(k, shuffle=True, random_state=SEED).split(x):
        keep = x.columns[(x.iloc[tr] != 0).any(axis=0)]
        m = sm.GLM(y[tr], x.iloc[tr][keep], family=sm.families.Poisson()).fit()
        total += poisson_deviance(y[te], m.predict(x.iloc[te][keep]))
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onet-dir", default=".")
    ap.add_argument("--cps", required=True)
    ap.add_argument("--crosswalk", required=True)
    ap.add_argument("--out", default="validation_output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sdf, df, titles, cti, dz, dist_w, w, dims = load_framework(a.onet_dir)
    dist_eq, dist_ang = alt_distances(df, dz)
    groups_sq, groups = group_sq_diffs(sdf, dz, dims)

    xw = read_crosswalk(a.crosswalk)
    soc2cen = map_soc_to_census(dist_w.index, xw)
    print(f"Crosswalk: {len(soc2cen)} of {len(dist_w)} SOCs mapped to "
          f"{soc2cen.nunique()} Census codes")
    pd.DataFrame({"soc": soc2cen.index, "census": soc2cen.values,
                  "title": [titles.get(s, "") for s in soc2cen.index]}).to_csv(
        os.path.join(a.out, "soc_census_map.csv"), index=False)

    mats = {"dist_chc": to_census(dist_w, soc2cen),
            "dist_equal": to_census(dist_eq, soc2cen),
            "dist_angular": to_census(dist_ang, soc2cen)}
    for g, m in groups_sq.items():
        mats["sq_" + g] = to_census(m, soc2cen)
    cti_c = cti.loc[soc2cen.index].groupby(soc2cen.values).mean()
    codes = sorted(mats["dist_chc"].index)

    cps = load_cps(a.cps, codes)
    print(f"CPS: {len(cps):,} workers aged 18-64 in mapped occupations, "
          f"{cps.mover.sum():,} occupation movers, years {cps.YEAR.min()}-{cps.YEAR.max()}")
    cov = closed_set_coverage(a.cps, codes)
    cov.to_csv(os.path.join(a.out, "closed_set_coverage.csv"), index=False)
    print(f"Changers whose new job is outside the 150 occupations: "
          f"{cov.share_leaving_set.iloc[0]:.1%} (not modeled)")
    pt = pair_table(cps, codes)
    for name, m in mats.items():
        pt = attach(pt, m, name)
    pt.to_csv(os.path.join(a.out, "pair_table.csv"), index=False)
    print(f"Pairs in model: {len(pt):,}; pairs with at least one move: {(pt.n > 0).sum():,}")

    # H1 and H2: each distance alone, standardized so coefficients are comparable
    rows = []
    for name in ["dist_chc", "dist_equal", "dist_angular"]:
        pt[name + "_z"] = (pt[name] - pt[name].mean()) / pt[name].std()
        r = fit_ppml(pt, [name + "_z"])
        rows.append({"distance": name,
                     "coef_per_sd": r.params[name + "_z"],
                     "se_cluster_origin": r.bse[name + "_z"],
                     "p_value": r.pvalues[name + "_z"],
                     "rate_ratio_per_sd": np.exp(r.params[name + "_z"]),
                     "in_sample_deviance": r.deviance,
                     "cv5_deviance": cv_deviance(pt, [name + "_z"])})
    base = fit_ppml(pt.assign(_zero=0.0), [])
    comp = pd.DataFrame(rows)
    comp["deviance_explained_vs_fe_only"] = 1 - comp.in_sample_deviance / base.deviance
    comp.to_csv(os.path.join(a.out, "h1_h2_distance_comparison.csv"), index=False)
    print("\nH1/H2 distance comparison (lower cv5_deviance = better prediction)")
    print(comp.round(4).to_string(index=False))

    # Exploratory: implied weights by dimension group
    gcols = [c for c in pt.columns if c.startswith("sq_")]
    for c in gcols:
        pt[c + "_s"] = pt[c] / pt[c].std()
    r = fit_ppml(pt, [c + "_s" for c in gcols])
    imp = pd.DataFrame({"group": [c[3:] for c in gcols],
                        "n_dims": [int((groups == c[3:]).sum()) for c in gcols],
                        "framework_weight": [float(np.mean(w[groups.values == c[3:]])) for c in gcols],
                        "coef": [r.params[c + "_s"] for c in gcols],
                        "se": [r.bse[c + "_s"] for c in gcols]})
    imp.to_csv(os.path.join(a.out, "exploratory_implied_weights.csv"), index=False)
    print("\nExploratory: group penalties (more negative = gap matters more for moves)")
    print(imp.round(4).to_string(index=False))

    # Exploratory: distance bands vs observed move rate
    origin_size = cps.groupby("OCCLY").size()
    pt["rate_per_1000"] = 1000 * pt.n / pt.origin.map(origin_size)
    pt["band"] = pd.cut(pt.dist_chc, [-np.inf, 10, 12, np.inf], labels=["<10", "10-12", ">12"])
    bands = pt.groupby("band", observed=True).agg(pairs=("n", "size"), moves=("n", "sum"),
                                                  mean_rate_per_1000=("rate_per_1000", "mean"))
    bands.to_csv(os.path.join(a.out, "exploratory_distance_bands.csv"))
    print("\nExploratory: move rate by distance band")
    print(bands.round(3).to_string())

    # Exploratory: age and change in CTI among movers
    mv = cps[cps.mover == 1].copy()
    mv["delta_cti"] = mv.OCC.map(cti_c) - mv.OCCLY.map(cti_c)
    mv["age_band"] = pd.cut(mv.AGE, [17, 34, 49, 64], labels=["18-34", "35-49", "50-64"])
    age = mv.groupby("age_band", observed=True).apply(
        lambda g: pd.Series({"movers": len(g),
                             "weighted_mean_delta_cti": np.average(g.delta_cti, weights=g.ASECWT)}),
        include_groups=False)
    x = pd.get_dummies(mv[["YEAR"]].astype(str), drop_first=True, dtype=float)
    x["age50plus"] = (mv.AGE >= 50).astype(float)
    ols = sm.WLS(mv.delta_cti.values, sm.add_constant(x), weights=mv.ASECWT.values).fit(cov_type="HC1")
    age.to_csv(os.path.join(a.out, "exploratory_age_cti.csv"))
    print("\nExploratory: change in CTI among movers by age band")
    print(age.round(4).to_string())
    print(f"Age 50+ vs under 50, year fixed effects: coef={ols.params['age50plus']:.4f}, "
          f"se={ols.bse['age50plus']:.4f}, p={ols.pvalues['age50plus']:.4f}")
    print(f"\nAll tables written to {a.out}/")


if __name__ == "__main__":
    main()
