"""Batch valuation: value many loans at once (new applications or a whole loan book).

Input: a CSV with one row per property (see data/sample_loans.csv for the columns).
Output: the same rows with value, 80% range, traffic light, collateral, LTV check and flags.

Used by the app's "Batch and loan book" tab; can also be run directly:
    python batch.py data/sample_loans.csv out.csv
"""
import sys

import numpy as np
import pandas as pd

from engine import ValuationEngine, ltv_cap
from source2 import project_key

AREA_RATIO = {"carpet": 1.0, "built-up": 1.20, "super built-up": 1.35}
DATA_BASIS = AREA_RATIO["super built-up"]

COLUMNS = {
    "loan_id": "Your reference for the loan or application",
    "region": "Suburb, as in the app's list (for example Powai, Andheri West)",
    "project": "Building or project name (optional; leave blank for a new or unknown building)",
    "bhk": "Number of bedrooms",
    "area": "Area in square feet",
    "area_type": "Carpet, Built-up or Super built-up",
    "status": "Ready to move or Under Construction",
    "age": "New, Resale or Unknown",
    "loan_lakh": "Loan amount in lakh (optional)",
    "agreement_lakh": "Agreement value in lakh (optional)",
    "valuer_lakh": "Valuer's figure in lakh (optional)",
    "value_at_sanction_lakh": "For a loan book: the value used when the loan was sanctioned, in lakh (optional)",
}
REQUIRED = ["region", "bhk", "area"]


class ProjectMatcher:
    """Same rule as the app's search: exact name in that suburb, else the building in that suburb
    whose name contains every word typed (most listings first). Never a building in another suburb."""

    def __init__(self, comps):
        c = comps.assign(k=comps.project.map(project_key))
        self.exact = c.drop_duplicates(["k", "region"]).set_index(["k", "region"]).project.to_dict()
        self.counts = comps.groupby(["region", "project"]).size().rename("n").reset_index()

    def __call__(self, name, region):
        if not isinstance(name, str) or not name.strip():
            return ""
        hit = self.exact.get((project_key(name), region))
        if hit:
            return hit
        words = [w for w in name.lower().split() if len(w) > 1]
        cand = self.counts[(self.counts.region == region)
                           & self.counts.project.str.lower().map(lambda t: all(w in t for w in words))]
        return cand.sort_values("n", ascending=False).project.iloc[0] if len(cand) else ""


def _num(x):
    try:
        x = float(x)
        return x if x > 0 else None
    except (TypeError, ValueError):
        return None


def _text(x, default):
    return x.strip() if isinstance(x, str) and x.strip() else default


def value_batch(df: pd.DataFrame, eng: ValuationEngine = None, progress=None) -> pd.DataFrame:
    eng = eng or ValuationEngine()
    match = ProjectMatcher(eng.comps)
    known_regions = set(eng.comps.region.unique())
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing column(s): " + ", ".join(missing))
    out = []
    for i, r in enumerate(df.to_dict("records")):
        if progress:
            progress(i, len(df))
        row = {"loan_id": r.get("loan_id", i + 1), "region": r.get("region"), "project": r.get("project", "")}
        region = _text(r.get("region"), "")
        area, bhk = _num(r.get("area")), _num(r.get("bhk"))
        if region not in known_regions or not area or not bhk:
            row["problem"] = ("Suburb not in the data" if region not in known_regions
                              else "Area and BHK are needed")
            out.append(row)
            continue
        area_type = _text(r.get("area_type"), "Super built-up").lower()
        model_area = round(area / AREA_RATIO.get(area_type, DATA_BASIS) * DATA_BASIS, 1)
        proj = match(r.get("project"), region)
        v = eng.value(dict(region=region, project=proj, bhk=int(bhk), area=model_area, type="Apartment",
                           status=_text(r.get("status"), "Ready to move"), age=_text(r.get("age"), "Resale")))
        loan = _num(r.get("loan_lakh"))
        lend = eng.lending_view(v, loan * 1e5 if loan else None,
                                (_num(r.get("agreement_lakh")) or 0) * 1e5 or None,
                                (_num(r.get("valuer_lakh")) or 0) * 1e5 or None)
        row.update({
            "matched_building": proj or "(not in data: valued from suburb)",
            "value_lakh": round(v["value"] / 1e5, 1),
            "low_lakh": round(v["low"] / 1e5, 1), "high_lakh": round(v["high"] / 1e5, 1),
            "light": v["light"], "next_step": lend["route"].split(";")[0].rstrip("."),
            "collateral_lakh": round(lend["collateral"] / 1e5, 1),
            "max_loan_lakh": round(lend["max_loan"] / 1e5, 1),
        })
        flags = []
        if loan:
            ltv = loan * 1e5 / lend["collateral"]
            row["ltv_pct"] = round(ltv * 100)
            if ltv > ltv_cap(loan * 1e5):
                flags.append("LTV above RBI cap")
        valuer = _num(r.get("valuer_lakh"))
        if valuer and valuer * 1e5 > v["high"]:
            flags.append("Valuer figure above range")
        before = _num(r.get("value_at_sanction_lakh"))
        if before:
            change = v["value"] / (before * 1e5) - 1
            row["change_since_sanction_pct"] = round(change * 100, 1)
            if change <= -0.10:
                flags.append("Value down 10%+ since sanction")
        if v["warnings"]:
            flags.append("Unusual property")
        row["flags"] = "; ".join(flags)
        out.append(row)
    return pd.DataFrame(out)


def summary(res: pd.DataFrame) -> dict:
    ok = res[res["light"].notna()] if "light" in res.columns else res.iloc[0:0]
    lights = ok.light.value_counts().to_dict() if len(ok) else {}
    flags = ok["flags"].fillna("") if len(ok) else pd.Series(dtype=str)
    return {
        "rows": len(res), "valued": len(ok), "problems": len(res) - len(ok),
        "green": lights.get("GREEN", 0), "amber": lights.get("AMBER", 0), "red": lights.get("RED", 0),
        "ltv_breaches": int(flags.str.contains("LTV").sum()),
        "valuer_flags": int(flags.str.contains("Valuer").sum()),
        "value_falls": int(flags.str.contains("down 10%").sum()),
    }


if __name__ == "__main__":
    src, dst = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "batch_results.csv")
    res = value_batch(pd.read_csv(src))
    res.to_csv(dst, index=False)
    print(summary(res))
    print(f"Wrote {dst}")
