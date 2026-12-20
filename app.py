"""PropVal AI: digital property valuation prototype (Streamlit app).

Run locally:  streamlit run app.py
"""
import datetime as dt

import pandas as pd
import streamlit as st

import importlib

import engine as _engine

# Streamlit Cloud reruns app.py after a git push but can keep the old engine module in memory;
# reloading it makes sure app.py and engine.py always come from the same version.
importlib.reload(_engine)
from engine import ROOT, ValuationEngine, inr, load_regions, market_check  # noqa: E402
import report as _report  # noqa: E402
import batch as _batch  # noqa: E402

importlib.reload(_report)
importlib.reload(_batch)

st.set_page_config(page_title="PropVal AI – Digital Property Valuation", page_icon=str(ROOT / "assets" / "icon.png"),
                   layout="wide")

LIGHT_STYLE = {
    "GREEN": ("#2E9B5A", "🟢 GREEN – high confidence"),
    "AMBER": ("#E39A2D", "🟠 AMBER – medium confidence"),
    "RED": ("#C8423B", "🔴 RED – low confidence"),
}


def artifacts_version():
    """Changes whenever the model files change, so a redeploy never keeps a stale model in memory."""
    files = sorted((ROOT / "artifacts").glob("*"))
    return tuple((f.name, f.stat().st_size, int(f.stat().st_mtime)) for f in files) + (
        (ROOT / "artifacts" / "meta.json").read_text().__hash__(),)


@st.cache_resource
def _load_engine(version):
    return ValuationEngine()


def get_engine():
    return _load_engine(artifacts_version())


@st.cache_data
def suburb_table():
    eng = get_engine()
    reg = load_regions()
    stats = eng.comps.groupby("region").agg(listings=("psf", "size"), median_rate=("psf", "median")).reset_index()
    return reg.merge(stats, on="region")


@st.cache_data
def project_index():
    idx = (get_engine().comps.groupby(["project", "region"]).size().rename("n").reset_index())
    idx["key"] = idx.project.str.lower()
    return idx


def search_projects(query, limit=10):
    """Find buildings by name. Returns (exact, similar): exact = names containing every word
    of the query; similar = names sharing some words, offered only as suggestions."""
    words = [w for w in query.lower().replace(",", " ").split() if len(w) > 1]
    idx = project_index().copy()
    if not words:
        return idx.iloc[0:0], idx.iloc[0:0]
    idx["score"] = sum(idx.key.str.contains(w, regex=False).astype(int) for w in words)
    exact = idx[idx.score == len(words)].sort_values("n", ascending=False).head(limit)
    similar = idx[(idx.score > 0) & (idx.score < len(words))].sort_values(["score", "n"], ascending=False)
    return exact, similar.head(limit)


# Typical Mumbai area ratios relative to carpet area (approximate; builder loading varies 20-40%).
AREA_RATIO = {"Carpet": 1.0, "Built-up": 1.20, "Super built-up": 1.35}


# Basis of the areas in the training listings. Checked in the data: new and resale listings in the same
# project and BHK quote almost identical areas (median ratio 1.02), and the median 1BHK is ~610 sq ft,
# well above typical Mumbai 1BHK carpet areas, so listings are treated as super built-up throughout.
DATA_AREA_BASIS = "Super built-up"


def to_model_area(area, area_type, status=None, age=None):
    """Convert the entered area to carpet, then to the basis the training listings used."""
    carpet = area / AREA_RATIO[area_type]
    return carpet, round(carpet * AREA_RATIO[DATA_AREA_BASIS], 1)


eng = get_engine()
meta = eng.meta
subs = suburb_table().sort_values("listings", ascending=False)

st.image(str(ROOT / "assets" / "logo.png"), width=360)
st.caption("AI-powered digital property valuation for home loans · Prototype for the Hero Housing Fintech "
           "Challenge, Problem Statement 1")

tab_value, tab_batch, tab_acc, tab_how = st.tabs(["Value a property", "Batch and loan book", "How accurate is it?",
                                                  "How it works"])

# ------------------------------------------------------------------ VALUE
with tab_value:
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Property details")
        NEW = "— New / not in list —"
        query = st.text_input("🔍 Search building anywhere in Mumbai (optional)",
                              placeholder="e.g. raheja vistas, lodha, hiranandani")
        picked = None
        if query.strip():
            exact, similar = search_projects(query)
            NONE = "— None of these: choose the suburb below —"
            if not exact.empty:
                hits = exact
                labels = [f"{r.project} — {r.region} ({r.n} listings)" for r in hits.itertuples()]
                choice = st.selectbox("Matching buildings", labels + [NONE])
            else:
                hits = similar
                st.warning(f"'{query.strip()}' is not in the data (it may be newer than the data). "
                           "Choose its real suburb below; the building will be valued as a new project.")
                labels = [f"{r.project} — {r.region} ({r.n} listings)" for r in hits.itertuples()]
                choice = st.selectbox("Similar names (only pick one if it is the same building)",
                                      [NONE] + labels) if labels else NONE
            if choice != NONE:
                picked = hits.iloc[labels.index(choice)]
        if picked is not None:
            region, project = picked.region, picked.project
            st.info(f"Using **{project}**, {region}")
        else:
            region = st.selectbox("Suburb", subs.region.tolist(), index=0)
            projects = (eng.comps[eng.comps.region == region].project.value_counts().index.tolist())
            project = st.selectbox("Building / project", [NEW] + projects,
                                   help="Pick the project if it appears. Other listings in the same project "
                                        "make the valuation much more confident.")
        c1, c2 = st.columns(2)
        bhk = c1.number_input("BHK", 1, 10, 2)
        area = c2.number_input("Area (sq ft)", 150, 10000, 650, step=10)
        area_type = st.radio("This area is", list(AREA_RATIO), horizontal=True,
                             help="Carpet area is what RERA and sale agreements use. Super built-up includes "
                                  "walls, lobbies and common areas (builder 'loading').")
        ptype = st.selectbox("Property type", ["Apartment", "Studio Apartment", "Villa", "Independent House",
                                               "Penthouse"])
        status = st.selectbox("Construction status", ["Ready to move", "Under Construction"])
        age = st.selectbox("New or resale", ["Resale", "New", "Unknown"])
        with st.expander("More details (optional, improve accuracy a little)"):
            NS = "Not sure"
            age_y = st.selectbox("Building age (years)", [NS] + list(range(0, 41)))
            baths = st.selectbox("Bathrooms", [NS] + list(range(1, 7)))
            furn = st.selectbox("Furnishing", [NS, "Unfurnished", "Semi-Furnished", "Furnished"])

        st.subheader("Loan details (optional)")
        loan_l = st.number_input("Loan requested (₹ lakh)", 0.0, 10000.0, 0.0, step=5.0)
        agree_l = st.number_input("Agreement / documented value (₹ lakh)", 0.0, 50000.0, 0.0, step=5.0)
        valuer_l = st.number_input("Valuer's reported value (₹ lakh)", 0.0, 50000.0, 0.0, step=5.0,
                                   help="Enter a valuer's figure to cross-check it against the AVM.")
        go = st.button("Value this property", type="primary", width="stretch")

    with right:
        if not go and "last" not in st.session_state:
            st.info("Enter the property details and press **Value this property**.")
            m = subs.copy()
            m["size"] = 200 + m.listings.clip(upper=3000) / 3
            m["color"] = m.median_rate.rank(pct=True).map(lambda r: [int(255 * r), int(80 + 100 * (1 - r)), 60, 160])
            st.caption("Suburbs in the data (bigger dot = more listings, redder = higher price per sq ft)")
            st.map(m, latitude="lat", longitude="lon", size="size", color="color", zoom=9)
        else:
            carpet, model_area = to_model_area(area, area_type, status, age)
            subject = dict(region=region, project="" if project == NEW else project, bhk=int(bhk),
                           area=float(model_area), type=ptype, status=status, age=age,
                           age_years=float("nan") if age_y == NS else float(age_y),
                           bathrooms=float("nan") if baths == NS else float(baths),
                           furnished=float("nan") if furn == NS else furn,
                           carpet=carpet, area_text=f"{area:,.0f} sq ft {area_type.lower()}")
            if go:
                st.session_state.last = subject
            subject = dict(st.session_state.last)
            carpet = subject.pop("carpet")
            area_text = subject.pop("area_text")
            v = eng.value(subject)
            lend = eng.lending_view(v, loan_l * 1e5 or None, agree_l * 1e5 or None, valuer_l * 1e5 or None)
            color, label = LIGHT_STYLE[v["light"]]

            st.markdown(
                f"""<div style="border-left:8px solid {color};padding:12px 18px;background:rgba(0,0,0,0.03);
                border-radius:6px">
                <div style="font-size:15px;color:#666">Estimated market value</div>
                <div style="font-size:38px;font-weight:700">{inr(v['value'])}</div>
                <div style="font-size:17px">80% range: <b>{inr(v['low'])} – {inr(v['high'])}</b>
                &nbsp;(±{v['half_width_pct']:.0f}%) · ₹{v['value'] / carpet:,.0f} per sq ft carpet</div>
                <div style="font-size:19px;margin-top:8px;color:{color};font-weight:700">{label}</div>
                <div style="font-size:15px">{lend['route']}</div></div>""", unsafe_allow_html=True)
            for w in v["warnings"]:
                st.warning(w)
            st.caption(f"📐 {area_text} → about {carpet:,.0f} sq ft carpet, "
                       f"{carpet * AREA_RATIO['Super built-up']:,.0f} sq ft super built-up (typical Mumbai ratios). "
                       f"Compared with listings on a {DATA_AREA_BASIS.lower()} basis.")
            st.caption(f"🔖 Model version {meta.get('model_version', '1.0')}, trained {meta.get('trained_on', '')}; valued {dt.datetime.now():%d %b %Y %H:%M}. Recorded on the downloadable report for audit.")
            st.caption("📈 " + meta.get("time_adjustment_note", "Prices are c.2022 listing prices."))
            kf = market_check(subject["region"])
            kf_text = ""
            if kf:
                kf_text = (f"Knight Frank India Real Estate report, January–June 2026: {kf['location']} averages "
                           f"₹{kf['psf_low']:,.0f}–{kf['psf_high']:,.0f} per sq ft ({kf['change_12m_pct']:+.0f}% in 12 months); "
                           f"this estimate ₹{v['value'] / subject['area']:,.0f} per sq ft super built-up. A sense check only.")
                st.info(f"**Market check** – Knight Frank India Real Estate report, January–June 2026: "
                        f"{kf['location']} averages ₹{kf['psf_low']:,.0f}–{kf['psf_high']:,.0f} per sq ft "
                        f"({kf['change_12m_pct']:+.0f}% in 12 months). This estimate: "
                        f"₹{v['value'] / subject['area']:,.0f} per sq ft super built-up. Knight Frank does not state "
                        "its area basis, and its averages for premium areas follow premium projects, so use this "
                        "as a sense check, not a second valuation.")
            acc = v["accuracy"]
            st.caption(f"In testing, {v['light']} valuations had a median error of {acc['median_abs_pct_error']}% "
                       f"and {acc['within_10pct']}% were within ±10% of the actual price.")

            st.subheader("Why this value?")
            st.write(f"Starting point: average rate across the region, ₹{v['baseline_psf']:,.0f} per sq ft. "
                     "Each factor below moves the price up or down:")
            eff = pd.DataFrame(v["effects"], columns=["Factor", "Effect on price (%)"])
            eff = eff[eff["Effect on price (%)"].abs() >= 0.5]
            import altair as alt
            eff["Direction"] = eff["Effect on price (%)"].map(lambda x: "Raises price" if x > 0 else "Lowers price")
            chart = alt.Chart(eff).mark_bar().encode(
                x=alt.X("Effect on price (%):Q"),
                y=alt.Y("Factor:N", sort=None, axis=alt.Axis(labelLimit=320, title=None)),
                color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises price", "Lowers price"],
                                                                 range=["#2E9B5A", "#C8423B"])),
                tooltip=["Factor", alt.Tooltip("Effect on price (%):Q", format="+.1f")],
            ).properties(height=45 * len(eff) + 30)
            st.altair_chart(chart, width="stretch")

            st.subheader("Comparable listings")
            comps = v["comps"][["project", "bhk", "area", "price_inr", "psf", "status", "age", "adjusted_value"]].copy()
            comps.columns = ["Project", "BHK", "Area (sq ft)", "Listed price (2022 level)", "₹ per sq ft (2022 level)", "Status",
                             "New/Resale", "Implied value for this flat (today)"]
            comps["Listed price (2022 level)"] = comps["Listed price (2022 level)"].map(inr)
            comps["Implied value for this flat (today)"] = comps["Implied value for this flat (today)"].map(inr)
            comps["₹ per sq ft (2022 level)"] = comps["₹ per sq ft (2022 level)"].map(lambda x: f"{x:,.0f}")
            st.dataframe(comps, hide_index=True, width="stretch")
            st.caption(f"{v['n_same_project']} listings found in the same project." if v["n_same_project"]
                       else "No listings from the same project; comparables are similar flats in the same suburb.")

            st.subheader("Lending decision support")
            c1, c2 = st.columns(2)
            c1.metric("Collateral value used", inr(lend["collateral"]), help="Lowest of the figures available")
            c2.metric("Maximum loan under RBI LTV caps", inr(lend["max_loan"]))
            st.write(f"Collateral basis: **{lend['basis']}** (the lowest of: "
                     + ", ".join(f"{k} {inr(x)}" for k, x in lend["candidates"].items()) + ")")
            for n in lend["regulatory"] + lend["notes"]:
                st.write("• " + n)

            # Downloadable PDF report
            prop = dict(project=subject["project"], region=subject["region"], bhk=subject["bhk"],
                        type=subject["type"], status=subject["status"], age=subject["age"],
                        area_text=area_text, carpet=carpet, market_check=kf_text)
            pdf, ref = _report.build_pdf(v, lend, prop, comps, meta)
            st.download_button("⬇ Download valuation report (PDF)", pdf, file_name=f"PropVal_{ref}.pdf",
                               mime="application/pdf", type="primary")


# ------------------------------------------------------------------ BATCH
with tab_batch:
    st.subheader("Value many loans at once")
    st.write("Upload a CSV of new applications, or a lender's whole loan book. PropVal AI values every property, "
             "routes each one by its traffic light, checks the RBI loan-to-value cap, flags valuer figures above the "
             "range, and, for a loan book, flags homes whose value has fallen 10% or more since the loan was sanctioned.")
    sample = (ROOT / "data" / "sample_loans.csv").read_bytes()
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download the CSV template (12 sample loans)", sample, file_name="propval_sample_loans.csv",
                       mime="text/csv")
    with c2.expander("Columns in the file"):
        st.table(pd.DataFrame(_batch.COLUMNS.items(), columns=["Column", "What to put"]))
    up = st.file_uploader("Upload your CSV", type="csv")
    use_sample = st.button("Or run the 12 sample loans", width="content")
    st.caption("Sample: real buildings from our 99acres test; the loan amounts, valuer figures and sanction values are "
               "made up to show each check.")
    if up is not None or use_sample or "batch_result" in st.session_state:
        if up is not None or use_sample:
            src = pd.read_csv(up) if up is not None else pd.read_csv(ROOT / "data" / "sample_loans.csv")
            bar = st.progress(0.0, text="Valuing…")
            try:
                res = _batch.value_batch(src, eng, progress=lambda i, n: bar.progress(i / n, text=f"Valuing {i + 1} of {n}…"))
                st.session_state.batch_result = res
            except ValueError as e:
                st.error(str(e))
            bar.empty()
        res = st.session_state.get("batch_result")
        if res is not None:
            s = _batch.summary(res)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Properties valued", f"{s['valued']} of {s['rows']}")
            m2.metric("🟢 No site visit", s["green"])
            m3.metric("🟠 One site visit", s["amber"])
            m4.metric("🔴 Full valuation", s["red"])
            m5, m6, m7 = st.columns(3)
            m5.metric("Loans above the RBI LTV cap", s["ltv_breaches"])
            m6.metric("Valuer figures above range", s["valuer_flags"])
            m7.metric("Values down 10%+ since sanction", s["value_falls"])
            show = res.rename(columns={
                "loan_id": "Loan", "region": "Suburb", "matched_building": "Building used", "value_lakh": "Value (₹ L)",
                "low_lakh": "Low (₹ L)", "high_lakh": "High (₹ L)", "light": "Light", "next_step": "Next step",
                "collateral_lakh": "Collateral (₹ L)", "max_loan_lakh": "Max loan (₹ L)", "ltv_pct": "LTV %",
                "change_since_sanction_pct": "Change since sanction %", "flags": "Flags", "problem": "Problem"})
            show = show.drop(columns=["project"], errors="ignore")
            first = [c for c in ["Loan", "Suburb", "Building used", "Value (₹ L)", "Light", "Flags", "Next step"] if c in show]
            show = show[first + [c for c in show.columns if c not in first]]
            st.dataframe(show, hide_index=True, width="stretch",
                         column_config={"Flags": st.column_config.TextColumn(width="large"),
                                        "Building used": st.column_config.TextColumn(width="medium")})
            st.download_button("⬇ Download results (CSV)", res.to_csv(index=False).encode(),
                               file_name=f"propval_batch_{dt.date.today():%Y%m%d}.csv", mime="text/csv", type="primary")
            st.caption(f"Model version {meta.get('model_version', '')}, valued {dt.datetime.now():%d %b %Y %H:%M}. "
                       "Run the same file every quarter to revalue the loan book.")

# ------------------------------------------------------------------ ACCURACY
with tab_acc:
    st.markdown((ROOT / "reports" / "accuracy.md").read_text())
    for extra in ["external_test.md", "validation_99acres.md", "growth.md"]:
        p = ROOT / "reports" / extra
        if p.exists():
            st.divider()
            st.markdown(p.read_text())

# ------------------------------------------------------------------ HOW
with tab_how:
    st.markdown(f"""
### How PropVal AI values a property
1. **Data**: {meta['n_listings']:,} cleaned listings across {meta['n_regions']} suburbs and {meta['n_projects']:,}
   projects in the Mumbai Metropolitan Region, merged from two public Kaggle datasets. {meta.get('share_precise_location', 0):.0f}% of
   listings have the building's own map position (the rest use the suburb centre). Plus distances to the main job hubs
   (Nariman Point, BKC, Powai, Vashi) and to the nearest of 112 suburban railway stations (DataMeet open data).
2. **ML model**: a gradient-boosting model (LightGBM) predicts the price per sq ft from location, size, layout,
   type, construction status, new/resale and, when known, building age, bathrooms and furnishing.
3. **Comparables**: if the same project has other listings, their prices are blended in
   ({meta['blend_weight']:.0%} weight), the way a valuer uses recent sales in the same building.
4. **Confidence range**: a second model predicts how uncertain each valuation is, and *conformal prediction*
   calibrates the range so that an 80% range really contains the true price about 80% of the time.
5. **Traffic light**: range within ±{meta['green_max_halfwidth']:.0%} → GREEN (desktop valuation, no site visit);
   within ±{meta['amber_max_halfwidth']:.0%} → AMBER (one site visit); wider → RED (full physical valuation).
   These limits are policy settings a lender's board would choose.
6. **Lending**: collateral value = the lowest of the AVM lower bound, agreement value and valuer figure. The maximum
   loan follows RBI loan-to-value caps (90% up to ₹30 L, 80% up to ₹75 L, 75% above). Valuer figures outside the AVM
   range are flagged. RBI rules on how many valuation reports are needed (≥ ₹50 L: two) are shown for every loan.
7. **Batch and loan book**: the same engine values a whole CSV of applications or existing loans in one go, and
   flags LTV breaches, high valuer figures and homes whose value has fallen since sanction.

**Price update**: {meta.get('time_adjustment_note', '')}. Source: RBI press release, 29 May 2026. The suburb trend
comes from {sum(meta.get('region_growth_pairs', {}).values()):,} repeat listings (the same building and BHK in both
datasets), a simple repeat-sales index; see the accuracy tab.

**Market check**: for 20 locations the app also shows the January–June 2026 price range from Knight Frank's
India Real Estate report, as an independent sense check.

**Limitations**: listing (asking) prices from about 2022–2024, updated with the all-India index and each suburb's
trend from repeat listings (registered sale prices would measure trends more precisely), not registered sale prices;
Mumbai region only. The production roadmap replaces listings with registered transaction data (IGR) and the
lender's own valuation reports, adds satellite and infrastructure features, and extends city by city.
""")
