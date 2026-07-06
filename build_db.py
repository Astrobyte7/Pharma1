"""
build_db.py  —  PharmaScope data pipeline
------------------------------------------
Transforms the raw medicine.csv (~254k Indian pharmaceutical products) into a
fast, queryable SQLite database plus a precomputed statistics file used by the
dashboard.

What it does:
  1. Loads & cleans the CSV.
  2. Derives analytical fields:
       - price_per_unit    (price_inr / pack_size)   -> fair cross-pack comparison
       - composition_key   (sorted active-ingredient set) -> exact "same molecule" grouping
       - ingredient_count, strength normalisation
  3. Writes a `medicines` table with indexes on every filterable column.
  4. Builds an FTS5 full-text index over brand / ingredient / manufacturer.
  5. Precomputes dashboard aggregates into static/stats.json so the dashboard
     loads instantly without scanning 254k rows on every request.

Run once:   python build_db.py
"""

import ast
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict

import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_CANDIDATES = [
    os.path.join(HERE, "medicine.csv"),
    "/mnt/user-data/uploads/medicine.csv",
]
DB_PATH = os.path.join(HERE, "pharmascope.db")
STATS_PATH = os.path.join(HERE, "static", "stats.json")


def find_csv():
    for p in CSV_CANDIDATES:
        if os.path.exists(p):
            return p
    print("ERROR: medicine.csv not found. Place it next to build_db.py.")
    sys.exit(1)


def norm_strength(s):
    """Normalise a strength string so '5 mg', '5mg', '5MG' all match."""
    return re.sub(r"\s+", "", str(s or "").lower())


def parse_composition(raw):
    """Parse the stringified active_ingredients list into normalised keys + readable list.

    The composition key includes BOTH ingredient name AND strength, because a
    genuine substitutable equivalent must match strength as well as molecule
    (Amlodipine 5mg is NOT interchangeable with Amlodipine 2.5mg). We also keep a
    looser molecule-only key for the 'same molecule, other strengths' view.
    """
    try:
        items = ast.literal_eval(raw) if isinstance(raw, str) else []
        if not isinstance(items, list):
            return "", "", "[]"
        keyed = []        # name:strength  -> exact substitutable key
        mol_only = []     # name           -> molecule-family key
        clean = []
        for it in items:
            if isinstance(it, dict):
                nm = str(it.get("name", "")).strip()
                st = str(it.get("strength", "")).strip()
                if nm:
                    keyed.append(f"{nm.lower()}:{norm_strength(st)}")
                    mol_only.append(nm.lower())
                    clean.append({"name": nm, "strength": st})
        key = " + ".join(sorted(keyed))
        mkey = " + ".join(sorted(mol_only))
        return key, mkey, json.dumps(clean)
    except Exception:
        return "", "", "[]"


def main():
    csv_path = find_csv()
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"  {len(df):,} rows loaded.")

    # --- clean ---
    df["brand_name"] = df["brand_name"].fillna("Unknown").astype(str).str.strip()
    df["manufacturer"] = df["manufacturer"].fillna("Unknown").astype(str).str.strip()
    df["dosage_form"] = df["dosage_form"].fillna("other").astype(str).str.lower().str.strip()
    df["therapeutic_class"] = df["therapeutic_class"].fillna("other").astype(str).str.lower().str.strip()
    df["primary_ingredient"] = df["primary_ingredient"].fillna("Unknown").astype(str).str.strip()
    df["primary_strength"] = df["primary_strength"].fillna("").astype(str).str.strip()
    df["pack_unit"] = df["pack_unit"].fillna("").astype(str).str.strip()
    df["price_inr"] = pd.to_numeric(df["price_inr"], errors="coerce").fillna(0.0)
    df["pack_size"] = pd.to_numeric(df["pack_size"], errors="coerce")
    df["is_discontinued"] = df["is_discontinued"].astype(bool)

    # --- derive price_per_unit ---
    pps = df["price_inr"] / df["pack_size"]
    pps = pps.replace([np.inf, -np.inf], np.nan)
    df["price_per_unit"] = pps.round(4)

    # --- derive composition key + clean ingredient json ---
    print("Parsing active-ingredient compositions ...")
    keys = []
    mkeys = []
    cleans = []
    for raw in df["active_ingredients"].values:
        k, mk, c = parse_composition(raw)
        keys.append(k)
        mkeys.append(mk)
        cleans.append(c)
    df["composition_key"] = keys          # molecule + strength (substitutable)
    df["molecule_key"] = mkeys            # molecule family (any strength)
    df["composition_json"] = cleans
    # fall back to primary ingredient when parse failed
    mask = df["composition_key"].str.len() == 0
    df.loc[mask, "composition_key"] = (
        df.loc[mask, "primary_ingredient"].str.lower() + ":" +
        df.loc[mask, "primary_strength"].fillna("").map(norm_strength)
    )
    mmask = df["molecule_key"].str.len() == 0
    df.loc[mmask, "molecule_key"] = df.loc[mmask, "primary_ingredient"].str.lower()

    # count of equivalents per composition (number of brands sharing exact molecule set)
    comp_counts = df["composition_key"].value_counts()
    df["equivalent_count"] = df["composition_key"].map(comp_counts).astype(int)

    # --- write SQLite ---
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    print(f"Writing SQLite -> {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    cols = [
        "product_id", "brand_name", "manufacturer", "price_inr", "is_discontinued",
        "dosage_form", "pack_size", "pack_unit", "num_active_ingredients",
        "primary_ingredient", "primary_strength", "therapeutic_class",
        "packaging_raw", "price_per_unit", "composition_key", "molecule_key",
        "composition_json", "equivalent_count",
    ]
    out = df[cols].copy()
    out.to_sql("medicines", con, index=False, if_exists="replace", chunksize=20000)

    cur = con.cursor()
    print("Creating indexes ...")
    for c in ["price_inr", "is_discontinued", "dosage_form", "therapeutic_class",
              "manufacturer", "primary_ingredient", "composition_key", "molecule_key",
              "price_per_unit", "equivalent_count"]:
        cur.execute(f"CREATE INDEX idx_{c} ON medicines({c})")
    con.commit()

    print("Building FTS5 search index ...")
    cur.execute("""
        CREATE VIRTUAL TABLE med_fts USING fts5(
            brand_name, primary_ingredient, manufacturer, composition_key,
            content='medicines', content_rowid='rowid'
        )
    """)
    cur.execute("""
        INSERT INTO med_fts(rowid, brand_name, primary_ingredient, manufacturer, composition_key)
        SELECT rowid, brand_name, primary_ingredient, manufacturer, composition_key FROM medicines
    """)
    con.commit()

    # ---------------------------------------------------------------
    # Precompute dashboard statistics
    # ---------------------------------------------------------------
    print("Precomputing dashboard statistics ...")
    active = df[~df["is_discontinued"]]
    valid_price = df[df["price_inr"] > 0]

    def top(series, n):
        return [{"label": str(k), "value": int(v)} for k, v in series.value_counts().head(n).items()]

    # price histogram (log-ish buckets that match real pharma pricing)
    bins = [0, 10, 25, 50, 100, 200, 500, 1000, 5000, 1e9]
    labels = ["<10", "10-25", "25-50", "50-100", "100-200", "200-500", "500-1k", "1k-5k", "5k+"]
    pcat = pd.cut(valid_price["price_inr"], bins=bins, labels=labels, right=False)
    price_hist = [{"label": l, "value": int((pcat == l).sum())} for l in labels]

    # therapeutic class median price (only the named classes, skip 'other')
    tc_stats = []
    for cls in df["therapeutic_class"].value_counts().index:
        sub = valid_price[valid_price["therapeutic_class"] == cls]
        if len(sub) < 50 or cls == "other":
            continue
        tc_stats.append({
            "label": cls,
            "count": int(len(sub)),
            "median_price": round(float(sub["price_inr"].median()), 2),
            "mean_price": round(float(sub["price_inr"].mean()), 2),
        })
    tc_stats = sorted(tc_stats, key=lambda x: x["count"], reverse=True)

    # manufacturer leaderboard with median price
    mfr_stats = []
    for mfr in df["manufacturer"].value_counts().head(20).index:
        sub = valid_price[valid_price["manufacturer"] == mfr]
        mfr_stats.append({
            "label": mfr,
            "count": int((df["manufacturer"] == mfr).sum()),
            "median_price": round(float(sub["price_inr"].median()), 2) if len(sub) else 0,
        })

    stats = {
        "totals": {
            "medicines": int(len(df)),
            "active": int((~df["is_discontinued"]).sum()),
            "discontinued": int(df["is_discontinued"].sum()),
            "manufacturers": int(df["manufacturer"].nunique()),
            "ingredients": int(df["primary_ingredient"].nunique()),
            "brands": int(df["brand_name"].nunique()),
            "compositions": int(df["composition_key"].nunique()),
            "combination_drugs": int((df["num_active_ingredients"] >= 2).sum()),
        },
        "price": {
            "median": round(float(valid_price["price_inr"].median()), 2),
            "mean": round(float(valid_price["price_inr"].mean()), 2),
            "min": round(float(valid_price["price_inr"].min()), 2),
            "max": round(float(valid_price["price_inr"].max()), 2),
            "p25": round(float(valid_price["price_inr"].quantile(0.25)), 2),
            "p75": round(float(valid_price["price_inr"].quantile(0.75)), 2),
            "p95": round(float(valid_price["price_inr"].quantile(0.95)), 2),
        },
        "price_hist": price_hist,
        "dosage_forms": top(df["dosage_form"], 12),
        "therapeutic_classes": top(df["therapeutic_class"], 12),
        "tc_price": tc_stats,
        "top_ingredients": top(df["primary_ingredient"], 15),
        "top_manufacturers": mfr_stats,
        "pack_units": top(df["pack_unit"][df["pack_unit"] != ""], 8),
    }

    os.makedirs(os.path.dirname(STATS_PATH), exist_ok=True)
    with open(STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  stats -> {STATS_PATH}")

    # also persist distinct filter values for the UI dropdowns
    filters = {
        "dosage_forms": sorted(df["dosage_form"].unique().tolist()),
        "therapeutic_classes": sorted(df["therapeutic_class"].unique().tolist()),
        "top_manufacturers": df["manufacturer"].value_counts().head(60).index.tolist(),
    }
    with open(os.path.join(HERE, "static", "filters.json"), "w") as f:
        json.dump(filters, f)

    con.close()
    print("\nDone. Database + stats ready.")
    print(f"  DB:    {DB_PATH}")
    print(f"  Stats: {STATS_PATH}")


if __name__ == "__main__":
    main()
