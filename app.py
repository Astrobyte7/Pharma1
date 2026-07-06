"""
PharmaScope  —  Flask backend
==============================
A scientific exploration tool over ~254,000 Indian pharmaceutical products.

Endpoints
---------
GET  /                          Dashboard (single page app).
GET  /api/stats                 Precomputed market statistics for the dashboard.
GET  /api/filters               Distinct values for filter dropdowns.
GET  /api/autocomplete?q=       Type-ahead suggestions (brand / ingredient / mfr).
GET  /api/search?...            Paginated, filtered, sorted result set.
GET  /api/medicine/<id>         Full record for one medicine + its equivalents.
GET  /api/ingredient/<name>     Price analytics for one active ingredient.

The heavy lifting (cleaning, composition keys, indexes, FTS, aggregates) is done
once in build_db.py. This server only runs fast indexed reads.
"""

import json
import os
import re
import sqlite3

from flask import Flask, jsonify, render_template, request, abort

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "pharmascope.db")

app = Flask(__name__)


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def row_to_dict(r):
    d = dict(r)
    # parse composition json into a list for the client
    if "composition_json" in d and d["composition_json"]:
        try:
            d["composition"] = json.loads(d["composition_json"])
        except Exception:
            d["composition"] = []
        d.pop("composition_json", None)
    return d


# ---- FTS query sanitiser: turn user text into a safe prefix MATCH ----
_TOKEN = re.compile(r"[A-Za-z0-9]+")


def fts_query(q):
    tokens = _TOKEN.findall(q.lower())
    if not tokens:
        return None
    # prefix-match each token so "amox" finds "amoxycillin"
    return " ".join(f'{t}*' for t in tokens)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def api_stats():
    with open(os.path.join(HERE, "static", "stats.json")) as f:
        return app.response_class(f.read(), mimetype="application/json")


@app.route("/api/filters")
def api_filters():
    with open(os.path.join(HERE, "static", "filters.json")) as f:
        return app.response_class(f.read(), mimetype="application/json")


@app.route("/api/autocomplete")
def api_autocomplete():
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify([])
    fq = fts_query(q)
    if not fq:
        return jsonify([])
    con = db()
    cur = con.cursor()
    rows = cur.execute(
        """
        SELECT m.brand_name, m.primary_ingredient, m.dosage_form, m.price_inr, m.product_id
        FROM med_fts f JOIN medicines m ON m.rowid = f.rowid
        WHERE med_fts MATCH ?
        ORDER BY rank LIMIT 8
        """,
        (fq,),
    ).fetchall()
    con.close()
    out = [
        {
            "product_id": r["product_id"],
            "brand_name": r["brand_name"],
            "primary_ingredient": r["primary_ingredient"],
            "dosage_form": r["dosage_form"],
            "price_inr": r["price_inr"],
        }
        for r in rows
    ]
    return jsonify(out)


@app.route("/api/search")
def api_search():
    args = request.args
    q = (args.get("q") or "").strip()
    tclass = args.get("therapeutic_class") or ""
    form = args.get("dosage_form") or ""
    mfr = args.get("manufacturer") or ""
    min_price = args.get("min_price", type=float)
    max_price = args.get("max_price", type=float)
    disc = args.get("discontinued") or "all"          # all | active | discontinued
    combo = args.get("combination") or "all"          # all | single | combination
    sort = args.get("sort") or "relevance"
    page = max(1, args.get("page", default=1, type=int))
    per_page = min(60, max(5, args.get("per_page", default=20, type=int)))

    where = []
    params = []
    joins = ""

    if q:
        fq = fts_query(q)
        if fq:
            joins = "JOIN med_fts f ON m.rowid = f.rowid"
            where.append("med_fts MATCH ?")
            params.append(fq)

    if tclass:
        where.append("m.therapeutic_class = ?")
        params.append(tclass)
    if form:
        where.append("m.dosage_form = ?")
        params.append(form)
    if mfr:
        where.append("m.manufacturer = ?")
        params.append(mfr)
    if min_price is not None:
        where.append("m.price_inr >= ?")
        params.append(min_price)
    if max_price is not None:
        where.append("m.price_inr <= ?")
        params.append(max_price)
    if disc == "active":
        where.append("m.is_discontinued = 0")
    elif disc == "discontinued":
        where.append("m.is_discontinued = 1")
    if combo == "single":
        where.append("m.num_active_ingredients = 1")
    elif combo == "combination":
        where.append("m.num_active_ingredients >= 2")

    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    order = {
        "price_asc": "m.price_inr ASC",
        "price_desc": "m.price_inr DESC",
        "ppu_asc": "m.price_per_unit ASC",
        "name": "m.brand_name ASC",
        "equivalents": "m.equivalent_count DESC",
        "relevance": ("rank" if q else "m.brand_name ASC"),
    }.get(sort, "m.brand_name ASC")
    # price_per_unit nulls last
    if sort == "ppu_asc":
        order = "m.price_per_unit IS NULL, m.price_per_unit ASC"

    con = db()
    cur = con.cursor()

    total = cur.execute(
        f"SELECT COUNT(*) FROM medicines m {joins} {where_sql}", params
    ).fetchone()[0]

    offset = (page - 1) * per_page
    rows = cur.execute(
        f"""
        SELECT m.product_id, m.brand_name, m.manufacturer, m.price_inr, m.is_discontinued,
               m.dosage_form, m.pack_size, m.pack_unit, m.num_active_ingredients,
               m.primary_ingredient, m.primary_strength, m.therapeutic_class,
               m.price_per_unit, m.equivalent_count
        FROM medicines m {joins} {where_sql}
        ORDER BY {order}
        LIMIT ? OFFSET ?
        """,
        params + [per_page, offset],
    ).fetchall()
    con.close()

    return jsonify(
        {
            "total": total,
            "page": page,
            "per_page": per_page,
            "pages": (total + per_page - 1) // per_page,
            "results": [dict(r) for r in rows],
        }
    )


@app.route("/api/medicine/<int:pid>")
def api_medicine(pid):
    con = db()
    cur = con.cursor()
    r = cur.execute(
        """SELECT product_id, brand_name, manufacturer, price_inr, is_discontinued,
                  dosage_form, pack_size, pack_unit, num_active_ingredients,
                  primary_ingredient, primary_strength, therapeutic_class,
                  packaging_raw, price_per_unit, composition_key, molecule_key,
                  composition_json, equivalent_count
           FROM medicines WHERE product_id = ?""",
        (pid,),
    ).fetchone()
    if not r:
        con.close()
        abort(404)
    med = row_to_dict(r)
    ck = med["composition_key"]
    this_form = med["dosage_form"]

    # Equivalents: identical composition. Prefer the same dosage form for a
    # fair price-per-unit comparison, then list other forms separately.
    same_form = cur.execute(
        """SELECT product_id, brand_name, manufacturer, price_inr, pack_size, pack_unit,
                  dosage_form, price_per_unit, is_discontinued, primary_strength
           FROM medicines
           WHERE composition_key = ? AND dosage_form = ? AND product_id != ?
           ORDER BY (price_per_unit IS NULL), price_per_unit ASC
           LIMIT 50""",
        (ck, this_form, pid),
    ).fetchall()

    other_form = cur.execute(
        """SELECT product_id, brand_name, manufacturer, price_inr, pack_size, pack_unit,
                  dosage_form, price_per_unit, is_discontinued, primary_strength
           FROM medicines
           WHERE composition_key = ? AND dosage_form != ? AND product_id != ?
           ORDER BY (price_per_unit IS NULL), price_per_unit ASC
           LIMIT 30""",
        (ck, this_form, pid),
    ).fetchall()

    # savings vs the reference drug, same form only (apples-to-apples)
    cheapest = None
    eq = [dict(x) for x in same_form]
    valid = [x for x in eq if x["price_per_unit"] is not None]
    if med["price_per_unit"] and valid:
        cheapest = min(valid, key=lambda x: x["price_per_unit"])
        if cheapest["price_per_unit"] >= med["price_per_unit"]:
            cheapest = None

    savings = None
    if cheapest:
        diff = med["price_per_unit"] - cheapest["price_per_unit"]
        pct = (diff / med["price_per_unit"]) * 100 if med["price_per_unit"] else 0
        savings = {
            "cheapest": cheapest,
            "per_unit_diff": round(diff, 4),
            "percent": round(pct, 1),
        }

    # Same molecule family, DIFFERENT strength/composition. These are NOT
    # substitutes — they are other dosage options of the same molecule(s) and
    # are surfaced separately so a clinician/pharmacist can see the full range.
    mk = med["molecule_key"]
    other_strengths = cur.execute(
        """SELECT composition_key,
                  COUNT(*)                         AS n_brands,
                  MIN(price_per_unit)              AS min_ppu,
                  MIN(primary_strength)            AS strength_label
           FROM medicines
           WHERE molecule_key = ? AND composition_key != ?
           GROUP BY composition_key
           ORDER BY n_brands DESC
           LIMIT 12""",
        (mk, ck),
    ).fetchall()

    con.close()
    med.pop("composition_key", None)
    med.pop("molecule_key", None)
    return jsonify(
        {
            "medicine": med,
            "equivalents_same_form": eq,
            "equivalents_other_form": [dict(x) for x in other_form],
            "other_strengths": [dict(x) for x in other_strengths],
            "savings": savings,
        }
    )


@app.route("/api/ingredient/<path:name>")
def api_ingredient(name):
    con = db()
    cur = con.cursor()
    rows = cur.execute(
        """SELECT price_inr, dosage_form, manufacturer, brand_name, product_id, price_per_unit
           FROM medicines
           WHERE primary_ingredient = ? AND price_inr > 0
           ORDER BY price_inr ASC""",
        (name,),
    ).fetchall()
    con.close()
    if not rows:
        abort(404)
    prices = [r["price_inr"] for r in rows]
    n = len(prices)
    mn, mx = prices[0], prices[-1]
    median = prices[n // 2]
    mean = sum(prices) / n
    forms = {}
    for r in rows:
        forms[r["dosage_form"]] = forms.get(r["dosage_form"], 0) + 1
    return jsonify(
        {
            "ingredient": name,
            "count": n,
            "min": round(mn, 2),
            "max": round(mx, 2),
            "median": round(median, 2),
            "mean": round(mean, 2),
            "spread": round(mx - mn, 2),
            "cheapest": dict(rows[0]),
            "priciest": dict(rows[-1]),
            "forms": [{"label": k, "value": v} for k, v in sorted(forms.items(), key=lambda x: -x[1])],
        }
    )


if __name__ == "__main__":
    if not os.path.exists(DB_PATH):
        print("Database not found. Run:  python build_db.py")
        raise SystemExit(1)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
