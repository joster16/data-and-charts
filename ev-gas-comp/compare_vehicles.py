#!/usr/bin/env python3
"""
Multi-vehicle cost-of-ownership comparison (any mix of EVs and gas cars).

Same cost model as ev_vs_gas.py, generalized to N vehicles. Produces:
  <out>/report.html       self-contained report (charts embedded)
  <out>/*.png             the individual charts
  <out>/yearly_model.csv  year-by-year numbers per vehicle (long format)

Usage
  python compare_vehicles.py                               # uses vehicles.toml next to this script
  python compare_vehicles.py --config my.toml --out reports/run1
  python compare_vehicles.py --years 7 --miles 15000 --today-dollars

Requires: matplotlib. Python 3.11+ (tomllib).
"""
import argparse
import base64
import csv
import datetime as dt
import html
import math
import os
import re
import sys
import tomllib
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
SHARED_DEFAULTS = dict(annual_miles=12000, ownership_years=10, horizon_years=20, general_inflation=0.03,
                       electricity_escalation=0.03, gas_escalation=0.025, today_dollars=False,
                       road_trip_miles=500)
VEHICLE_DEFAULTS = dict(sales_tax=0.0, incentives=0, down_payment=0, apr=0.0, loan_years=0, depreciation=0.12,
                        maintenance=0, insurance=0, registration=0, upgrades=0, repair_cost=0, repair_year=0)
TYPE_DEFAULTS = {
    "ev": dict(home_price_kwh=0.18, public_price_kwh=0.40, public_share=0.15, charge_efficiency=0.90,
               home_charger_kw=9.6, dc_avg_kw=100, refuel_at=0.10, fill_to=0.80, stop_overhead_min=5,
               cold_range_loss=0.25, battery_fade=0.015, charger_install=0),
    "gas": dict(fuel_prices={"regular": 4.00}, fuel="regular", refuel_at=0.125, fill_to=1.0,
                fill_time_min=7, cold_range_loss=0.10),
}
REQUIRED = {"ev": ("name", "price", "kwh_per_100mi", "battery_kwh"),
            "gas": ("name", "price", "mpg", "tank_gal")}


def load_config(path):
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    shared = {**SHARED_DEFAULTS, **raw.get("shared", {})}
    vehicles = []
    for i, v in enumerate(raw.get("vehicles", [])):
        t = str(v.get("type", "")).lower()
        if t not in TYPE_DEFAULTS:
            sys.exit(f"vehicle #{i + 1} ({v.get('name', '?')}): type must be 'ev' or 'gas'")
        m = {**VEHICLE_DEFAULTS, **raw.get("defaults", {}), **TYPE_DEFAULTS[t], **raw.get(t, {}), **v, "type": t}
        missing = [k for k in REQUIRED[t] if k not in m]
        if missing:
            sys.exit(f"vehicle '{m.get('name', i + 1)}' is missing: {', '.join(missing)}")
        if t == "gas" and "gas_price" not in v:
            try:
                m["gas_price"] = m["fuel_prices"][m["fuel"]]
            except KeyError:
                sys.exit(f"vehicle '{m['name']}': fuel '{m['fuel']}' not in [gas].fuel_prices")
        vehicles.append(m)
    if len(vehicles) < 2:
        sys.exit("config needs at least two [[vehicles]]")
    names = [v["name"] for v in vehicles]
    if len(set(names)) != len(names):
        sys.exit("vehicle names must be unique")
    return shared, vehicles


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
CATS = [("purchase", "Purchase & loan"), ("energy", "Energy"), ("maintenance", "Maintenance"),
        ("insurance", "Insurance"), ("registration", "Registration"), ("upgrades", "Upgrades"),
        ("repair", "Major repair")]


def monthly_rate_payment(apr, years, principal):
    n, r = years * 12, apr / 12
    return principal / n if r == 0 else principal * r / (1 - (1 + r) ** -n)


def loan_balance(apr, years, principal, t):
    """Balance owed after t whole years."""
    if years <= 0 or principal <= 0 or t >= years:
        return 0.0
    n, r, k = years * 12, apr / 12, t * 12
    if r == 0:
        return principal * (1 - k / n)
    m = monthly_rate_payment(apr, years, principal)
    return principal * (1 + r) ** k - m * ((1 + r) ** k - 1) / r


def energy_cost_per_mile(v):
    if v["type"] == "ev":
        blended = v["home_price_kwh"] * (1 - v["public_share"]) + v["public_price_kwh"] * v["public_share"]
        return v["kwh_per_100mi"] / 100 * blended
    return v["gas_price"] / v["mpg"]


def vehicle_model(v, s):
    H = int(s["horizon_years"])
    g_inf = s["general_inflation"]
    esc = s["electricity_escalation"] if v["type"] == "ev" else s["gas_escalation"]
    real = bool(s["today_dollars"])
    charger = v.get("charger_install", 0) if v["type"] == "ev" else 0
    gross = v["price"] * (1 + v["sales_tax"]) - v["incentives"]
    cash = v["loan_years"] <= 0
    financed = 0.0 if cash else max(0.0, gross - v["down_payment"])
    upfront = (gross if cash else min(v["down_payment"], gross)) + charger
    pay = 0.0 if financed <= 0 else monthly_rate_payment(v["apr"], v["loan_years"], financed) * 12
    cpm1 = energy_cost_per_mile(v)

    rows, cum = [], 0.0
    for y in range(H + 1):
        flow_def = (1 + g_inf) ** max(y - 1, 0) if real else 1.0
        val_def = (1 + g_inf) ** y if real else 1.0
        if y == 0:
            parts = {k: 0.0 for k, _ in CATS}
            parts["purchase"] = upfront
        else:
            gi = (1 + g_inf) ** (y - 1)
            parts = dict(
                purchase=(pay if y <= v["loan_years"] else 0) / flow_def,
                energy=s["annual_miles"] * cpm1 * (1 + esc) ** (y - 1) / flow_def,
                maintenance=v["maintenance"] * gi / flow_def,
                insurance=v["insurance"] * gi / flow_def,
                registration=v["registration"] * gi / flow_def,
                upgrades=v["upgrades"] * gi / flow_def,
                repair=(v["repair_cost"] * gi if y == v["repair_year"] else 0) / flow_def,
            )
        total = sum(parts.values())
        cum += total
        resale = v["price"] * (1 - v["depreciation"]) ** y / val_def
        owed = (financed if y == 0 else loan_balance(v["apr"], v["loan_years"], financed, y)) / val_def
        net = cum - resale + owed
        miles = y * s["annual_miles"]
        rows.append(dict(year=y, **parts, annual_total=total, cumulative=cum, resale=resale, loan_owed=owed,
                         net_cost=net, cost_per_mile=(net / miles if miles else None)))
    return dict(rows=rows, annual_payment=pay, financed=financed, upfront=upfront, cpm1=cpm1)


def range_metrics(v, s):
    N, miles, trip = s["ownership_years"], s["annual_miles"], s["road_trip_miles"]
    if v["type"] == "ev":
        wall = v["kwh_per_100mi"] / 100
        rng = v["battery_kwh"] / (wall * v["charge_efficiency"])
        leg = rng * (v["fill_to"] - v["refuel_at"])
        stop = v["battery_kwh"] * (v["fill_to"] - v["refuel_at"]) / v["dc_avg_kw"] * 60 + v["stop_overhead_min"]
        stops_yr = miles * v["public_share"] / leg
        first = min(trip, rng * (1 - v["refuel_at"]))
        trip_cost = first * wall * v["home_price_kwh"] + (trip - first) * wall * v["public_price_kwh"]
        extra = dict(fill_cost=v["battery_kwh"] / v["charge_efficiency"] * v["home_price_kwh"],
                     home_full_hrs=v["battery_kwh"] / v["charge_efficiency"] / v["home_charger_kw"],
                     home_daily_hrs=miles * (1 - v["public_share"]) / 365 * wall / v["home_charger_kw"],
                     end_range=rng * (1 - v["battery_fade"]) ** N)
    else:
        rng = v["tank_gal"] * v["mpg"]
        leg = rng * (v["fill_to"] - v["refuel_at"])
        stop = v["fill_time_min"]
        stops_yr = miles / leg
        first = min(trip, rng * (1 - v["refuel_at"]))
        trip_cost = trip / v["mpg"] * v["gas_price"]
        extra = dict(fill_cost=v["tank_gal"] * v["gas_price"], home_full_hrs=None, home_daily_hrs=None,
                     end_range=rng)
    trip_stops = max(0, math.ceil((trip - first) / leg - 1e-9))
    return dict(range=rng, cold=rng * (1 - v["cold_range_loss"]), stop_min=stop, stops_yr=stops_yr,
                hrs_yr=stops_yr * stop / 60, trip_stops=trip_stops, trip_min=trip_stops * stop,
                trip_cost=trip_cost, **extra)


def crossings(a, b, key):
    """Points where series a and b swap order. Returns [(fractional_year, value, name_now_cheaper)]."""
    ra, rb = a["model"]["rows"], b["model"]["rows"]
    d = [x[key] - y[key] for x, y in zip(ra, rb)]
    out = []
    for y in range(1, len(d)):
        d0, d1 = d[y - 1], d[y]
        if (d0 > 0 and d1 <= 0) or (d0 < 0 and d1 >= 0):
            if d1 == 0 and y + 1 < len(d) and (d[y + 1] > 0) == (d0 > 0):
                continue  # touched, didn't cross
            t = (y - 1) + d0 / (d0 - d1)
            f = t - (y - 1)
            val = ra[y - 1][key] + f * (ra[y][key] - ra[y - 1][key])
            out.append((t, val, a["name"] if d1 <= 0 else b["name"]))
    return out


def net_at(v, s, N):
    return vehicle_model(v, s)["rows"][N]["net_cost"]


def breakeven_gas_price(ev, gas, s, N, lo=0.25, hi=20.0):
    """Today's $/gal for the gas car at which its net cost at year N equals the EV's."""
    target = net_at(ev, s, N)
    f = lambda p: net_at({**gas, "gas_price": p}, s, N) - target
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def run(s, vehicles):
    N = int(s["ownership_years"])
    res = [dict(name=v["name"], type=v["type"], cfg=v, model=vehicle_model(v, s), rng=range_metrics(v, s))
           for v in vehicles]
    pairs = []
    for a, b in combinations(res, 2):
        da = a["model"]["rows"][N]["net_cost"] - b["model"]["rows"][N]["net_cost"]
        be = None
        if a["type"] != b["type"]:
            ev, gas = (a, b) if a["type"] == "ev" else (b, a)
            be = breakeven_gas_price(ev["cfg"], gas["cfg"], s, N)
        pairs.append(dict(a=a, b=b, diff_N=da, net_x=crossings(a, b, "net_cost"),
                          cash_x=crossings(a, b, "cumulative"), be_gas=be))
    return dict(N=N, H=int(s["horizon_years"]), vehicles=res, pairs=pairs)


def ahead_from(pair, who):
    """Year from which `who` is cheaper (net) and stays so through the horizon, or None."""
    a, b = pair["a"], pair["b"]
    sign = 1 if who == a["name"] else -1
    d = [sign * (x["net_cost"] - y["net_cost"]) for x, y in zip(a["model"]["rows"], b["model"]["rows"])]
    if d[-1] >= 0:
        return None
    return pair["net_x"][-1][0] if pair["net_x"] else 0.0


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 110,
})
usd = FuncFormatter(lambda x, _: f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}")
usdk = FuncFormatter(lambda x, _: f"-${abs(x)/1000:,.0f}k" if x < 0 else f"${x/1000:,.0f}k")
usd2 = FuncFormatter(lambda x, _: f"${x:,.2f}")


def style_of(i, v):
    return dict(color=PALETTE[i % len(PALETTE)], ls="-" if v["type"] == "ev" else (0, (5, 2)))


def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def end_labels(ax, items, x):
    """Direct labels at the right edge, nudged apart so they don't collide. items: [(y, text, color)]."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.045
    items = sorted(items, key=lambda t: t[0])
    placed = []
    for y, txt, col in items:
        y2 = max(y, placed[-1] + gap) if placed else y
        placed.append(y2)
        ax.annotate(txt, xy=(x, y), xytext=(x + 0.3, y2), fontsize=8, color=INK, va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=col, lw=1) if abs(y2 - y) > gap * 0.3 else None)


def line_chart(res, key, title, ylabel, outdir, fname, mark=True, fmt=usdk):
    H, N = res["H"], res["N"]
    yrs = list(range(H + 1))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, v in enumerate(res["vehicles"]):
        ys = [r[key] for r in v["model"]["rows"]]
        ax.plot(yrs, ys, lw=2, label=f"{v['name']} ({v['type'].upper()})", **style_of(i, v))
    ax.axvline(N, color=INK2, lw=1, ls=":")
    ax.set_xlim(0, H); ax.set_xticks(range(0, H + 1, 2))
    lo, hi = ax.get_ylim()
    ax.text(N + 0.15, lo + 0.03 * (hi - lo), f"ownership\nperiod ({N} yr)", color=INK2, fontsize=8)
    if mark:
        xk = "net_x" if key == "net_cost" else "cash_x"
        pts = [(t, val) for p in res["pairs"] for t, val, _ in p[xk] if t >= 1]  # sub-year-1 swaps are just down-payment noise
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, facecolor="white", edgecolor=INK,
                       linewidth=1.4, zorder=6, label="Crossover")
    end_labels(ax, [(v["model"]["rows"][H][key], v["name"], style_of(i, v)["color"])
                    for i, v in enumerate(res["vehicles"])], H)
    ax.set_title(title); ax.set_xlabel("Year"); ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(fmt)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    return _save(fig, outdir, fname)


def chart_gap(res, outdir, unit):
    """Net cost relative to the vehicle that's cheapest at the ownership year. Zero-line crossings = crossovers."""
    H, N = res["H"], res["N"]
    vs = res["vehicles"]
    base = min(vs, key=lambda v: v["model"]["rows"][N]["net_cost"])
    yrs = list(range(H + 1))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, v in enumerate(vs):
        ys = [r["net_cost"] - b["net_cost"] for r, b in zip(v["model"]["rows"], base["model"]["rows"])]
        ax.plot(yrs, ys, lw=2.4 if v is base else 2, label=v["name"], **style_of(i, v))
    ax.axhline(0, color=INK, lw=1)
    ax.axvline(N, color=INK2, lw=1, ls=":")
    ax.set_xlim(0, H); ax.set_xticks(range(0, H + 1, 2))
    end_labels(ax, [(v["model"]["rows"][H]["net_cost"] - base["model"]["rows"][H]["net_cost"], v["name"],
                     style_of(i, v)["color"]) for i, v in enumerate(vs)], H)
    ax.set_title(f"How far each vehicle is behind {base['name']} ({unit})")
    ax.set_xlabel("Year"); ax.set_ylabel(f"Net cost − {base['name']}")
    ax.yaxis.set_major_formatter(usdk)
    ax.text(0, -0.17, "Above zero = costs more than the baseline. A line crossing zero is the year it overtakes / "
            "is overtaken by the baseline.", transform=ax.transAxes, fontsize=8, color=INK2)
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    return _save(fig, outdir, "03_gap_vs_cheapest.png")


def chart_breakdown(res, outdir, unit):
    N = res["N"]
    vs = sorted(res["vehicles"], key=lambda v: v["model"]["rows"][N]["net_cost"])
    shades = ["#0d366b", "#184f95", "#2a78d6", "#5598e9", "#86b6ef", "#b7d3f6", "#dcebfc"]
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(vs) + 1.8))
    xmax = max(v["model"]["rows"][N]["cumulative"] for v in vs)
    for i, v in enumerate(vs):
        rows = v["model"]["rows"][: N + 1]
        left = 0
        for (k, lab), col in zip(CATS, shades):
            val = sum(r[k] for r in rows)
            if val <= 0:
                continue
            ax.barh(i, val, left=left, color=col, edgecolor="white", linewidth=2, height=0.6,
                    label=lab)
            if val > 0.08 * xmax:
                ax.text(left + val / 2, i, f"${val/1000:,.0f}k", ha="center", va="center", fontsize=8,
                        color="white" if shades.index(col) < 4 else INK)
            left += val
        credit = rows[-1]["resale"] - rows[-1]["loan_owed"]
        ax.barh(i, -credit, color="none", edgecolor=INK2, hatch="////", linewidth=1, height=0.6)
        ax.text(left + xmax * 0.01, i, f" net ${v['model']['rows'][N]['net_cost']:,.0f}", va="center",
                fontsize=9, color=INK, fontweight="bold")
    # de-duplicated legend
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    seen["Resale value (credit)"] = mpatches.Patch(facecolor="none", edgecolor=INK2, hatch="////")
    ax.legend(seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    ax.set_yticks(range(len(vs))); ax.set_yticklabels([v["name"] for v in vs]); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(usdk); ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-xmax * 0.25, xmax * 1.25)
    ax.set_title(f"Where the money goes over {N} years, cheapest first ({unit})")
    return _save(fig, outdir, "04_cost_breakdown.png")


def chart_cpm(res, outdir, unit):
    H, N = res["H"], res["N"]
    yrs = list(range(1, H + 1))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, v in enumerate(res["vehicles"]):
        ax.plot(yrs, [v["model"]["rows"][y]["cost_per_mile"] for y in yrs], lw=2, label=v["name"], **style_of(i, v))
    ax.axvline(N, color=INK2, lw=1, ls=":")
    ax.set_xlim(1, H); ax.set_xticks(range(1, H + 1, 2))
    ax.set_ylim(0, None)
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, min(hi, 2.5 * max(v["model"]["rows"][N]["cost_per_mile"] for v in res["vehicles"])))
    end_labels(ax, [(v["model"]["rows"][H]["cost_per_mile"], v["name"], style_of(i, v)["color"])
                    for i, v in enumerate(res["vehicles"])], H)
    ax.set_title(f"All-in cost per mile if sold in a given year ({unit})")
    ax.set_xlabel("Year sold"); ax.yaxis.set_major_formatter(usd2)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    return _save(fig, outdir, "05_cost_per_mile.png")


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def money(x, d=0):
    if x is None:
        return "—"
    return f"-${abs(x):,.{d}f}" if x < 0 else f"${x:,.{d}f}"


def yr(t):
    if t is None:
        return "never"
    return "from the start" if t < 0.05 else "within yr 1" if t < 1 else f"yr {t:.1f}"


def img_tag(path, alt):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


def build_report(s, res, charts, outdir):
    N, H = res["N"], res["H"]
    unit = "today's $" if s["today_dollars"] else "nominal $"
    vs = res["vehicles"]
    e = html.escape
    net = lambda v: v["model"]["rows"][N]["net_cost"]
    cash = lambda v: v["model"]["rows"][N]["cumulative"]
    tot = lambda v, k: sum(r[k] for r in v["model"]["rows"][1: N + 1])
    ranked = sorted(vs, key=net)
    best, worst = ranked[0], ranked[-1]
    low_cash = min(vs, key=cash)
    evs = [v for v in vs if v["type"] == "ev"]
    gases = [v for v in vs if v["type"] == "gas"]
    pair_of = {frozenset((p["a"]["name"], p["b"]["name"])): p for p in res["pairs"]}

    findings = [
        "Ranking by net cost at year " + str(N) + ": " +
        " &lt; ".join(f"<b>{e(v['name'])}</b> {money(net(v))}" for v in ranked) + ".",
    ]
    beaten = []
    for v in ranked[1:]:
        p = pair_of[frozenset((best["name"], v["name"]))]
        t = ahead_from(p, best["name"])
        beaten.append(f"{e(v['name'])} ({yr(t)})")
    findings.append(f"<b>{e(best['name'])}</b> is cheapest; it is (and stays) ahead of: " + ", ".join(beaten) + ".")
    if evs and gases:
        be, bg = min(evs, key=net), min(gases, key=net)
        p = pair_of[frozenset((be["name"], bg["name"]))]
        win = be if net(be) < net(bg) else bg
        t = ahead_from(p, win["name"])
        txt = (f"Best EV vs best gas: <b>{e(win['name'])}</b> wins by <b>{money(abs(net(be) - net(bg)))}</b> "
               f"over {N} years, ahead {yr(t)}.")
        if p["be_gas"]:
            txt += (f" They tie at year {N} if {e(bg['name'])}'s fuel costs <b>{money(p['be_gas'], 2)}/gal</b> "
                    f"today (you entered {money(bg['cfg']['gas_price'], 2)}).")
        else:
            txt += f" No gas price between $0.25 and $20/gal makes them tie at year {N}."
        findings.append(txt)
    findings.append(f"Least cash out the door by year {N}: <b>{e(low_cash['name'])}</b> ({money(cash(low_cash))}). "
                    f"Spread between cheapest and priciest net cost: {money(net(worst) - net(best))}.")
    findings.append("Energy per mile today: " + ", ".join(
        f"{e(v['name'])} {money(v['model']['cpm1'], 3)}" for v in sorted(vs, key=lambda v: v["model"]["cpm1"])) + ".")
    for v in evs:
        r = v["rng"]
        if r["home_daily_hrs"] and r["home_daily_hrs"] > 10:
            findings.append(f"⚠ {e(v['name'])} needs ~{r['home_daily_hrs']:.1f} h/day of home charging at "
                            f"{v['cfg']['home_charger_kw']} kW to cover {s['annual_miles']:,.0f} mi/yr — consider Level 2.")
        if r["stop_min"] > 90:
            findings.append(f"⚠ {e(v['name'])} road-trip charge stops take ~{r['stop_min']:.0f} min at an average "
                            f"{v['cfg']['dc_avg_kw']} kW DC — check dc_avg_kw (100–150 kW is typical).")

    # Summary table (vehicles as columns, like the spreadsheet's Summary tab)
    head = "".join(f"<th>{e(v['name'])}<br><span class='note'>{v['type'].upper()}</span></th>" for v in vs)

    def srow(label, f, bold=False, hi=None):
        t = "th" if bold else "td"
        cells = ""
        for v in vs:
            cls = ' class="best"' if hi is not None and v is hi else ""
            cells += f"<td{cls}>{f(v)}</td>"
        return f"<tr><{t}>{label}</{t}>{cells}</tr>"

    summary = "".join([
        srow("Rank (net cost)", lambda v: str(ranked.index(v) + 1)),
        srow("Upfront cash at purchase", lambda v: money(v["model"]["upfront"])),
        srow("Monthly loan payment", lambda v: money(v["model"]["annual_payment"] / 12)),
        srow(f"Total cash spent ({N} yrs)", lambda v: money(cash(v)), hi=low_cash),
        srow("Resale value at end", lambda v: money(v["model"]["rows"][N]["resale"])),
        srow("Loan balance owed at end", lambda v: money(v["model"]["rows"][N]["loan_owed"])),
        srow("Net cost of ownership", lambda v: money(net(v)), bold=True, hi=best),
        srow("All-in cost per mile", lambda v: money(v["model"]["rows"][N]["cost_per_mile"], 3)),
        srow(f"Energy cost ({N} yrs)", lambda v: money(tot(v, "energy"))),
        srow(f"Maint + ins + reg + upgrades ({N} yrs)",
             lambda v: money(sum(tot(v, k) for k in ("maintenance", "insurance", "registration", "upgrades")))),
        srow("Energy cost per mile (today)", lambda v: money(v["model"]["cpm1"], 3)),
        srow(f"vs cheapest ({e(best['name'])})", lambda v: "—" if v is best else "+" + money(net(v) - net(best))),
    ])

    # Crossover matrix: row vehicle gets (and stays) cheaper than column vehicle from year X
    mhead = "".join(f"<th>{e(v['name'])}</th>" for v in vs)
    mrows = ""
    for a in vs:
        cells = ""
        for b in vs:
            if a is b:
                cells += "<td class='na'></td>"
                continue
            p = pair_of[frozenset((a["name"], b["name"]))]
            t = ahead_from(p, a["name"])
            cheaper_N = net(a) < net(b)
            cls = "best" if cheaper_N else "worse"
            cells += f"<td class='{cls}'>{yr(t)}</td>"
        mrows += f"<tr><td><b>{e(a['name'])}</b></td>{cells}</tr>"

    # Pairwise detail
    prow = ""
    for p in sorted(res["pairs"], key=lambda p: (p["a"]["type"] == p["b"]["type"], abs(p["diff_N"]))):
        a, b = p["a"], p["b"]
        cheaper = a if p["diff_N"] < 0 else b
        nx = "; ".join(f"yr {t:.1f} → {e(w)}" for t, _, w in p["net_x"] if t > 0.05) or "none"
        cx = "; ".join(f"yr {t:.1f} → {e(w)}" for t, _, w in p["cash_x"] if t > 0.05) or "none"
        prow += (f"<tr><td>{e(a['name'])} vs {e(b['name'])}</td><td>{e(cheaper['name'])}</td>"
                 f"<td>{money(abs(p['diff_N']))}</td><td>{nx}</td><td>{cx}</td>"
                 f"<td>{'' if p['be_gas'] is None else money(p['be_gas'], 2) + '/gal'}</td></tr>")

    num = lambda x: "—" if x is None else f"{x:,.0f}"
    one = lambda x: "—" if x is None else f"{x:,.1f}"
    rr = lambda label, k, f: srow(label, lambda v: f(v["rng"][k]))
    ranges = "".join([
        rr("Rated range (mi)", "range", num),
        rr("Cold-weather range (mi)", "cold", num),
        rr(f"Range after {N} yrs (mi)", "end_range", num),
        rr("Full fill from empty (home / pump)", "fill_cost", lambda x: money(x, 2)),
        rr("Minutes per road-trip stop", "stop_min", num),
        rr("Public stops per year", "stops_yr", one),
        rr("Hours per year at a pump/charger", "hrs_yr", one),
        rr("Home charge 0–100% (hours)", "home_full_hrs", one),
        rr("Home charging needed per day (hours)", "home_daily_hrs", one),
        rr(f"Road trip {s['road_trip_miles']:,} mi: stops", "trip_stops", num),
        rr(f"Road trip {s['road_trip_miles']:,} mi: stop time (min)", "trip_min", num),
        rr(f"Road trip {s['road_trip_miles']:,} mi: energy cost", "trip_cost", lambda x: money(x, 2)),
    ])

    keys = sorted({k for v in vs for k in v["cfg"] if k not in ("fuel_prices",)},
                  key=lambda k: (k not in ("name", "type"), k))
    inputs = "".join(f"<tr><td>shared</td><td>{e(k)}</td><td>{e(str(val))}</td></tr>" for k, val in s.items())
    ihead = "".join(f"<th>{e(v['name'])}</th>" for v in vs)
    ivrows = "".join(f"<tr><td>{e(k)}</td>" + "".join(f"<td>{e(str(v['cfg'].get(k, '')))}</td>" for v in vs) + "</tr>"
                     for k in keys if k not in ("name",))

    tile_be = ""
    if evs and gases:
        be, bg = min(evs, key=net), min(gases, key=net)
        p = pair_of[frozenset((be["name"], bg["name"]))]
        tile_be = (f'<div class="tile"><div class="v">{(money(p["be_gas"], 2) + "/gal") if p["be_gas"] else "n/a"}</div>'
                   f'<div class="l">Gas price where {e(be["name"])} and {e(bg["name"])} tie at {N} yrs</div></div>')

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vehicle cost comparison — {len(vs)} vehicles</title>
<style>
body{{font-family:-apple-system,Segoe UI,Arial,sans-serif;color:#1f1f1e;max-width:980px;margin:0 auto;padding:24px;line-height:1.45}}
h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:18px;margin:32px 0 8px;border-bottom:1px solid #e6e5e0;padding-bottom:4px}}
.sub{{color:#6b6a63;font-size:13px}}
.hero{{display:flex;gap:16px;margin:20px 0;flex-wrap:wrap}}
.tile{{flex:1;min-width:180px;border:1px solid #e6e5e0;border-radius:8px;padding:12px 16px}}
.tile .v{{font-size:24px;font-weight:700}} .tile .l{{font-size:12px;color:#6b6a63}}
ul.f li{{margin:6px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}
td,th{{border-bottom:1px solid #eeede8;padding:6px 8px;text-align:right;vertical-align:top}} td:first-child,th:first-child{{text-align:left}}
thead th{{background:#f4f3ef}} th{{font-weight:700}}
td.best{{background:#e7f3e7;font-weight:600}} td.worse{{color:#6b6a63}} td.na{{background:#f4f3ef}}
img{{width:100%;margin:12px 0}}
details{{margin:12px 0}} .note{{font-size:12px;color:#6b6a63;font-weight:400}}
</style></head><body>
<h1>Vehicle cost comparison: {", ".join(e(v["name"]) for v in vs)}</h1>
<div class="sub">Cost-of-ownership report · {N}-year ownership · {s['annual_miles']:,.0f} mi/yr · {unit} · charts run {H} yrs · generated {dt.date.today().isoformat()}</div>
<div class="hero">
 <div class="tile"><div class="v">{e(best['name'])}</div><div class="l">Lowest net cost over {N} yrs ({money(net(best))})</div></div>
 <div class="tile"><div class="v">{money(net(ranked[1]) - net(best))}</div><div class="l">Saved vs runner-up {e(ranked[1]['name'])}</div></div>
 {tile_be}
</div>
<h2>Key findings</h2><ul class="f">{''.join(f'<li>{f}</li>' for f in findings)}</ul>
<h2>When costs cross over</h2>
<p class="note">Solid lines are EVs, dashed are gas. Open circles mark every point where two vehicles swap order.
Net cost = cash spent − resale value + loan balance still owed (what it truly cost you if you sold that year).</p>
{img_tag(charts['net'], 'Net cost of ownership over time')}
{img_tag(charts['gap'], 'Gap vs cheapest vehicle')}
<p>Year from which the <b>row</b> vehicle is cheaper (net cost) than the <b>column</b> vehicle and stays cheaper through year {H}.
Green = row vehicle is cheaper at year {N}. “from the start” = never behind; “never” = still behind at year {H}.</p>
<table><thead><tr><th>Row cheaper than →</th>{mhead}</tr></thead><tbody>{mrows}</tbody></table>
<details open><summary>Every pairing</summary>
<table><thead><tr><th>Pair</th><th>Cheaper at yr {N}</th><th>By</th><th>Net-cost crossovers</th><th>Cash-spend crossovers</th><th>Break-even gas price</th></tr></thead><tbody>{prow}</tbody></table>
<p class="note">Crossover years are interpolated between whole years. “yr 6.4 → X” means X becomes the cheaper one at that point.
Break-even gas price (EV vs gas pairs only): today's $/gal for that gas car at which the pair ties at year {N}, with escalation as set.</p>
</details>
<h2>Cumulative spend</h2>
{img_tag(charts['cash'], 'Cumulative cash spent')}
{img_tag(charts['breakdown'], 'Cost breakdown')}
<h2>Summary at year {N}</h2>
<table><thead><tr><th>Metric</th>{head}</tr></thead><tbody>{summary}</tbody></table>
{img_tag(charts['cpm'], 'Cost per mile')}
<h2>Range, refueling &amp; road trips</h2>
<table><thead><tr><th>Metric</th>{head}</tr></thead><tbody>{ranges}</tbody></table>
<h2>Method &amp; inputs</h2>
<p class="note">Year 0 is the purchase (down payment, or cash price incl. tax if loan_years = 0, minus incentives, plus home charger).
Financed amount = price × (1 + tax) − incentives − down payment. Years 1+ escalate today's prices: energy by its own escalation rate,
everything else by general inflation. Resale uses declining-balance depreciation on the pre-tax price.
In today's-$ mode, year-y flows are divided by (1+inflation)^(y−1) and resale/loan balance by (1+inflation)^y.
EV energy uses a blend of home and public $/kWh weighted by public_share; EV range = battery kWh ÷ (EPA kWh/mi × charge efficiency).</p>
<details><summary>All inputs used</summary>
<table><thead><tr><th>Section</th><th>Input</th><th>Value</th></tr></thead><tbody>{inputs}</tbody></table>
<table><thead><tr><th>Input</th>{ihead}</tr></thead><tbody>{ivrows}</tbody></table></details>
</body></html>"""
    path = os.path.join(outdir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    return path, findings


def write_csv(res, outdir):
    path = os.path.join(outdir, "yearly_model.csv")
    keys = [k for k, _ in CATS] + ["annual_total", "cumulative", "resale", "loan_owed", "net_cost", "cost_per_mile"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vehicle", "type", "year"] + keys)
        for v in res["vehicles"]:
            for r in v["model"]["rows"]:
                w.writerow([v["name"], v["type"], r["year"]] + ["" if r[k] is None else round(r[k], 4) for k in keys])
    return path


def main():
    ap = argparse.ArgumentParser(description="Multi-vehicle cost-of-ownership comparison")
    ap.add_argument("--config", default=os.path.join(HERE, "vehicles.toml"), help="TOML config (default: vehicles.toml)")
    ap.add_argument("--out", default="vehicle_report", help="output folder")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--today-dollars", action="store_true", help="report in inflation-adjusted dollars")
    g.add_argument("--nominal", action="store_true", help="report in nominal dollars")
    ap.add_argument("--years", type=int, help="override ownership period")
    ap.add_argument("--miles", type=float, help="override annual miles")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    s, vehicles = load_config(args.config)
    if args.today_dollars:
        s["today_dollars"] = True
    if args.nominal:
        s["today_dollars"] = False
    if args.years:
        s["ownership_years"] = args.years
    if args.miles:
        s["annual_miles"] = args.miles
    N, H = int(s["ownership_years"]), int(s["horizon_years"])
    if not 1 <= N <= H:
        sys.exit(f"ownership_years must be between 1 and horizon_years ({H})")
    if len(vehicles) > len(PALETTE):
        sys.exit(f"at most {len(PALETTE)} vehicles per report (charts get unreadable past that)")

    os.makedirs(args.out, exist_ok=True)
    res = run(s, vehicles)
    unit = "today's $" if s["today_dollars"] else "nominal $"
    charts = {
        "net": line_chart(res, "net_cost", f"Net cost of ownership over time ({unit})", "Net cost",
                          args.out, "01_net_cost_over_time.png"),
        "cash": line_chart(res, "cumulative", f"Cumulative cash spent ({unit})", "Cash out of pocket",
                           args.out, "02_cumulative_spend.png"),
        "gap": chart_gap(res, args.out, unit),
        "breakdown": chart_breakdown(res, args.out, unit),
        "cpm": chart_cpm(res, args.out, unit),
    }
    report, findings = build_report(s, res, charts, args.out)
    csv_path = write_csv(res, args.out)

    print(f"\n{len(vehicles)} vehicles — {N} yrs, {s['annual_miles']:,.0f} mi/yr, {unit}")
    for f in findings:
        print(" •", html.unescape(re.sub(r"<[^>]+>", "", f)))
    print(f"\nReport: {report}\nCharts: {args.out}/*.png\nData:   {csv_path}")


if __name__ == "__main__":
    main()
