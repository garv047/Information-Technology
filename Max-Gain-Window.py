# Financial Maximum Gain Window  (Graph Algorithm: longest path in a DAG)
# Just paste this whole file into Python and run it. No extra files needed.

import random
import time
import statistics

NEG_INF = float("-inf")


# ------------------------------------------------------------------
# PART 1: DATA CLEANING
# A record is (asset, date, price, status). status is "OK" or "HALTED".
# ------------------------------------------------------------------
def clean_records(records):
    """Remove bad rows and count every problem. Returns (prices_by_asset, report)."""
    report = {"rows_read": 0, "missing_price": 0, "invalid_price": 0,
              "invalid_status": 0, "duplicates": 0, "rows_kept": 0}
    seen = set()
    by_asset = {}

    for asset, date, price, status in records:
        report["rows_read"] += 1

        if price is None or str(price).strip() == "":
            report["missing_price"] += 1
            continue
        try:
            price = float(price)
        except ValueError:
            report["invalid_price"] += 1
            continue
        if price != price or price in (float("inf"), float("-inf")) or price <= 0:
            report["invalid_price"] += 1          # nan, infinite, zero or negative
            continue
        if status not in ("OK", "HALTED"):
            report["invalid_status"] += 1
            continue
        if (asset, date) in seen:
            report["duplicates"] += 1             # keep the first one only
            continue

        seen.add((asset, date))
        by_asset.setdefault(asset, []).append((date, price, status == "OK"))
        report["rows_kept"] += 1

    for asset in by_asset:
        by_asset[asset].sort(key=lambda row: row[0])   # sort by date
    return by_asset, report


# ------------------------------------------------------------------
# PART 2: THE GRAPH ALGORITHM
# Node = (day, stage).  stage 0 = no shares yet, 1 = holding (trade 1),
# 2 = sold trade 1, 3 = holding (trade 2), 4 = sold trade 2 ...
# Edges always go from day d to day d+1, so the graph has no loops (a DAG).
#   WAIT: same stage, weight 0
#   BUY : even stage -> stage+1, weight -price
#   SELL: odd stage  -> stage+1, weight +price - fee
# Best plan = longest path from the start to the end of the timeline.
# ------------------------------------------------------------------
def build_graph(days, max_trades, fee):
    n = len(days)
    stages = 2 * max_trades + 1
    graph = [[] for _ in range((n + 1) * stages)]

    for d in range(n):
        price = days[d][1]
        tradable = days[d][2]
        for s in range(stages):
            here = d * stages + s
            graph[here].append(((d + 1) * stages + s, 0.0, "WAIT"))
            if not tradable or s == stages - 1:
                continue                          # halted day, or no trades left
            nxt = (d + 1) * stages + s + 1
            if s % 2 == 0:
                graph[here].append((nxt, -price, "BUY"))
            else:
                graph[here].append((nxt, price - fee, "SELL"))
    return graph, stages


def longest_path(graph, stats):
    """Node numbers already go in time order, so we just walk 0,1,2,..."""
    best = [NEG_INF] * len(graph)
    parent = [None] * len(graph)
    best[0] = 0.0
    for u in range(len(graph)):
        if best[u] == NEG_INF:
            continue
        stats["nodes"] += 1
        for v, weight, action in graph[u]:
            stats["relaxations"] += 1
            if best[u] + weight > best[v]:        # relaxation step
                best[v] = best[u] + weight
                parent[v] = (u, action)
    return best, parent


def find_best_trades(days, max_trades=1, fee=0.0):
    stats = {"nodes": 0, "relaxations": 0}
    if len(days) < 2:
        return {"profit": 0.0, "trades": [], "stats": stats}

    graph, stages = build_graph(days, max_trades, fee)
    best, parent = longest_path(graph, stats)

    # the plan may finish in any "no shares" stage (even number); ties -> fewer trades
    n = len(days)
    end = None
    for s in range(0, stages, 2):
        node = n * stages + s
        if best[node] != NEG_INF and (end is None or best[node] > best[end]):
            end = node

    # walk back through parent pointers to rebuild the buy/sell days
    actions = []
    node = end
    while parent[node] is not None:
        prev, action = parent[node]
        if action != "WAIT":
            actions.append((prev // stages, action))
        node = prev
    actions.reverse()

    trades = []
    for i in range(0, len(actions), 2):
        b, s = actions[i][0], actions[i + 1][0]
        trades.append({"buy_date": days[b][0], "buy_price": days[b][1],
                       "sell_date": days[s][0], "sell_price": days[s][1],
                       "holding_days": s - b,
                       "gain": days[s][1] - days[b][1] - fee})
    return {"profit": best[end], "trades": trades, "stats": stats}


# ------------------------------------------------------------------
# PART 3: BASELINES (to check the answer and compare speed)
# ------------------------------------------------------------------
def brute_force_pairs(days, fee=0.0):
    """Try every buy day / sell day pair. O(n^2)."""
    best = 0.0
    comparisons = 0
    for i in range(len(days)):
        if not days[i][2]:
            continue
        for j in range(i + 1, len(days)):
            if not days[j][2]:
                continue
            comparisons += 1
            best = max(best, days[j][1] - days[i][1] - fee)
    return best, comparisons


def exhaustive(days, max_trades, fee=0.0):
    """Try EVERY possible plan. Only for tiny inputs. Used as ground truth."""
    n = len(days)

    def solve(day, left):
        if left == 0 or day >= n:
            return 0.0
        best = solve(day + 1, left)               # skip today
        if days[day][2]:                          # or buy today, sell on a later day
            for sell in range(day + 1, n):
                if days[sell][2]:
                    gain = days[sell][1] - days[day][1] - fee
                    best = max(best, gain + solve(sell + 1, left - 1))
        return best

    return solve(0, max_trades)


# ------------------------------------------------------------------
# PART 4: REPORT HELPERS
# ------------------------------------------------------------------
def explain(name, result, fee):
    if not result["trades"]:
        return f"{name}: do nothing - no trade makes money" + (" after fees." if fee else ".")
    parts = [f"buy on {t['buy_date']} at {t['buy_price']:.2f}, sell on {t['sell_date']} "
             f"at {t['sell_price']:.2f} (gain {t['gain']:.2f}, {t['holding_days']} days)"
             for t in result["trades"]]
    return f"{name}: " + "; then ".join(parts) + "."


def make_days(prices, halted=()):
    return [(f"day{i}", float(p), i not in halted) for i, p in enumerate(prices)]


def random_days(n, rng, start=100.0):
    price, out = start, []
    for i in range(n):
        price = max(1.0, price * (1 + rng.gauss(0.0003, 0.02)))
        out.append((f"day{i}", round(price, 2), True))
    return out


def median_time(fn, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


# ------------------------------------------------------------------
# PART 5: RUN EVERYTHING
# ------------------------------------------------------------------
def main():
    rng = random.Random(42)

    # ---------- 1. SMALL hand-verifiable example ----------
    print("=" * 60)
    print("1) SMALL EXAMPLE  prices: 7 1 5 3 6 4 9 2")
    print("=" * 60)
    small = make_days([7, 1, 5, 3, 6, 4, 9, 2])
    one = find_best_trades(small, max_trades=1)
    two = find_best_trades(small, max_trades=2)
    print(explain("1 trade ", one, 0))
    print(explain("2 trades", two, 0))
    print("Brute force (pairs) says :", brute_force_pairs(small)[0])
    print("Exhaustive (2 trades) says:", exhaustive(small, 2))
    print("Hand check: buy at 1, sell at 9 = 8  |  two trades 5 + 5 = 10")

    # ---------- 2. Dirty data ----------
    print("\n" + "=" * 60)
    print("2) INVALID / DIRTY DATA TEST")
    print("=" * 60)
    dirty = [
        ("X", "2026-02-01", "10", "OK"),
        ("X", "2026-02-02", "", "OK"),            # missing price
        ("X", "2026-02-03", "abc", "OK"),         # not a number
        ("X", "2026-02-04", "-5", "OK"),          # negative
        ("X", "2026-02-05", "15", "OK"),
        ("X", "2026-02-05", "99", "OK"),          # duplicate day
        ("X", "2026-02-06", "13", "WEIRD"),       # unknown status
        ("X", "2026-01-31", "8", "OK"),           # out of order
        ("X", "2026-02-07", "20", "OK"),
    ]
    data, report = clean_records(dirty)
    for key, value in report.items():
        print(f"  {key:15s}: {value}")
    print(explain("X", find_best_trades(data["X"]), 0))

    # ---------- 3. Edge cases ----------
    print("\n" + "=" * 60)
    print("3) EDGE CASES")
    print("=" * 60)
    cases = [
        ("empty input",            [], 1, 0),
        ("single day",             make_days([5]), 1, 0),
        ("always falling",         make_days([9, 8, 7, 6, 5]), 1, 0),
        ("all equal (tie)",        make_days([5, 5, 5, 5]), 1, 0),
        ("fee bigger than gain",   make_days([1, 2]), 1, 1.5),
        ("best day is halted",     make_days([5, 1, 4, 10, 6], halted={3}), 1, 0),
        ("extreme values",         make_days([1e-9, 1e12]), 1, 0),
    ]
    for name, days, k, fee in cases:
        r = find_best_trades(days, k, fee)
        print(f"  {name:22s} -> profit = {r['profit']:.4g}, trades = {len(r['trades'])}")

    # ---------- 4. Random checking against exhaustive search ----------
    print("\n" + "=" * 60)
    print("4) CORRECTNESS: 300 random small cases vs exhaustive search")
    print("=" * 60)
    wrong = 0
    for _ in range(300):
        n = rng.randint(0, 9)
        days = make_days([rng.randint(1, 20) for _ in range(n)],
                         {i for i in range(n) if rng.random() < 0.15})
        k = rng.randint(1, 3)
        fee = rng.choice([0, 0.5, 1, 3])
        if abs(find_best_trades(days, k, fee)["profit"] - exhaustive(days, k, fee)) > 1e-9:
            wrong += 1
    print("  mismatches:", wrong, "(0 means the algorithm is correct on all of them)")

    # ---------- 5. Medium experiment: several assets ----------
    print("\n" + "=" * 60)
    print("5) MEDIUM EXPERIMENT: 5 assets x 500 days, 2 trades, fee 1")
    print("=" * 60)
    ranking = []
    for name, start in [("AAA", 100), ("BBB", 50), ("CCC", 250), ("DDD", 20), ("EEE", 500)]:
        days = random_days(500, rng, start)
        r = find_best_trades(days, 2, 1.0)
        print(explain(name, r, 1.0))
        ranking.append((r["profit"], name))
    print("\n  Ranking by profit:")
    for place, (profit, name) in enumerate(sorted(ranking, reverse=True), 1):
        print(f"   {place}. {name}  profit {profit:.2f}")

    # ---------- 6. Baseline comparison ----------
    print("\n" + "=" * 60)
    print("6) SPEED COMPARISON (median of repeated runs, 1 trade)")
    print("=" * 60)
    print(f"{'days':>6} | {'graph ms':>9} | {'brute ms':>9} | {'relaxations':>11} | {'comparisons':>11} | same?")
    for n in [100, 500, 1000, 2000]:
        days = random_days(n, rng)
        t_graph = median_time(lambda: find_best_trades(days, 1, 0))
        t_brute = median_time(lambda: brute_force_pairs(days, 0), repeats=3)
        a = find_best_trades(days, 1, 0)
        b, comps = brute_force_pairs(days, 0)
        print(f"{n:6d} | {t_graph*1000:9.2f} | {t_brute*1000:9.2f} | "
              f"{a['stats']['relaxations']:11d} | {comps:11d} | {abs(a['profit']-b) < 1e-9}")

    # ---------- 7. Stress test ----------
    print("\n" + "=" * 60)
    print("7) STRESS TEST: 200,000 days, 2 trades, fee 0.5")
    print("=" * 60)
    big = random_days(200000, rng)
    t = time.perf_counter()
    r = find_best_trades(big, 2, 0.5)
    print(f"  profit = {r['profit']:.2f}, time = {time.perf_counter() - t:.2f} seconds, "
          f"relaxations = {r['stats']['relaxations']}")

    print("\nLimitations: uses past prices only (hindsight), no taxes or slippage, one share per trade.")


main()
