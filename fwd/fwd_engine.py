"""Forward (paper) test of NMX-15 and MCM-3 - runs in GitHub Actions after the daily NSE data job.

Paper only. Nothing here places orders. Rules are copied from the original backtest code
(NMX-15: nmx15_code/final.py + sim.py; MCM-3: seg_code/validate_seg.py + simseg.py, the 'COMBO' blend).

Five paper lines, Rs 10 lakh each, starting from cash at the close of START (30 Nov 2026):
  NMX top 10 1x   NMX-15 rules holding the top 10 (changed from 15 by the user on 30 Nov 2026)
  NMX top 10 2.28x  same book at 2.28x notional (leverage kept from NMX-15, not re-solved for 10 stocks)
  NMX top 5 1x    NMX-15 rules holding the top 5 (added 30 Nov 2026)
  NMX top 5 2.28x same top-5 book at 2.28x notional (added 30 Nov 2026)
  MCM-3 1x cash   cash-delivery cost model, 1.00x      (backtest 31.1%)
  MCM-3 1.51x fut stock-futures cost model, 1.51x      (backtest 34.6% at 1x futures, 50% at 1.51x)

Differences from the backtest, forced by the data (data/daily has Date, Close, Volume only):
  - all trades are booked at the day's close (NMX-15's backtest sold exits at the next open: about
    -2.8 points a year in its paper; MCM-3's paper trades at the close anyway);
  - no circuit-lock check (needs the day's high/low); MCM-3's paper showed +1.4 points without it.

State is kept in fwd/state.json, so past days are never recomputed: each new trading day uses the
stored weights of the day before and that day's close-to-close returns.

Usage: python fwd/fwd_engine.py [repo_root]
"""
import datetime as dt, glob, json, os, sys
import numpy as np, pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
DATA = os.path.join(ROOT, 'data')
FWD = os.path.join(ROOT, 'fwd')
START = pd.Timestamp('2026-11-30')        # first formation day (positions bought at this close)
CAPITAL = 1_000_000.0                     # Rs 10 lakh per paper line
RF = 0.065                                # cash yield used in both backtests
NMX_LEV, MCM_LEV = 2.28, 1.51
NMX_N, NMX5_N = 10, 5
LINES = ['nmx_1x', 'nmx_lev', 'nmx5_1x', 'nmx5_lev', 'mcm_1x', 'mcm_lev']
LABEL = {'nmx_1x': 'NMX top 10, 1x', 'nmx_lev': f'NMX top 10, {NMX_LEV}x', 'nmx5_1x': 'NMX top 5, 1x',
         'nmx5_lev': f'NMX top 5, {NMX_LEV}x',
         'mcm_1x': 'MCM-3 1x cash',
         'mcm_lev': f'MCM-3 {MCM_LEV}x futures'}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


# ------------------------------------------------------------------ data
def load_panel():
    sym2isin = json.load(open(os.path.join(DATA, 'isin_symbol_map.json')))['sym2isin']
    C, V = {}, {}
    for f in glob.glob(os.path.join(DATA, 'daily', '*.csv')):
        nm = os.path.basename(f)[:-4]
        if not str(sym2isin.get(nm.upper(), '')).startswith('INE'):
            continue                                  # equities only (same as build_pit / build_seg)
        try:
            d = pd.read_csv(f, parse_dates=['Date']).set_index('Date')
        except Exception:
            continue
        if 'Close' not in d or len(d) < 300:
            continue
        d = d[~d.index.duplicated()].sort_index()
        C[nm] = d['Close'].astype(float)
        V[nm] = (d['Close'] * d['Volume']).astype(float)
    C = pd.DataFrame(C).sort_index()
    V = pd.DataFrame(V).reindex(C.index)
    cnt = C.notna().sum(axis=1)
    idx = C.index[cnt >= 500]                         # real sessions only
    return C.reindex(idx), V.reindex(idx)


def load_nifty(idx):
    n = pd.read_csv(os.path.join(FWD, 'nifty50.csv'), parse_dates=['Date']).set_index('Date')['Close']
    n = n[~n.index.duplicated(keep='last')].sort_index()
    return n.reindex(idx)


def holidays():
    meta = json.load(open(os.path.join(DATA, 'meta.json')))
    return {pd.Timestamp(dt.datetime.strptime(k, '%d-%b-%Y')) for k in meta.get('holidays', {})}


def next_session(t, idx, hol):
    later = idx[idx > t]
    if len(later):
        return later[0]
    d = t + pd.Timedelta(days=1)
    while d.weekday() >= 5 or d in hol:
        d += pd.Timedelta(days=1)
    return d


def rsi(c, n):                                         # same as engine.rsi
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


# ------------------------------------------------------------------ signals (vectorised, as in the backtests)
def signals(C, V, nifty, hol):
    idx = C.index
    r = C.pct_change(fill_method=None)
    R = r.where(r.abs() < 0.35, 0.0)
    tvm = V.rolling(126, min_periods=100).median()
    hist = C.notna().cumsum()
    me = np.array([next_session(t, idx, hol).month != t.month for t in idx])
    fri = idx.weekday == 4
    vol63 = R.rolling(63).std()
    blend = ((C / C.shift(63) - 1) + (C / C.shift(126) - 1) + (C / C.shift(252) - 1)) / vol63

    # ---- NMX-15: top 100 by 6-month median traded value (price >= 30, >= 252 days), rebuilt at month-end
    U1 = pd.DataFrame(np.nan, index=idx, columns=C.columns)
    RANK = pd.DataFrame(np.nan, index=idx, columns=C.columns)
    for t in idx[me]:
        ok = (hist.loc[t] >= 252) & (C.loc[t] >= 30) & C.loc[t].notna()
        top = tvm.loc[t][ok].nlargest(100).index
        U1.loc[t] = 0.0
        U1.loc[t, top] = 1.0
        ok2 = (hist.loc[t] >= 252) & (C.loc[t] >= 20) & C.loc[t].notna() & (tvm.loc[t] >= 2.5e6)
        rk = tvm.loc[t][ok2].rank(ascending=False)
        row = pd.Series(0.0, index=C.columns)
        row[rk.index] = rk.values
        RANK.loc[t] = row.values
    U1 = U1.ffill().fillna(0).astype(bool)
    reg1 = (nifty > nifty.rolling(50).mean()) | (nifty > nifty.rolling(100).mean())
    rk1 = blend.where(U1).rank(axis=1, ascending=False)
    def nmx_w(n):
        w = (rk1 <= n).astype(float) / n
        w[~fri] = np.nan
        return w.ffill().fillna(0).mul(reg1.astype(float), axis=0)
    W1, W5 = nmx_w(NMX_N), nmx_w(NMX5_N)

    # ---- MCM-3: ranks 101-250, regime on an equal-weight index of those stocks
    RANK = RANK.ffill().replace(0, np.nan)
    U = (RANK >= 101) & (RANK <= 250)
    ewi = (1 + R.where(U.shift(1, fill_value=False)).mean(axis=1).fillna(0)).cumprod()
    reg2 = (ewi > ewi.rolling(50).mean()) | (ewi > ewi.rolling(100).mean())
    rg = reg2.values[:, None]
    s20, s50 = C.rolling(20).mean(), C.rolling(50).mean()
    s150, s200 = C.rolling(150).mean(), C.rolling(200).mean()
    hi252, lo252 = C.rolling(252).max(), C.rolling(252).min()
    r2 = rsi(C, 2)
    rs = blend.where(U).rank(axis=1, pct=True)
    rkb = blend.where(U).rank(axis=1, ascending=False)
    tt = ((C > s150) & (C > s200) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(21))
          & (C >= 1.3 * lo252) & (C >= 0.75 * hi252))
    # Sleeve A: top 20 at month-end
    WA = ((rkb <= 20).astype(float) / 20)
    WA[~me] = np.nan
    WA = WA.ffill().fillna(0).mul(reg2.astype(float), axis=0)
    # Sleeve B: pullback in leaders; Sleeve C: trend-template breakout (event slots)
    EB = ((rkb <= 30) & (r2 < 50) & rg & U).fillna(False)
    XB = (((rkb > 30) & (C < s20)) | rkb.isna() | ~rg).fillna(False)
    EC = (tt & (rs >= 0.9) & (C >= C.rolling(20).max()) & rg & U).fillna(False)
    XC = ((C < s50) | ~rg).fillna(False)
    return dict(R=R, W1=W1, W5=W5, reg1=reg1, WA=WA, reg2=reg2, EB=EB, XB=XB, RKB=-rkb, EC=EC, XC=XC, RKC=rs,
                U1=U1, U=U, blend=blend, me=pd.Series(me, index=idx), ewi=ewi)


def slot_step(held, entry, exitc, rank, closes, nmax=15):
    """One day of simseg.slots(): exits first, then fill free slots by rank (higher first)."""
    for s in list(held):
        held[s] += 1
        if exitc.get(s, False) or not np.isfinite(closes.get(s, np.nan)):
            del held[s]
    free = nmax - len(held)
    if free > 0:
        cand = [s for s in entry.index[entry.values] if s not in held]
        cand.sort(key=lambda s: -np.nan_to_num(rank.get(s, np.nan), nan=-1e18))
        for s in cand[:free]:
            held[s] = 0
    return held


# ------------------------------------------------------------------ accounting (same formulas as the backtests)
def cost_nmx(t):                          # sim.cost_sched: futures STT/2 + 0.5 bp + 3 bp slippage, one way
    stt = 0.0005 if t >= pd.Timestamp('2026-04-01') else 0.0002 if t >= pd.Timestamp('2024-10-01') else 0.000125
    return stt / 2 + 0.00005 + 0.0003


COST_MCM_CASH = 0.001 + 0.000075 + 0.00004 + 0.0015     # simseg.cost_side('mid')
COST_MCM_FUT = 0.0003 + 0.00005 + 0.0010                 # validate_seg futures route


def day_return(line, Wprev, Wnow, Rt, t):
    """Wprev, Wnow: dicts sym -> notional weight (already x leverage)."""
    gross = sum(w * (0.0 if not np.isfinite(Rt.get(s, np.nan)) else Rt[s]) for s, w in Wprev.items())
    expo = sum(Wprev.values())
    turn = sum(abs(Wnow.get(s, 0) - Wprev.get(s, 0)) for s in set(Wprev) | set(Wnow))
    if line.startswith('nmx'):                                   # sim.port2
        return RF / 252 + gross - expo * (RF - 0.012) / 252 - turn * cost_nmx(t)
    if line == 'mcm_1x':                                         # simseg.run, cash
        return gross + max(1 - expo, 0) * RF / 252 - max(expo - 1, 0) * 0.14 / 252 - turn * COST_MCM_CASH
    return gross + RF / 252 - expo * (RF - 0.012) / 252 - turn * COST_MCM_FUT   # simseg.run, fut=True


def row_weights(row):
    return {s: float(w) for s, w in row.items() if w > 0}


# ------------------------------------------------------------------ position ledger (for the dashboard)
BOOKS = [('NMX top 10', 'nmx_1x', 'nmx_lev', NMX_LEV), ('NMX top 5', 'nmx5_1x', 'nmx5_lev', NMX_LEV),
         ('MCM-3', 'mcm_1x', 'mcm_lev', MCM_LEV)]


def build_ledger(closes, as_of):
    """Rebuild each book's positions from trades.csv: buy price, current price, realised and open P&L.
    Rupee amounts are for the 1x line (money put in = weight x that line's equity at the previous close);
    the leveraged line holds the same stocks at lev x those rupees. Weight changes (MCM-3 ADD/TRIM) adjust shares
    at that day's close. Daily equity in history.csv is the official result: it also re-balances to equal
    weights every day, so it can differ slightly from the sum of trade P&L."""
    tp, hp = os.path.join(FWD, 'trades.csv'), os.path.join(FWD, 'history.csv')
    tr = pd.read_csv(tp) if os.path.exists(tp) else pd.DataFrame(columns=['date', 'strategy', 'symbol', 'action',
                                                                          'weight_from', 'weight_to', 'close'])
    hist = pd.read_csv(hp) if os.path.exists(hp) else pd.DataFrame()
    out = {}
    for name, k1, k2, lev in BOOKS:
        prev_eq = {}
        if len(hist) and k1 in hist:
            eq = list(hist[k1]); dates = list(hist['date'])
            for i, d in enumerate(dates):
                prev_eq[d] = eq[i - 1] if i > 0 else CAPITAL
        pos, closed = {}, []
        for r in tr[tr['strategy'] == name].itertuples():
            px, eqp = float(r.close), prev_eq.get(r.date, CAPITAL)
            dw = float(r.weight_to) - float(r.weight_from)
            if r.action in ('BUY', 'ADD'):
                amt = dw * eqp
                p = pos.setdefault(r.symbol, dict(entry_date=r.date, shares=0.0, cost=0.0))
                p['shares'] += amt / px; p['cost'] += amt
            elif r.symbol in pos:
                p = pos[r.symbol]
                f = 1.0 if r.action == 'SELL' or float(r.weight_from) <= 0 else min(1.0, -dw / float(r.weight_from))
                sh, cost = p['shares'] * f, p['cost'] * f
                buy = cost / sh if sh else np.nan
                closed.append(dict(symbol=r.symbol, action=r.action, bought=p['entry_date'], buy_price=round(buy, 2),
                                   sold=r.date, sell_price=round(px, 2), pnl_pct=round((px / buy - 1) * 100, 2),
                                   pnl_rs=round(sh * px - cost), days=int(np.busday_count(p['entry_date'], r.date))))
                p['shares'] -= sh; p['cost'] -= cost
                if r.action == 'SELL' or p['shares'] <= 1e-9:
                    del pos[r.symbol]
        opn = []
        for s, p in pos.items():
            now = float(closes.get(s.lower(), np.nan))
            buy = p['cost'] / p['shares']
            val = p['shares'] * now if np.isfinite(now) else p['cost']
            opn.append(dict(symbol=s, bought=p['entry_date'], buy_price=round(buy, 2), now=round(now, 2),
                            pnl_pct=round((now / buy - 1) * 100, 2), invested=round(p['cost']), value=round(val),
                            pnl_rs=round(val - p['cost']), days=int(np.busday_count(p['entry_date'], as_of))))
        opn.sort(key=lambda x: -x['pnl_pct'])
        e1 = float(hist[k1].iloc[-1]) if len(hist) and k1 in hist else CAPITAL
        e2 = float(hist[k2].iloc[-1]) if len(hist) and k2 in hist else CAPITAL
        d1 = float(hist[k1].iloc[-1] - hist[k1].iloc[-2]) if len(hist) > 1 else e1 - CAPITAL
        d2 = float(hist[k2].iloc[-1] - hist[k2].iloc[-2]) if len(hist) > 1 else e2 - CAPITAL
        out[name] = dict(lines=[k1, k2], lev=lev, equity_1x=round(e1), equity_lev=round(e2), today_1x=round(d1),
                         today_lev=round(d2), invested=round(sum(p['invested'] for p in opn)),
                         open_pnl=round(sum(p['pnl_rs'] for p in opn)),
                         realised_pnl=round(sum(c['pnl_rs'] for c in closed)), open=opn, closed=closed[::-1])
    return out


# ------------------------------------------------------------------ main
def main():
    os.makedirs(FWD, exist_ok=True)
    hol = holidays()
    C, V = load_panel()
    nifty = load_nifty(C.index)
    last_ok = nifty.last_valid_index()
    note = ''
    if last_ok is None or last_ok < C.index[-1]:
        note = f'Nifty 50 close missing after {last_ok.date() if last_ok is not None else "?"}; days after it wait for the next run.'
    C, V, nifty = C.loc[:last_ok], V.loc[:last_ok], nifty.loc[:last_ok]
    S = signals(C, V, nifty, hol)
    idx = C.index

    sp = os.path.join(FWD, 'state.json')
    st = json.load(open(sp)) if os.path.exists(sp) else None
    if st is None:   # warm-up: run the slot sleeves from the first day with data, no P&L before START
        st = dict(start=str(START.date()), last_date=None, heldB={}, heldC={},
                  W={k: {} for k in LINES}, equity={k: CAPITAL for k in LINES}, peak={k: CAPITAL for k in LINES})
    last = pd.Timestamp(st['last_date']) if st['last_date'] else None
    new_days = [t for t in idx if last is None or t > last]

    hp = os.path.join(FWD, 'history.csv'); tp = os.path.join(FWD, 'trades.csv')
    hist_rows, trade_rows = [], []
    Rv = S['R']
    for t in new_days:
        closes = C.loc[t]
        heldB = slot_step(st['heldB'], S['EB'].loc[t], S['XB'].loc[t], S['RKB'].loc[t], closes)
        heldC = slot_step(st['heldC'], S['EC'].loc[t], S['XC'].loc[t], S['RKC'].loc[t], closes)
        st['heldB'], st['heldC'] = heldB, heldC
        wA = row_weights(S['WA'].loc[t])
        wB = {s: 1 / 15 for s in heldB}; wC = {s: 1 / 15 for s in heldC}
        mcm = {}
        for w in (wA, wB, wC):
            for s, x in w.items():
                mcm[s] = mcm.get(s, 0) + x / 3
        nmx = row_weights(S['W1'].loc[t])
        target = {'nmx_1x': nmx, 'nmx_lev': {s: w * NMX_LEV for s, w in nmx.items()},
                  'nmx5_1x': row_weights(S['W5'].loc[t]),
                  'nmx5_lev': {s: w * NMX_LEV for s, w in row_weights(S['W5'].loc[t]).items()},
                  'mcm_1x': mcm, 'mcm_lev': {s: w * MCM_LEV for s, w in mcm.items()}}
        if t >= START:
            Rt = Rv.loc[t].to_dict()
            row = {'date': str(t.date())}
            for k in LINES:
                prev = st['W'][k] if t > START else {}          # START: buy the book from cash
                ret = day_return(k, prev, target[k], Rt, t) if t > START else \
                    -sum(target[k].values()) * (cost_nmx(t) if k.startswith('nmx') else
                                                COST_MCM_CASH if k == 'mcm_1x' else COST_MCM_FUT)
                st['equity'][k] *= (1 + ret)
                st['peak'][k] = max(st['peak'][k], st['equity'][k])
                row[k] = round(st['equity'][k], 2)
            row.update(nmx_regime=int(bool(S['reg1'].loc[t])), mcm_regime=int(bool(S['reg2'].loc[t])),
                       nifty=round(float(nifty.loc[t]), 2), nmx_n=len(nmx), mcm_n=len(mcm))
            hist_rows.append(row)
            for strat, k in (('NMX top 10', 'nmx_1x'), ('NMX top 5', 'nmx5_1x'), ('MCM-3', 'mcm_1x')):
                prev = st['W'][k] if t > START else {}
                for s in sorted(set(prev) | set(target[k])):
                    a, b = prev.get(s, 0), target[k].get(s, 0)
                    if abs(a - b) > 1e-9:
                        act = 'BUY' if a == 0 else 'SELL' if b == 0 else ('ADD' if b > a else 'TRIM')
                        trade_rows.append(dict(date=str(t.date()), strategy=strat, symbol=s.upper(), action=act,
                                               weight_from=round(a, 4), weight_to=round(b, 4),
                                               close=round(float(closes.get(s, np.nan)), 2)))
        st['W'] = target
        st['last_date'] = str(t.date())

    if hist_rows:
        h = pd.DataFrame(hist_rows)
        h.to_csv(hp, mode='a', header=not os.path.exists(hp), index=False)
    if trade_rows:
        pd.DataFrame(trade_rows).to_csv(tp, mode='a', header=not os.path.exists(tp), index=False)
    json.dump(st, open(sp, 'w'), indent=1)

    # ---- latest.json for the dashboard
    t = pd.Timestamp(st['last_date'])
    closes = C.loc[t]

    def book(k):
        eq = st['equity'][k]
        rows = []
        for s, w in sorted(st['W'][k].items(), key=lambda x: -x[1]):
            px = float(closes.get(s, np.nan))
            rows.append(dict(symbol=s.upper(), weight=round(w, 4), rupees=round(w * eq), close=round(px, 2),
                             shares=int(w * eq // px) if np.isfinite(px) and px > 0 else None))
        return rows
    nxt = next_session(t, idx, hol)
    fri_next = nxt + pd.Timedelta(days=(4 - nxt.weekday()) % 7)
    sleeves = {'A_momentum_top20': sorted(s.upper() for s, w in row_weights(S['WA'].loc[t]).items()),
               'B_pullback_leaders': sorted(s.upper() for s in st['heldB']),
               'C_trend_template': sorted(s.upper() for s in st['heldC'])}
    latest = dict(
        as_of=str(t.date()), start=st['start'], started=bool(t >= START), capital_per_line=CAPITAL,
        lines={k: dict(label=LABEL[k], equity=round(st['equity'][k], 2),
                       ret_pct=round((st['equity'][k] / CAPITAL - 1) * 100, 2),
                       dd_pct=round((st['equity'][k] / st['peak'][k] - 1) * 100, 2),
                       exposure=round(sum(st['W'][k].values()), 3), book=book(k)) for k in LINES},
        nmx=dict(regime_on=bool(S['reg1'].loc[t]), nifty=round(float(nifty.loc[t]), 2),
                 sma50=round(float(nifty.rolling(50).mean().loc[t]), 2),
                 sma100=round(float(nifty.rolling(100).mean().loc[t]), 2),
                 next_rebalance=str(fri_next.date())),
        mcm=dict(regime_on=bool(S['reg2'].loc[t]), month_end_today=bool(S['me'].loc[t]), sleeves=sleeves),
        backtest=dict(nmx_1x='27.6% CAGR, max DD -19.4% (Apr 2013 - Nov 2026)',
                      nmx_lev='2.28x kept from NMX-15, not re-tested for 10 stocks',
                      nmx5_1x='30.7% CAGR, max DD -24.4% (Apr 2013 - Nov 2026)',
                      nmx5_lev='2.28x not backtested for 5 stocks (expect roughly 2x the 1x drawdowns)', mcm_1x='31.1% CAGR, max DD -28.3%',
                      mcm_lev='50% target at 1.51x futures (34.6% at 1x futures)'),
        note=note, updated_at=dt.datetime.now(IST).isoformat(timespec='seconds'))
    json.dump(latest, open(os.path.join(FWD, 'latest.json'), 'w'), indent=1)
    json.dump(dict(as_of=str(t.date()), books=build_ledger(closes, str(t.date()))),
              open(os.path.join(FWD, 'positions.json'), 'w'), indent=1)
    print(f"processed {len(new_days)} day(s) to {st['last_date']}; P&L days {len(hist_rows)}; trades {len(trade_rows)}")
    print({k: round(v) for k, v in st['equity'].items()}, note)


if __name__ == '__main__':
    main()
