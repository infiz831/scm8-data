"""Forward (paper) test of NMX and MCM-3 - runs in GitHub Actions after the daily NSE data job.

Paper only. Nothing here places orders. Buy/sell RULES are copied from the original backtest code
(NMX-15: nmx15_code/final.py + sim.py; MCM-3: seg_code/validate_seg.py + simseg.py, the 'COMBO' blend).

ACCOUNTING (changed 4 Dec 2026 at the user's request): like a real account. Shares are fixed from the buy
until the sell; nothing is topped up or trimmed between trades (the original papers re-set every stock to an
equal weight every day, at no cost). A new buy gets the slot's share of current value (value x leverage / slots),
capped by what is free. MCM-3 keeps a separate lot for each part (A momentum, B dip-in-leader, C breakout);
a stock held by two parts has two lots, and each part sells only its own lot.

Six paper lines, Rs 10 lakh each, bought from cash at the close of START (30 Nov 2026):
  NMX top 10 1x / 2.28x, NMX top 5 1x / 2.28x   stock-futures costs; futures-style margin account
  MCM-3 1x cash                                  delivery costs; unused cash earns 6.5%
  MCM-3 1.51x futures                            stock-futures costs; futures-style margin account
Futures-style lines: the account is margin cash; each day's price change on the stocks is added to it,
cash earns 6.5% a year and the futures premium costs (6.5% - 1.2%) a year on the stock value held (as the papers).

Data limits (data/daily has Date, Close, Volume only): every trade at the day's close; no circuit-lock check.
State in fwd/state.json; past days are never recomputed.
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
# line -> (book, leverage, futures-style?)
LINE_CFG = {'nmx_1x': ('NMX top 10', 1.0, True), 'nmx_lev': ('NMX top 10', NMX_LEV, True),
            'nmx5_1x': ('NMX top 5', 1.0, True), 'nmx5_lev': ('NMX top 5', NMX_LEV, True),
            'mcm_1x': ('MCM-3', 1.0, False), 'mcm_lev': ('MCM-3', MCM_LEV, True),
            'mcmx3_1x': ('MCM-3 x3', 1.0, False)}
# MCM-3 x3 (added 4 Dec 2026, user choice after the 4 Dec MCM-3 test): 1 stock per part, the three parts must hold
# DIFFERENT stocks (a part skips names another part holds and takes its next-ranked one), -10% stop on the close
# vs the buy price -> sold at the next day's close; that part may not re-buy the stock until the next month-end.
X3_START = pd.Timestamp('2026-12-07')
X3_STOP = 0.10
LINE_SLOTS = {'mcmx3_1x': {'A': 3, 'B': 3, 'C': 3}}   # each part = value / 3
LINES = list(LINE_CFG)
LABEL = {'nmx_1x': 'NMX top 10, 1x', 'nmx_lev': f'NMX top 10, {NMX_LEV}x', 'nmx5_1x': 'NMX top 5, 1x',
         'nmx5_lev': f'NMX top 5, {NMX_LEV}x', 'mcm_1x': 'MCM-3 1x cash', 'mcm_lev': f'MCM-3 {MCM_LEV}x futures',
         'mcmx3_1x': 'MCM-3 x3 (3 stocks, 10% stop)'}
BOOKS = [('NMX top 10', 'nmx_1x', 'nmx_lev', NMX_LEV), ('NMX top 5', 'nmx5_1x', 'nmx5_lev', NMX_LEV),
         ('MCM-3', 'mcm_1x', 'mcm_lev', MCM_LEV), ('MCM-3 x3', 'mcmx3_1x', None, 1.0)]
BOOK_START = {'MCM-3 x3': X3_START}
PART = {'N': 'NMX', 'A': 'A momentum', 'B': 'B dip in leader', 'C': 'C breakout'}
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


# ------------------------------------------------------------------ costs (same rates as the papers)
def cost_nmx(t):                          # sim.cost_sched: futures STT/2 + 0.5 bp + 3 bp slippage, one way
    stt = 0.0005 if t >= pd.Timestamp('2026-04-01') else 0.0002 if t >= pd.Timestamp('2024-10-01') else 0.000125
    return stt / 2 + 0.00005 + 0.0003


COST_MCM_CASH = 0.001 + 0.000075 + 0.00004 + 0.0015     # simseg.cost_side('mid')
COST_MCM_FUT = 0.0003 + 0.00005 + 0.0010                 # validate_seg futures route


def side_cost(line, t):
    if line.startswith('nmx'):
        return cost_nmx(t)
    return COST_MCM_CASH if line in ('mcm_1x', 'mcmx3_1x') else COST_MCM_FUT


def row_set(row):
    return [s for s, w in row.items() if w > 0]


# ------------------------------------------------------------------ one paper account
def new_acct():
    return dict(cash=CAPITAL, lots={}, peak=CAPITAL)


def value(a, fut):
    notional = sum(l['sh'] * l['px'] for l in a['lots'].values())
    return a['cash'] if fut else a['cash'] + notional, notional


def step_account(line, a, t, closes, targets, ranks, first_day, trade_log, closed_log, record):
    """targets: {part: [symbols to hold]}; slot sizes: NMX 1/n, MCM parts A 1/60, B and C 1/45 of value x lev."""
    book, lev, fut = LINE_CFG[line]
    c = side_cost(line, t)
    # 1) interest and mark to market at today's close
    if not first_day:
        _, notional = value(a, fut)
        if fut:
            a['cash'] += a['cash'] * RF / 252 - notional * (RF - 0.012) / 252
        else:
            a['cash'] *= 1 + (RF if a['cash'] > 0 else 0.14) / 252
        for l in a['lots'].values():
            px = closes.get(l['s'], np.nan)
            if np.isfinite(px):
                if fut:
                    a['cash'] += l['sh'] * (px - l['px'])
                l['px'] = float(px)
    # 2) sells: lots whose part no longer wants the stock
    for key in list(a['lots']):
        l = a['lots'][key]
        if l['s'] in targets.get(l['part'], ()):
            continue
        px = l['px']; gross = l['sh'] * px; fee = gross * c
        a['cash'] += (0.0 if fut else gross) - fee   # futures-style: P&L already added to cash daily (fixed 15 Dec 2026: was added twice at the sale)
        if record:
            pnl = l['sh'] * (px - l['buy_px']) - fee - l['fee']
            closed_log.append(dict(strategy=book, part=PART[l['part']], symbol=l['s'].upper(), bought=l['date'],
                                   buy_price=round(l['buy_px'], 2), sold=str(t.date()), sell_price=round(px, 2),
                                   shares=round(l['sh'], 3), pnl_rs=round(pnl), pnl_pct=round(pnl / (l['sh'] * l['buy_px']) * 100, 2),
                                   days=int(np.busday_count(l['date'], str(t.date()))), why='rule'))
            trade_log.append(dict(date=str(t.date()), strategy=book, part=PART[l['part']], symbol=l['s'].upper(),
                                  action='SELL', shares=round(l['sh'], 3), price=round(px, 2), value=round(gross)))
        del a['lots'][key]
    # 3) buys: new names in each part, in rank order, slot = value x lev / slots, capped by what is free
    eq, notional = value(a, fut)
    slots = LINE_SLOTS.get(line, {'N': None, 'A': 60, 'B': 45, 'C': 45})
    for part, syms in targets.items():
        n = slots[part] or max(len(syms), 1)
        if part == 'N':
            n = NMX_N if book == 'NMX top 10' else NMX5_N
        held = {l['s'] for l in a['lots'].values() if l['part'] == part}
        todo = sorted([s for s in syms if s not in held], key=lambda s: -np.nan_to_num(ranks.get(part, {}).get(s, np.nan), nan=-1e18))
        for s in todo:
            px = closes.get(s, np.nan)
            if not np.isfinite(px) or px <= 0:
                continue
            want = eq * lev / n
            free = (eq * lev - notional) if fut else a['cash']
            amt = min(want, free / (1 + c))
            if amt < 0.01 * want:
                continue
            fee = amt * c
            a['lots'][f'{part}|{s}'] = dict(s=s, part=part, sh=amt / px, buy_px=float(px), px=float(px),
                                            date=str(t.date()), fee=fee)
            a['cash'] -= fee if fut else amt + fee
            notional += amt
            if record:
                trade_log.append(dict(date=str(t.date()), strategy=book, part=PART[part], symbol=s.upper(),
                                      action='BUY', shares=round(amt / px, 3), price=round(float(px), 2), value=round(amt)))
    eq, _ = value(a, fut)
    a['peak'] = max(a['peak'], eq)
    return eq


# ------------------------------------------------------------------ MCM-3 x3: 1 different stock per part + stop
def x3_step(x, t, S, closes, stopped):
    if S['me'].loc[t]:
        x['block'] = {'A': [], 'B': [], 'C': []}
        other = set(x['heldB']) | set(x['heldC'])
        b = S['blend'].loc[t].where(S['U'].loc[t]).dropna().sort_values(ascending=False)
        x['listA'] = [s for s in b.index if s not in other][:1]
    for part, s in stopped:
        x['block'][part].append(s)
        if part in ('B', 'C') and s in x['held' + part]:
            x['held' + part].remove(s)
    for part, E, X, RK in (('B', S['EB'], S['XB'], S['blend']), ('C', S['EC'], S['XC'], S['RKC'])):
        held = x['held' + part]
        xr = X.loc[t]
        held[:] = [s for s in held if not bool(xr.get(s, False)) and np.isfinite(closes.get(s, np.nan))]
        if not held:
            taken = set(x['listA']) | set(x['heldB']) | set(x['heldC'])
            e = E.loc[t]
            cand = [s for s in e.index[e.values] if s not in x['block'][part] and s not in taken]
            rk = RK.loc[t]
            cand.sort(key=lambda s: -np.nan_to_num(rk.get(s, np.nan), nan=-1e18))
            held.extend(cand[:1])
    on = bool(S['reg2'].loc[t])
    return {'A': [s for s in x['listA'] if s not in x['block']['A']] if on else [],
            'B': list(x['heldB']), 'C': list(x['heldC'])}


def stop_sells(line, a, t, closes, trade_log, closed_log):
    book = LINE_CFG[line][0]; c = side_cost(line, t); out = []
    for key in a.get('pend', []):
        if key not in a['lots']:
            continue
        l = a['lots'].pop(key)
        px = closes.get(l['s'], l['px']); gross = l['sh'] * px; fee = gross * c
        a['cash'] += gross - fee
        pnl = l['sh'] * (px - l['buy_px']) - fee - l['fee']
        closed_log.append(dict(strategy=book, part=PART[l['part']], symbol=l['s'].upper(), bought=l['date'],
                               buy_price=round(l['buy_px'], 2), sold=str(t.date()), sell_price=round(px, 2),
                               shares=round(l['sh'], 3), pnl_rs=round(pnl), pnl_pct=round(pnl / (l['sh'] * l['buy_px']) * 100, 2),
                               days=int(np.busday_count(l['date'], str(t.date()))), why='stop'))
        trade_log.append(dict(date=str(t.date()), strategy=book, part=PART[l['part']], symbol=l['s'].upper(),
                              action='SELL (stop)', shares=round(l['sh'], 3), price=round(px, 2), value=round(gross)))
        out.append((l['part'], l['s']))
    a['pend'] = []
    return out


def mark_stops(a, t):
    a['pend'] = [k for k, l in a['lots'].items() if l['date'] < str(t.date()) and l['px'] <= (1 - X3_STOP) * l['buy_px']]


# ------------------------------------------------------------------ ledger for the dashboard
def build_positions(st, hist, closed, as_of):
    out = {}
    for name, k1, k2, lev in BOOKS:
        a = st['acct'][k1]; fut = LINE_CFG[k1][2]
        agg = {}
        for l in a['lots'].values():
            g = agg.setdefault(l['s'], dict(sh=0.0, cost=0.0, now=l['px'], date=l['date'], parts=[]))
            g['sh'] += l['sh']; g['cost'] += l['sh'] * l['buy_px']; g['date'] = min(g['date'], l['date'])
            g['parts'].append(l['part'])
        opn = []
        for s, g in agg.items():
            buy = g['cost'] / g['sh']; val = g['sh'] * g['now']
            opn.append(dict(symbol=s.upper(), parts=''.join(sorted(g['parts'])) if name.startswith('MCM') else '',
                            bought=g['date'], buy_price=round(buy, 2), now=round(g['now'], 2), shares=round(g['sh'], 2),
                            pnl_pct=round((g['now'] / buy - 1) * 100, 2), invested=round(g['cost']), value=round(val),
                            pnl_rs=round(val - g['cost']), days=int(np.busday_count(g['date'], as_of))))
        opn.sort(key=lambda x: -x['pnl_pct'])
        cl = [c for c in closed if c['strategy'] == name][::-1]
        ok = lambda v: v is not None and np.isfinite(v)
        e1 = st['equity'][k1]; e2 = st['equity'][k2] if k2 else None
        h1 = [r[k1] for r in hist if ok(r.get(k1))]; h2 = [r[k2] for r in hist if k2 and ok(r.get(k2))]
        out[name] = dict(lines=[k1, k2] if k2 else [k1], lev=lev, equity_1x=round(e1),
                         equity_lev=round(e2) if k2 else None, start=str(BOOK_START.get(name, START).date()),
                         today_1x=round(h1[-1] - (h1[-2] if len(h1) > 1 else CAPITAL)) if h1 else 0,
                         today_lev=(round(h2[-1] - (h2[-2] if len(h2) > 1 else CAPITAL)) if h2 else 0) if k2 else None,
                         stops=sum(1 for c in cl if c.get('why') == 'stop'),
                         invested=round(sum(p['invested'] for p in opn)), open_fees=round(sum(l['fee'] for l in a['lots'].values())), open_pnl=round(sum(p['pnl_rs'] for p in opn)),
                         realised_pnl=round(sum(c['pnl_rs'] for c in cl)),
                         cash=round(e1 - sum(p['value'] for p in opn)) if not fut else None,
                         open=opn, closed=cl)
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
    if st is None or st.get('method') != 'shares':   # warm-up slot sleeves from the first day; P&L from START
        st = dict(method='shares', start=str(START.date()), last_date=None, heldB={}, heldC={},
                  acct={k: new_acct() for k in LINES}, equity={k: CAPITAL for k in LINES})
    last = pd.Timestamp(st['last_date']) if st['last_date'] else None
    new_days = [t for t in idx if last is None or t > last]
    if 'x3' not in st:   # new MCM-3 x3 part-state: warm up over all days already processed (no account before X3_START)
        st['x3'] = dict(listA=[], heldB=[], heldC=[], block={'A': [], 'B': [], 'C': []})
        for t in idx:
            if last is None or t > last:
                break
            x3_step(st['x3'], t, S, C.loc[t], [])
    for k in LINES:
        st['acct'].setdefault(k, new_acct()); st['equity'].setdefault(k, CAPITAL)

    hp, tp, cp = (os.path.join(FWD, f) for f in ('history.csv', 'trades.csv', 'closed.csv'))
    hist_rows, trade_rows, closed_rows = [], [], []
    for t in new_days:
        closes = C.loc[t]
        st['heldB'] = slot_step(st['heldB'], S['EB'].loc[t], S['XB'].loc[t], S['RKB'].loc[t], closes)
        st['heldC'] = slot_step(st['heldC'], S['EC'].loc[t], S['XC'].loc[t], S['RKC'].loc[t], closes)
        st['last_date'] = str(t.date())
        closed_d = {k: float(v) for k, v in closes.items() if np.isfinite(v)}
        x3_live = t >= X3_START
        stopped = stop_sells('mcmx3_1x', st['acct']['mcmx3_1x'], t, closed_d, trade_rows, closed_rows) if x3_live else []
        tg_x3 = x3_step(st['x3'], t, S, closes, stopped)
        if t < START:
            continue
        rk_nmx = (-S['blend'].loc[t]).rank().mul(-1).to_dict()       # higher momentum first
        rkA = S['blend'].loc[t].to_dict()
        tg = {'nmx_1x': {'N': row_set(S['W1'].loc[t])}, 'nmx5_1x': {'N': row_set(S['W5'].loc[t])},
              'mcm_1x': {'A': row_set(S['WA'].loc[t]), 'B': list(st['heldB']), 'C': list(st['heldC'])}}
        tg['nmx_lev'], tg['nmx5_lev'], tg['mcm_lev'] = tg['nmx_1x'], tg['nmx5_1x'], tg['mcm_1x']
        tg['mcmx3_1x'] = tg_x3
        ranks = {'N': rkA, 'A': rkA, 'B': S['RKB'].loc[t].to_dict(), 'C': S['RKC'].loc[t].to_dict()}
        row = {'date': str(t.date())}
        for k in LINES:
            if k == 'mcmx3_1x' and not x3_live:
                row[k] = None
                continue
            first = t == (X3_START if k == 'mcmx3_1x' else START)
            st['equity'][k] = step_account(k, st['acct'][k], t, closed_d, tg[k], ranks, first,
                                           trade_rows, closed_rows, record=k in ('nmx_1x', 'nmx5_1x', 'mcm_1x', 'mcmx3_1x'))
            if k == 'mcmx3_1x':
                mark_stops(st['acct'][k], t)
            row[k] = round(st['equity'][k], 2)
        row.update(nmx_regime=int(bool(S['reg1'].loc[t])), mcm_regime=int(bool(S['reg2'].loc[t])),
                   nifty=round(float(nifty.loc[t]), 2), nmx_n=len(tg['nmx_1x']['N']),
                   mcm_n=len({l['s'] for l in st['acct']['mcm_1x']['lots'].values()}))
        hist_rows.append(row)

    for path, rows in ((hp, hist_rows), (tp, trade_rows), (cp, closed_rows)):   # full rewrite: new columns allowed
        if rows:
            old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(path, index=False)
    json.dump(st, open(sp, 'w'), indent=1)

    t = pd.Timestamp(st['last_date'])
    hist = pd.read_csv(hp).to_dict('records') if os.path.exists(hp) else []
    closed = pd.read_csv(cp).astype(object).where(lambda d: d.notna(), None).to_dict('records') if os.path.exists(cp) else []
    hist = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in hist]
    pos = build_positions(st, hist, closed, str(t.date())) if hist else {}
    nxt = next_session(t, idx, hol)
    fri_next = nxt + pd.Timedelta(days=(4 - nxt.weekday()) % 7)
    latest = dict(
        as_of=str(t.date()), start=st['start'], started=bool(t >= START), capital_per_line=CAPITAL, method='shares',
        lines={k: dict(label=LABEL[k], equity=round(st['equity'][k], 2),
                       ret_pct=round((st['equity'][k] / CAPITAL - 1) * 100, 2),
                       dd_pct=round((st['equity'][k] / st['acct'][k]['peak'] - 1) * 100, 2), book=[]) for k in LINES},
        nmx=dict(regime_on=bool(S['reg1'].loc[t]), nifty=round(float(nifty.loc[t]), 2),
                 sma50=round(float(nifty.rolling(50).mean().loc[t]), 2),
                 sma100=round(float(nifty.rolling(100).mean().loc[t]), 2), next_rebalance=str(fri_next.date())),
        mcm=dict(regime_on=bool(S['reg2'].loc[t]), month_end_today=bool(S['me'].loc[t])),
        note=note, updated_at=dt.datetime.now(IST).isoformat(timespec='seconds'))
    json.dump(latest, open(os.path.join(FWD, 'latest.json'), 'w'), indent=1)
    json.dump(dict(as_of=str(t.date()), books=pos), open(os.path.join(FWD, 'positions.json'), 'w'), indent=1)
    print(f"processed {len(new_days)} day(s) to {st['last_date']}; trades {len(trade_rows)}; closed {len(closed_rows)}")
    print({k: round(v) for k, v in st['equity'].items()}, note)


if __name__ == '__main__':
    main()
