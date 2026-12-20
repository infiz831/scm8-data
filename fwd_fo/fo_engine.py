"""NMX F&O paper test (separate from fwd/): NMX top 10 and top 5 traded as real NSE stock futures - whole lots, actual futures
prices and lot sizes, actual leverage. Paper only; nothing here places orders.

Set up 20 Dec 2026 at the user's request (NMX-15 Research Log - 20 Dec 2026 F&O paper test). Rules = NMX (fwd_engine.signals):
top-100 liquidity universe (month-end), score (R63+R126+R252)/sd63, Friday ranking, Nifty 50 above its 50- or 100-day average,
no stop. Changes for futures: only stocks with live stock futures that day; a stock in the F&O ban is not bought (next-ranked
instead); buys at that day's futures CLOSE, sells at the next session's futures OPEN (the NMX rule); near-month contract, rolled
at the close when <= 2 sessions remain (a new buy with <= 2 sessions left uses the next month).
Four lines:
  f5_1lot   top 5,  1 lot of each stock,            capital Rs 15 lakh
  f10_1lot  top 10, 1 lot of each stock,            capital Rs 44 lakh
  f5_eqm    top 5,  lots chosen so each stock blocks about Rs 5 lakh of margin (near-equal margin), capital Rs 50 lakh
  f10_eqm   top 10, same, about Rs 5 lakh margin per stock,                                    capital Rs 1 crore
Accounting: futures-style margin account. Equity = capital + daily mark-to-market (futures close) - charges; equity earns 6.5%
a year (collateral in a liquid fund). Margin used = lots x lot x price x NRML margin % (latest saved snapshot, fwd_fo/data/
margins.csv; 20% if missing) - an ESTIMATE. Charges: Paytm Money futures (Rs 20/order, STT 0.05% sell, NSE 0.00173%, SEBI
0.0001%, stamp 0.002% buy, GST 18%) + 0.03% slippage per side.
Usage: python fwd_fo/fo_engine.py [repo_root]"""
import json, os, sys, datetime as dt
import numpy as np, pandas as pd
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
sys.path.insert(0, os.path.join(ROOT, 'fwd'))
import fwd_engine as FE
FO = os.path.join(ROOT, 'fwd_fo'); DD = os.path.join(FO, 'data')
START = pd.Timestamp(os.environ.get('FO_START', '2026-12-21'))
OUT = os.environ.get('FO_OUT', FO)
RF = 0.065
LINES = {'f5_1lot': ('NMX F&O top 5 - 1 lot each', 5, None, 1_500_000.0),
         'f10_1lot': ('NMX F&O top 10 - 1 lot each', 10, None, 4_400_000.0),
         'f5_eqm': ('NMX F&O top 5 - near-equal margin', 5, 500_000.0, 5_000_000.0),
         'f10_eqm': ('NMX F&O top 10 - near-equal margin', 10, 500_000.0, 10_000_000.0)}
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

def charges(value, side):
    brok = 20.0; exch = value * 0.0000173; sebi = value * 0.000001
    stt = value * 0.0005 if side == 'S' else 0.0
    stamp = value * 0.00002 if side == 'B' else 0.0
    return brok + exch + sebi + stt + stamp + 0.18 * (brok + exch + sebi) + value * 0.0003

def load_fut():
    fs = [os.path.join(DD, f) for f in sorted(os.listdir(DD)) if f.startswith('fut_')]
    F = pd.concat([pd.read_csv(f) for f in fs]) if fs else pd.DataFrame(columns=['date', 'sym', 'expiry', 'open', 'close', 'settle', 'lot'])
    F['sym'] = F.sym.str.lower()
    F['close'] = F.close.where(F.close > 0, F.settle); F['open'] = F.open.where(F.open > 0, F.close)
    return F

def main():
    hol = FE.holidays()
    C, V = FE.load_panel()
    nifty = FE.load_nifty(C.index)
    F = load_fut()
    fdays = sorted(pd.to_datetime(F.date.unique()))
    if not fdays: print('no futures data yet'); return
    lastday = min(nifty.last_valid_index(), fdays[-1], C.index[-1])
    C, V, nifty = C.loc[:lastday], V.loc[:lastday], nifty.loc[:lastday]
    S = FE.signals(C, V, nifty, hol)
    idx = C.index
    blend, U1, reg1 = S['blend'], S['U1'], S['reg1']
    B = pd.read_csv(os.path.join(DD, 'ban.csv')) if os.path.exists(os.path.join(DD, 'ban.csv')) else pd.DataFrame(columns=['date', 'sym'])
    banned = {d: set(g.sym.str.lower()) for d, g in B.groupby('date')}
    M = pd.read_csv(os.path.join(DD, 'margins.csv')); M['symbol'] = M.symbol.str.lower()
    byday = {d: g for d, g in F.groupby('date')}
    allexp = sorted(F.expiry.unique())

    def sess_left(t, e):            # sessions after t up to and including expiry e
        e = pd.Timestamp(e)
        n = len([d for d in fdays if t < d <= e])
        d = max([t] + [x for x in fdays if x <= e])
        while d < e:                 # future sessions beyond the data
            d += pd.Timedelta(days=1)
            if d.weekday() < 5 and d not in hol: n += 1
        return n
    def mpct(sym, t):
        m = M[(M.symbol == sym) & (pd.to_datetime(M.date) <= max(t, pd.Timestamp(M.date.min())))]
        return float(m.sort_values('date').margin_pct.iloc[-1]) if len(m) else 20.0
    def contract(sym, t, avoid=None):
        g = byday.get(f"{t:%Y-%m-%d}")
        if g is None: return None
        g = g[g.sym == sym].sort_values('expiry')
        for r in g.itertuples():
            if avoid and r.expiry <= avoid: continue
            if sess_left(t, r.expiry) > 2: return r
        return None
    def price(sym, e, t, col):
        g = byday.get(f"{t:%Y-%m-%d}")
        if g is None: return np.nan
        x = g[(g.sym == sym) & (g.expiry == e)]
        return float(x[col].iloc[0]) if len(x) else np.nan

    sp = os.path.join(OUT, 'state.json'); os.makedirs(OUT, exist_ok=True)
    st = json.load(open(sp)) if os.path.exists(sp) else dict(start=str(START.date()), last_date=None,
         lines={k: dict(equity=v[3], pos={}, pending=[], fri_list=[]) for k, v in LINES.items()})
    last = pd.Timestamp(st['last_date']) if st['last_date'] else None
    days = [t for t in idx if t >= START and (last is None or t > last) and t in set(fdays)]
    hist, trades, closed = [], [], []
    prev_t = last
    for t in days:
        fri = t.weekday() == 4
        reg = bool(reg1.loc[t]); reg_prev = bool(reg1.shift(1).fillna(False).loc[t])
        fo_today = set(byday[f"{t:%Y-%m-%d}"].sym)
        ban_t = banned.get(f"{t:%Y-%m-%d}", set())
        sc = blend.loc[t].where(U1.loc[t]).dropna()
        sc = sc[[s in fo_today for s in sc.index]].sort_values(ascending=False)
        for k, (label, n, mtarget, cap) in LINES.items():
            L = st['lines'][k]; eq = L['equity']; pos = L['pos']
            # 1. pending sells at today's open
            for sym in list(L['pending']):
                if sym not in pos: continue
                p = pos[sym]; o = price(sym, p['expiry'], t, 'open')
                if not np.isfinite(o): o = p['last']
                val = p['lots'] * p['lot'] * o; ch = charges(val, 'S')
                eq += p['lots'] * p['lot'] * (o - p['last']) - ch
                pnl = p['lots'] * p['lot'] * (o - p['entry'])
                trades.append(dict(date=str(t.date()), line=k, sym=sym.upper(), side='SELL (open)', expiry=p['expiry'], lots=p['lots'], lot=p['lot'], price=o, charges=round(ch)))
                closed.append(dict(line=k, sym=sym.upper(), bought=p['bought'], buy_price=p['entry'], sold=str(t.date()), sell_price=o, lots=p['lots'], lot=p['lot'], pnl=round(pnl), pnl_after_fees=round(pnl - p['fees'] - ch)))
                del pos[sym]
            L['pending'] = []
            # 2. mark to market at today's close
            for sym, p in pos.items():
                c = price(sym, p['expiry'], t, 'close')
                if np.isfinite(c): eq += p['lots'] * p['lot'] * (c - p['last']); p['last'] = c
            # 3. interest on equity
            if prev_t is not None: eq *= (1 + RF) ** ((t - prev_t).days / 365)
            # 4. rolls at today's close
            for sym, p in list(pos.items()):
                if sess_left(t, p['expiry']) <= 2:
                    r = contract(sym, t, avoid=p['expiry'])
                    if r is None: continue
                    v1 = p['lots'] * p['lot'] * p['last']; v2 = p['lots'] * r.lot * r.close
                    ch = charges(v1, 'S') + charges(v2, 'B'); eq -= ch
                    trades.append(dict(date=str(t.date()), line=k, sym=sym.upper(), side=f"ROLL {p['expiry']} -> {r.expiry}", expiry=r.expiry, lots=p['lots'], lot=r.lot, price=r.close, charges=round(ch)))
                    p['entry'] += r.close - p['last']   # keep the trade's P&L continuous across the roll
                    p.update(expiry=r.expiry, lot=int(r.lot), last=float(r.close), fees=p['fees'] + ch)
            # 5. signals
            if fri: L['fri_list'] = list(sc.index[:n + 10])          # ranked list (spares for banned names)
            first = prev_t is None and not pos
            if first and not fri:                                    # first day: hold the last Friday's picks
                lf = [d for d in idx if d <= t and d.weekday() == 4][-1]
                fo_lf = set(byday.get(f"{lf:%Y-%m-%d}", pd.DataFrame(columns=['sym'])).sym) or fo_today
                s2 = blend.loc[lf].where(U1.loc[lf]).dropna()
                L['fri_list'] = list(s2[[x in fo_lf for x in s2.index]].sort_values(ascending=False).index[:n + 10])
            if not reg:
                L['pending'] = list(pos)
            elif fri or (reg and not reg_prev) or first:
                ranked = L['fri_list'] if L['fri_list'] else list(sc.index[:n + 10])
                if not L['fri_list']: L['fri_list'] = ranked
                target = ranked[:n]
                L['pending'] = [s for s in pos if s not in target]
                keep = [s for s in pos if s in target]
                want = [s for s in ranked if s not in pos]
                slots = n - len(keep); buys = []
                for s in want:
                    if len(buys) >= slots: break
                    if s in target and s not in ban_t: buys.append(s)
                for s in want:                                          # banned target names replaced by the next ranked
                    if len(buys) >= slots: break
                    if s not in target and s not in ban_t and s not in buys: buys.append(s)
                for s in buys:
                    r = contract(s, t)
                    if r is None: continue
                    mp = mpct(s, t)
                    lots = 1 if mtarget is None else max(1, int(round(mtarget / (r.lot * r.close * mp / 100))))
                    val = lots * r.lot * r.close; ch = charges(val, 'B'); eq -= ch
                    pos[s] = dict(expiry=r.expiry, lots=lots, lot=int(r.lot), entry=float(r.close), last=float(r.close), bought=str(t.date()), fees=ch)
                    trades.append(dict(date=str(t.date()), line=k, sym=s.upper(), side='BUY (close)', expiry=r.expiry, lots=lots, lot=int(r.lot), price=r.close, charges=round(ch)))
            L['equity'] = eq
            expo = sum(p['lots'] * p['lot'] * p['last'] for p in pos.values())
            marg = sum(p['lots'] * p['lot'] * p['last'] * mpct(s, t) / 100 for s, p in pos.items())
            hist.append(dict(date=str(t.date()), line=k, equity=round(eq), exposure=round(expo), leverage=round(expo / eq, 2) if eq > 0 else None,
                             margin_est=round(marg), margin_use=round(marg / eq, 3) if eq > 0 else None, positions=len(pos), regime_on=reg))
        st['last_date'] = str(t.date()); prev_t = t
    def app(name, rows):
        if not rows: return
        p = os.path.join(OUT, name); df = pd.DataFrame(rows)
        if os.path.exists(p): df = pd.concat([pd.read_csv(p), df])
        df.to_csv(p, index=False)
    app('history.csv', hist); app('trades.csv', trades); app('closed.csv', closed)
    json.dump(st, open(sp, 'w'), indent=1, default=str)
    H = pd.read_csv(os.path.join(OUT, 'history.csv')) if os.path.exists(os.path.join(OUT, 'history.csv')) else pd.DataFrame()
    lat = {'as_of': st['last_date'], 'start': str(START.date()), 'updated_at': dt.datetime.now(IST).isoformat(timespec='seconds'),
           'regime_on': bool(reg1.iloc[-1]), 'lines': {}}
    for k, (label, n, mt, cap) in LINES.items():
        L = st['lines'][k]; h = H[H.line == k].tail(1).to_dict('records') if len(H) else []
        lat['lines'][k] = dict(label=label, capital=cap, equity=round(L['equity']), ret_pct=round((L['equity'] / cap - 1) * 100, 2),
                               last=h[0] if h else None, pending_sells=[s.upper() for s in L['pending']],
                               open=[dict(sym=s.upper(), **{kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in p.items()},
                                          pnl=round(p['lots'] * p['lot'] * (p['last'] - p['entry']))) for s, p in L['pos'].items()])
    # ---- next buys / sells: what each line would trade if the latest ranking were the Friday ranking
    lastf = [d for d in fdays if d <= lastday][-1]
    fo_l = set(byday[f"{lastf:%Y-%m-%d}"].sym); ban_l = banned.get(f"{lastf:%Y-%m-%d}", set())
    started = st['last_date'] is not None
    if started:
        basis = lastf; kind = 'preview'
    else:
        basis = [d for d in idx if d <= lastday and d.weekday() == 4][-1]; kind = 'start'
    fo_b = set(byday.get(f"{basis:%Y-%m-%d}", pd.DataFrame(columns=['sym'])).sym) or fo_l
    sb = blend.loc[basis].where(U1.loc[basis]).dropna()
    rk = list(sb[[x in fo_b for x in sb.index]].sort_values(ascending=False).index)
    nxt_day = FE.next_session(lastday, idx, hol)
    while nxt_day.weekday() != 4 or nxt_day in hol:
        nxt_day = FE.next_session(nxt_day, idx, hol)
    lat['next'] = dict(kind=kind, basis=str(basis.date()), priced=str(lastf.date()), regime_on=bool(reg1.loc[lastday]),
                       start=str(START.date()), next_friday=str(nxt_day.date()), lines={})
    for k, (label, n, mt, cap) in LINES.items():
        pos = st['lines'][k]['pos']
        if not bool(reg1.loc[lastday]):
            lat['next']['lines'][k] = dict(buys=[], sells=[x.upper() for x in pos], keeps=[]); continue
        target = []
        for x in rk:
            if len(target) >= n: break
            if x not in ban_l: target.append(x)
        buys = []
        for x in target:
            if x in pos: continue
            r = contract(x, lastf)
            if r is None: continue
            m1 = r.lot * r.close * mpct(x, lastf) / 100
            lots = 1 if mt is None else max(1, int(round(mt / m1)))
            buys.append(dict(sym=x.upper(), rank=rk.index(x) + 1, expiry=r.expiry, lot=int(r.lot), price=float(r.close), lots=lots,
                             value=round(lots * r.lot * r.close), margin=round(lots * m1)))
        lat['next']['lines'][k] = dict(buys=buys, sells=[x.upper() for x in pos if x not in target],
                                       keeps=[x.upper() for x in pos if x in target],
                                       spare=[x.upper() for x in rk[:n + 3] if x not in target and x not in ban_l][:2],
                                       banned=[x.upper() for x in rk[:n + 3] if x in ban_l])
    fs = os.path.join(DD, 'status.json')
    lat['data_notes'] = json.load(open(fs)).get('notes', []) if os.path.exists(fs) else []
    lat['margin_snapshot'] = str(M.date.max())
    json.dump(lat, open(os.path.join(OUT, 'latest.json'), 'w'), indent=1, default=str)
    print({k: round(v['equity']) for k, v in st['lines'].items()}, 'as of', st['last_date'])

if __name__ == '__main__':
    main()
