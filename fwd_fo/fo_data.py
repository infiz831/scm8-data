"""NMX F&O paper test - data step (runs in GitHub Actions after "NSE daily update").
Downloads for every trading day since the last saved one:
  - NSE F&O bhavcopy (UDiFF): stock futures only -> fwd_fo/data/fut_<YYYY-MM>.csv.gz (date, sym, expiry, open, close, settle, lot)
  - NSE F&O ban list fo_secban_<DDMMYYYY>.csv -> fwd_fo/data/ban.csv (date, sym)
  - Futures margin % (NRML) from Zerodha's public futures margin page -> fwd_fo/data/margins.csv (latest snapshot kept per date);
    if the page cannot be read, the last saved snapshot stays in use (seeded 20 Dec 2026).
Paper only; nothing here trades. Usage: python fwd_fo/fo_data.py [repo_root]"""
import io, json, os, sys, time, zipfile, datetime as dt
import pandas as pd, requests
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
D = os.path.join(ROOT, 'fwd_fo', 'data'); os.makedirs(D, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
      "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}
FIRST = pd.Timestamp(os.environ.get('FO_FIRST', '2026-11-02'))   # history kept from here (lot sizes, contracts)

def sessions():
    n = pd.read_csv(os.path.join(ROOT, 'fwd', 'nifty50.csv'), parse_dates=['Date'])
    return sorted(d for d in n.Date.drop_duplicates() if d >= FIRST)

def saved():
    out = set()
    for f in os.listdir(D):
        if f.startswith('fut_') and f.endswith('.csv.gz'):
            out |= set(pd.read_csv(os.path.join(D, f), usecols=['date']).date.unique())
    return out

def get(s, url):
    for k in range(3):
        try:
            r = s.get(url, timeout=40)
            if r.status_code == 200 and len(r.content) > 200: return r
        except Exception: pass
        time.sleep(2 * (k + 1))
    return None

def bhav(s, d):
    r = get(s, f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
    if r is None: return None
    z = zipfile.ZipFile(io.BytesIO(r.content)); x = pd.read_csv(z.open(z.namelist()[0]))
    x = x[x.FinInstrmTp.astype(str).str.strip() == 'STF']
    return pd.DataFrame({'date': f"{d:%Y-%m-%d}", 'sym': x.TckrSymb.astype(str).str.strip(),
                         'expiry': pd.to_datetime(x.XpryDt).dt.strftime('%Y-%m-%d'), 'open': x.OpnPric, 'close': x.ClsPric,
                         'settle': x.SttlmPric, 'lot': x.NewBrdLotQty, 'oi': x.OpnIntrst})

def ban(s, d):
    r = None
    for k in range(3):
        try:
            r = s.get(f"https://nsearchives.nseindia.com/archives/fo/sec_ban/fo_secban_{d:%d%m%Y}.csv", timeout=40)
            if r.status_code == 200: break
        except Exception: r = None
        time.sleep(2)
    if r is None or r.status_code != 200: return None
    rows = [l.split(',') for l in r.text.splitlines()[1:] if l.strip()]
    return [x[1].strip() for x in rows if len(x) > 1]

def margins(s):
    try:
        r = s.get("https://zerodha.com/margin-calculator/Futures/", timeout=40, headers={"User-Agent": UA["User-Agent"]})
        if r.status_code != 200: return None, f"HTTP {r.status_code}"
        tabs = pd.read_html(io.StringIO(r.text))
        for t in tabs:
            if len(t) < 100: continue
            t = t.astype(str)
            pc = max(t.columns, key=lambda c: t[c].str.contains('%').mean())
            if t[pc].str.contains('%').mean() < 0.5: continue
            sym = t[t.columns[0]].str.split().str[0].str.upper()
            out = pd.DataFrame({'symbol': sym, 'margin_pct': pd.to_numeric(t[pc].str.extract(r'([0-9.]+)\s*%')[0], errors='coerce')})
            out = out.dropna().drop_duplicates('symbol')
            if len(out) > 100: return out, 'ok'
        return None, 'table not found'
    except Exception as e:
        return None, f'error {e.__class__.__name__}'

def main():
    s = requests.Session(); s.headers.update(UA)
    try: s.get("https://www.nseindia.com/", timeout=20)
    except Exception: pass
    have = saved(); notes = []
    bp = os.path.join(D, 'ban.csv'); B = pd.read_csv(bp) if os.path.exists(bp) else pd.DataFrame(columns=['date', 'sym'])
    bd = os.path.join(D, 'ban_days.txt'); bdays = set(open(bd).read().split()) if os.path.exists(bd) else set()
    for d in sessions():
        ds = f"{d:%Y-%m-%d}"
        if ds not in bdays:
            b = ban(s, d)
            if b is not None:
                B = pd.concat([B[B.date != ds], pd.DataFrame({'date': ds, 'sym': b})]); bdays.add(ds)
        if ds in have: continue
        x = bhav(s, d)
        if x is None or x.empty: notes.append(f'no F&O bhavcopy for {ds}'); continue
        f = os.path.join(D, f"fut_{d:%Y-%m}.csv.gz")
        old = pd.read_csv(f) if os.path.exists(f) else None
        pd.concat([old, x]).drop_duplicates(['date', 'sym', 'expiry']).to_csv(f, index=False, compression='gzip')
        time.sleep(0.5)
    B.to_csv(bp, index=False); open(bd, 'w').write('\n'.join(sorted(bdays)))
    miss = [f"{d:%Y-%m-%d}" for d in sessions() if f"{d:%Y-%m-%d}" not in bdays]
    if miss: notes.append(f'ban list not read for {len(miss)} day(s), last {miss[-1]}')
    m, why = margins(s)
    mp = os.path.join(D, 'margins.csv'); M = pd.read_csv(mp)
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime('%Y-%m-%d')
    if m is not None:
        M = pd.concat([M[M.date != today], m.assign(date=today, source='zerodha NRML page')]); M.to_csv(mp, index=False)
    else: notes.append(f'margin page not read ({why}); using snapshot of {M.date.max()}')
    json.dump({'notes': notes, 'updated_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).isoformat(timespec='seconds')}, open(os.path.join(D, 'status.json'), 'w'), indent=1)
    print('saved days', len(saved()), '| notes', notes)

if __name__ == '__main__':
    main()
