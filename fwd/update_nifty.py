"""Appends the Nifty 50 closing value to fwd/nifty50.csv for every missing trading day (needed by NMX-15's regime).

Source: the official NSE Indices daily file ind_close_all_DDMMYYYY.csv (same file and fallback as scripts/update_pe.py).
History up to 13 Nov 2026 was copied from eod2_data ('nifty 50.csv').
Usage: python fwd/update_nifty.py [repo_root]
"""
import datetime as dt, io, json, os, sys, time
import pandas as pd, requests

ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
PATH = os.path.join(ROOT, 'fwd', 'nifty50.csv')
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36',
      'Accept': '*/*', 'Accept-Language': 'en-US,en;q=0.9'}
URLS = ['https://www.niftyindices.com/Daily_Snapshot/ind_close_all_{d:%d%m%Y}.csv',
        'https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv']


def fetch(day, s):
    last = None
    for u in URLS:
        for _ in range(2):
            try:
                r = s.get(u.format(d=day), timeout=30)
                if r.status_code == 200 and b'Index Name' in r.content[:200]:
                    df = pd.read_csv(io.BytesIO(r.content))
                    df.columns = [c.strip() for c in df.columns]
                    v = df.loc[df['Index Name'].astype(str).str.strip().str.lower() == 'nifty 50', 'Closing Index Value']
                    return float(pd.to_numeric(v, errors='coerce').iloc[0])
                if r.status_code == 404:
                    last = '404'; break
                last = f'HTTP {r.status_code}'
            except Exception as e:
                last = repr(e)
            time.sleep(3)
    return None if last == '404' else RuntimeError(last)


def main():
    n = pd.read_csv(PATH, parse_dates=['Date'])
    last = n['Date'].max().date()
    hol = {dt.datetime.strptime(k, '%d-%b-%Y').date()
           for k in json.load(open(os.path.join(ROOT, 'data', 'meta.json'))).get('holidays', {})}
    now = dt.datetime.now(IST)
    end = now.date() if now.hour >= 18 else now.date() - dt.timedelta(days=1)
    s = requests.Session(); s.headers.update(UA)
    added, day = [], last + dt.timedelta(days=1)
    while day <= end:
        if day.weekday() < 5 and day not in hol:
            v = fetch(day, s)
            if isinstance(v, Exception):
                print(f'Nifty download failed for {day}: {v}'); break
            if v is not None:
                added.append(dict(Date=pd.Timestamp(day), Close=v))
        day += dt.timedelta(days=1)
    if added:
        n = pd.concat([n, pd.DataFrame(added)]).drop_duplicates('Date', keep='last').sort_values('Date')
        n.to_csv(PATH, index=False, date_format='%Y-%m-%d')
    print('Nifty 50 added:', [str(a['Date'].date()) for a in added])


if __name__ == '__main__':
    main()
