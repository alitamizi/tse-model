import sys, os, numpy as np, pandas as pd
sys.argv=[sys.argv[0]]+sys.argv[1:]
day=sys.argv[1]
import live
import glob, io, lzma, zlib
AR = 'live_state/tse-data/archive'
def read_arch(path):
    """read an archive csv (.xz, or .gz that may be damaged: bad members are skipped)"""
    raw = open(path, 'rb').read()
    if path.endswith('.xz'): return pd.read_csv(io.BytesIO(lzma.decompress(raw)))
    out, pos = [], 0
    while pos < len(raw):
        d = zlib.decompressobj(31)
        try:
            c = d.decompress(raw[pos:])
            if not d.eof: raise zlib.error('trunc')
            out.append(c); pos = len(raw) - len(d.unused_data); continue
        except zlib.error: pass
        nxt = raw.find(b'\x1f\x8b\x08', pos + 1)
        if nxt < 0: break
        pos = nxt
    return pd.read_csv(io.BytesIO(b''.join(out)), on_bad_lines='skip')
main = [p for p in (f'{AR}/{day}.csv.xz', f'{AR}/{day}.csv.gz') if os.path.exists(p)][0]
a = read_arch(main)
a=a.sort_values('زمان دریافت').groupby('insCode').last().reset_index()
sp = f'{AR}/{day}_static.csv.xz'
if not os.path.exists(sp):   # static is written at the end of the day; use the nearest earlier one (share counts change rarely)
    prev = sorted(p for p in glob.glob(f'{AR}/*_static.csv.xz') if os.path.basename(p)[:10] < day)
    sp = prev[-1]; print('static fallback', os.path.basename(sp))
st = read_arch(sp).drop(columns=['نماد'])
s=a.merge(st,on='insCode',how='left')
s['زمان آخرین معامله']=day+'T'+s['زمان آخرین معامله'].astype(str)+'+03:30'
v=lambda c: pd.to_numeric(s[c],errors='coerce')
avg=v('ارزش معاملات')/v('حجم معاملات')
s['قدرت خریدار حقیقی']=(v('حجم خرید حقیقی')/v('تعداد خرید حقیقی'))/(v('حجم فروش حقیقی')/v('تعداد فروش حقیقی'))
s['ورود پول حقیقی']=(v('حجم خرید حقیقی')-v('حجم فروش حقیقی'))*avg
s['سرانه خرید حقیقی']=v('حجم خرید حقیقی')*avg/v('تعداد خرید حقیقی')
s['سرانه فروش حقیقی']=v('حجم فروش حقیقی')*avg/v('تعداد فروش حقیقی')
s['ارزش بازار']=v('تعداد سهام')*v('قیمت پایانی')
s=live.prep_snap(s)
X,N=live.load_daily()
d,add,adj=live.append_day(s,X,N)
print(d,add,adj)
if add:
    os.replace('panel.pkl','live_state/panel_prev.pkl'); pd.to_pickle((X,N),'panel.pkl')
