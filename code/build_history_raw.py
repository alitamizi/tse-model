"""Build/extend history/<symbol>.zip from the raw (unadjusted) daily history the bot publishes in tse-data/history_raw/.

- New symbol (no zip yet): build the full file from its first trading day. Prices are adjusted like the panel does
  (when a day's reference price differs from the previous close by more than 0.3%, every earlier price is multiplied by
  the ratio). Columns bp / net / mcap are not available for these rows and stay empty.
- Every symbol that has a raw file gets the extra column 'پایانی تعدیل‌نشده' (official unadjusted closing price) filled by date.
Usage: python3 build_history_raw.py [raw_dir] [--dry]
"""
import os, sys, io, glob, json, lzma, zipfile, datetime
import pandas as pd
REPO = os.environ.get('TSE_MODEL_REPO', '/home/claude/tse-model')
HIST = os.path.join(REPO, 'history')
RAWDIR = '/home/claude/tse-data/history_raw'
NEW = 'پایانی تعدیل‌نشده'
HEAD13 = ['تاریخ میلادی', 'تاریخ شمسی', 'اولین', 'بیشترین', 'کمترین', 'پایانی', 'آخرین', 'حجم', 'ارزش (ریال)',
          'تعداد معاملات', 'قدرت خریدار حقیقی', 'ورود پول حقیقی (ریال)', 'ارزش بازار (ریال)']
TOL = 0.003


def g2j(d):
    gy, gm, gd = d.year, d.month, d.day
    gdm = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400 + gd + gdm[gm - 1]
    jy = -1595 + 33 * (days // 12053); days %= 12053
    jy += 4 * (days // 1461); days %= 1461
    if days > 365:
        jy += (days - 1) // 365; days = (days - 1) % 365
    jm, jd = (1 + days // 31, 1 + days % 31) if days < 186 else (7 + (days - 186) // 30, 1 + (days - 186) % 30)
    return f'{jy}-{jm:02d}-{jd:02d}'


def name_of(sym):
    return str(sym).replace('‌', ' ').replace('ي', 'ی').replace('ك', 'ک').strip()


def adjusted(raw):
    """raw: DataFrame sorted by date with first,max,min,close,last,yesterday,... -> adjusted price columns"""
    n = len(raw)
    f = [1.0] * n
    cum = 1.0
    for i in range(n - 1, -1, -1):
        f[i] = cum
        if i > 0:
            prev = float(raw['close'].iloc[i - 1])
            y = float(raw['yesterday'].iloc[i])
            if prev > 0 and y > 0 and abs(y / prev - 1) > TOL:
                cum *= y / prev
    out = raw.copy()
    for c in ('first', 'max', 'min', 'close', 'last'):
        out[c] = (raw[c] * pd.Series(f, index=raw.index)).round(3)
    return out


def write_zip(path, name, header, lines):
    data = ('﻿' + header + '\n' + '\n'.join(lines) + '\n').encode('utf-8')
    tmp = path + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, data)
    os.replace(tmp, path)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    raw_dir = args[0] if args else RAWDIR
    dry = '--dry' in sys.argv
    idx = json.load(open(os.path.join(raw_dir, 'index.json'), encoding='utf-8'))
    existing = {os.path.basename(p)[:-4]: p for p in glob.glob(os.path.join(HIST, '*.zip'))}
    built, extended, skipped = [], 0, []
    for code, meta in idx.items():
        p = os.path.join(raw_dir, f'{code}.csv.xz')
        if not os.path.exists(p):
            continue
        sym = name_of(meta['sym'])
        raw = pd.read_csv(io.BytesIO(lzma.decompress(open(p, 'rb').read())))
        raw = raw[raw['trades'] > 0].sort_values('date').reset_index(drop=True)
        if raw.empty:
            skipped.append((sym, 'no trading rows')); continue
        raw_close = dict(zip(raw['date'], raw['close']))
        path = existing.get(sym)
        if path is None:
            adj = adjusted(raw)
            lines = []
            for i, r in adj.iterrows():
                d = datetime.date.fromisoformat(r['date'])
                lines.append(','.join([r['date'], g2j(d), repr(r['first']), repr(r['max']), repr(r['min']), repr(r['close']), repr(r['last']),
                                       repr(float(r['volume'])), repr(float(r['value'])), repr(float(r['trades'])), '', '', '',
                                       repr(float(raw['close'].iloc[i]))]))
            if not dry:
                write_zip(os.path.join(HIST, sym + '.zip'), sym + '.csv', ','.join(HEAD13 + [NEW]), lines)
            built.append((sym, raw['date'].iloc[0], len(lines)))
            continue
        z = zipfile.ZipFile(path); name = z.namelist()[0]
        text = z.read(name).decode('utf-8-sig'); z.close()
        ls = [l for l in text.split('\n') if l.strip()]
        header, body = ls[0], ls[1:]
        cols = header.split(',')
        if NEW in cols:
            ci = cols.index(NEW)
            new_body = []
            for l in body:
                p_ = l.split(',')
                if len(p_) > ci and p_[ci] == '' and p_[0] in raw_close:
                    p_[ci] = repr(float(raw_close[p_[0]]))
                new_body.append(','.join(p_))
        else:
            new_body = [l + ',' + (repr(float(raw_close[l.split(',')[0]])) if l.split(',')[0] in raw_close else '') for l in body]
            header = header + ',' + NEW
        # symbols outside the panel (last row has no buyer-power value): continue them from the raw data
        cols = header.split(',')
        ci = cols.index(NEW)
        last_p = new_body[-1].split(',') if new_body else None
        if last_p and last_p[10] == '' and last_p[0] < raw['date'].iloc[-1] and last_p[ci] != '':
            newer = raw[raw['date'] > last_p[0]].reset_index(drop=True)
            prev_raw = float(last_p[ci])
            y0 = float(newer['yesterday'].iloc[0])
            r0 = y0 / prev_raw if prev_raw > 0 and y0 > 0 else 1.0
            if abs(r0 - 1) > TOL and 0.05 <= r0 <= 2.0:      # corporate action between file end and first new day
                fixed = []
                for l in new_body:
                    q = l.split(',')
                    for i in (2, 3, 4, 5, 6):
                        if q[i] != '':
                            q[i] = repr(round(float(q[i]) * r0, 3))
                    fixed.append(','.join(q))
                new_body = fixed
            adj_new = adjusted(pd.concat([pd.DataFrame([{'date': last_p[0], 'first': 0, 'max': 0, 'min': 0, 'close': prev_raw, 'last': 0,
                                                         'yesterday': prev_raw, 'volume': 0, 'value': 0, 'trades': 0}]), newer], ignore_index=True)).iloc[1:]
            for k, r in adj_new.reset_index(drop=True).iterrows():
                d = datetime.date.fromisoformat(r['date'])
                new_body.append(','.join([r['date'], g2j(d), repr(r['first']), repr(r['max']), repr(r['min']), repr(r['close']), repr(r['last']),
                                          repr(float(r['volume'])), repr(float(r['value'])), repr(float(r['trades'])), '', '', '',
                                          repr(float(newer['close'].iloc[k]))]))
            extended += 1
        if new_body != body or header != ls[0]:
            extended += 1
            if not dry:
                write_zip(path, name, header, new_body)
    print(f'HISTORY_RAW built={len(built)} extended_with_raw_close={extended} skipped={len(skipped)}')
    for b in built:
        print('HISTORY_RAW_BUILT', *b)
    for s in skipped:
        print('HISTORY_RAW_SKIPPED', *s)


if __name__ == '__main__':
    main()
