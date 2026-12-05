"""High-confidence groups for the daily report (decided 14 Azar / 2026-12-05).
Prints today's signals of each group plus its running track record (all, and last 20 trading days).
Groups:
  OPT_SELL   opt_shadow sell (option underlyings, 12:00 score <= -0.25); ok = next-day return < 0.
  BUY10_EXEC 10-min confirmed buys whose price was NOT locked at the limit (fillable); ok_r1 from decision_eval.
  QUEUE_CONT Excel strong buy that ended in a buy queue with adequate liquidity. High hit rate but NOT fillable at close:
             measured close-to-close, so only meaningful if you get filled in the queue.
  STRONG_FREE Excel strong buy without a buy queue (fillable) - shown as the honest baseline.
A group is labelled 'اطمینان بالا' only if both all-time and last-20-day hit rates are >= 70% with n >= 30.
python3 high_conf.py DAY   (run from /home/claude/multi)"""
import sys, os, glob, pandas as pd
ST = 'live_state'; DAY = sys.argv[1]
def fmt(name, ok, extra=''):
    ok = ok.dropna()
    if ok.empty: return f'{name}: بدون سابقه'
    days = sorted(ok.index.get_level_values(0).unique()); last = ok[ok.index.get_level_values(0).isin(days[-20:])]
    hi = len(ok) >= 30 and ok.mean() >= .7 and last.mean() >= .7
    return f"{name}: کل n={len(ok)} درست={ok.mean():.0%} | ۲۰ روز اخیر n={len(last)} درست={last.mean():.0%} {extra}{' ← اطمینان بالا' if hi else ''}"
out = []
# OPT sell
o = pd.read_csv(f'{ST}/opt_signals.csv'); o = o[o.side == 'فروش']
t = o[o.day == DAY]
out.append('HC_OPT_SELL today: ' + (' '.join(f'{r.u}({r.score:+.2f})' for r in t.itertuples()) or '—'))
e = o[o.yn.notna()].set_index(['day', 'u'])
out.append('HC_OPT_SELL ' + fmt('track', (e.yn < 0).astype(float), f'xn={e.xn.mean():+.2%}'))
# 10-min confirmed buys, fillable = price below the daily limit at signal time
d = pd.read_csv(f'{ST}/decisions_10m.csv')
c = d[d.decision.astype(str).str.startswith('تأیید') & d.decision.astype(str).str.contains('خرید')]
c = c.assign(locked=c.lpct >= 2.85)
t = c[c.day == DAY]
out.append('HC_BUY10 today fillable: ' + (' '.join(sorted(t[~t.locked].sym.unique())) or '—') +
           ' | locked(queue): ' + (' '.join(sorted(t[t.locked].sym.unique())) or '—'))
de = pd.read_csv(f'{ST}/decision_eval.csv')
de = de[de.decision.astype(str).str.startswith('تأیید') & (de.side == 'buy')]
de = de.merge(c[['day', 'time', 'sym', 'locked']], on=['day', 'time', 'sym'], how='left').set_index(['day', 'sym'])
out.append('HC_BUY10 fillable ' + fmt('track', de[de.locked == False].ok_r1))
out.append('HC_BUY10 locked   ' + fmt('track', de[de.locked == True].ok_r1))
# Excel strong buy split by end-of-day queue
ev = pd.read_csv(f'{ST}/excel_eval.csv')
ev = ev[(ev.signal == 'خرید') & (ev.tier == 'قوی') & ~(ev[['x1', 'x3', 'x5']].abs() >= 1).any(axis=1)]
rows = []
for f in sorted(glob.glob(f'{ST}/reports/signals_*.xlsx')):
    dd = os.path.basename(f)[8:18]
    if dd not in set(ev.day) and dd != DAY: continue
    try: x = pd.read_excel(f, sheet_name=0, usecols=['نماد', 'سیگنال', 'قدرت سیگنال', 'وضعیت صف در پایان روز', 'نقدشوندگی', 'ارزش معاملات (میلیارد تومان)'])
    except Exception: continue
    rows.append(x.assign(day=dd))
q = pd.concat(rows).rename(columns={'نماد': 'sym', 'وضعیت صف در پایان روز': 'qs'})
q['liq'] = q['نقدشوندگی'].astype(str).str.startswith('کافی')
m = ev.merge(q[['day', 'sym', 'qs', 'liq']], on=['day', 'sym']).set_index(['day', 'sym'])
qc, fr = m[(m.qs == 'صف خرید') & m.liq], m[m.qs != 'صف خرید']
out.append('HC_QUEUE_CONT ' + fmt('track x1>0', (qc.x1 > 0).astype(float), f'x1={qc.x1.mean():+.2%} (قابل خرید در پایانی نیست)'))
out.append('HC_STRONG_FREE ' + fmt('track x1>0', (fr.x1 > 0).astype(float), f'x1={fr.x1.mean():+.2%}'))
t = q[(q.day == DAY) & (q['سیگنال'] == 'خرید') & (q['قدرت سیگنال'] == 'قوی')].sort_values('ارزش معاملات (میلیارد تومان)', ascending=False)
out.append(f"HC_QUEUE_CONT today ({((t.qs == 'صف خرید') & t.liq).sum()}): " + ' '.join(t[(t.qs == 'صف خرید') & t.liq].sym.head(15)))
out.append(f"HC_STRONG_FREE today ({(t.qs != 'صف خرید').sum()}): " + ' '.join(t[t.qs != 'صف خرید'].sym.head(15)))
print('\n'.join(out))
