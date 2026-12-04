import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
from backtest.indicators import bollinger_bands
from backtest.scan_weekly_monthly_v3 import prepare

V=pd.read_csv('backtest/results/v5_no_mpbup_open_close_hits_2020.csv')
V=V[(V.시가수익pct>=10)|(V.종가수익pct>=10)].copy()
U=pd.read_csv('backtest/results/universe_kospi100_kosdaq100_mcap.csv',dtype={'code':str})
ymap=dict(zip(U.name,U.yahoo))

def load(tk):
    raw=yf.download(tk,start='2015-01-01',end='2026-12-03',progress=False,auto_adjust=True,threads=False)
    weekly,daily=prepare(raw)
    d=daily.copy()
    bb=bollinger_bands(d['Close'],20,2.0)
    d['pb']=bb['percent_b']
    d['bw']=(bb['bb_upper']-bb['bb_lower'])/bb['bb_middle']
    d['bw3']=d['bw'].rolling(3).mean()
    mclose=d['Close'].resample('ME').last().dropna()
    mpb=bollinger_bands(mclose,20,2.0)['percent_b']
    return weekly,d,mpb

names=V.종목.unique().tolist()
cache={}
with ThreadPoolExecutor(max_workers=6) as ex:
    futs={ex.submit(load,ymap[n]):n for n in names}
    for f in as_completed(futs):
        cache[futs[f]]=f.result()

rows=[]
for _,r in V.iterrows():
    n=r.종목; weekly,daily,mpb=cache[n]
    sig=pd.Timestamp(r.충족주)
    wr=weekly.loc[sig]; loc=weekly.index.get_loc(sig); wprev=weekly.iloc[loc-1]
    dd=daily[daily.index<=sig].iloc[-1]
    pme=sig.to_period('M').to_timestamp()-pd.offsets.MonthEnd(1)
    mser=mpb[mpb.index<=pme]
    m_last,m_prev,m_prev2=(mser.iloc[-1],mser.iloc[-2],mser.iloc[-3]) if len(mser)>=3 else (np.nan,np.nan,np.nan)
    rev=bool(pd.notna(m_prev2) and m_prev<m_prev2 and m_last>m_prev)
    mfi6m=float(wr['m_mfi6'])
    rows.append(dict(
        시장=r.시장, 종목=n, 충족주=r.충족주, 당주종가=int(r.당주종가),
        일_pb=round(float(dd.pb),3), 일_bw3=round(float(dd.bw3),3),
        주_pb=round(float(wr.pb),3), 주_pb방향='↑' if wr.pb>wprev.pb else '↓',
        주_pb_o='o' if 0.15<=wr.pb<=0.30 else '',
        주_mfi6=round(float(wr.mfi6),1), 주_mfi6_cc='ㅊㅊ' if wr.mfi6<=40 else '',
        주_mfi10=round(float(wr.mfi10),1), 주_mfi10방향='↑' if wr.mfi10>wprev.mfi10 else '↓',
        주_bw3=round(float(wr.bw3),3),
        월_pb_prev2=round(float(m_prev2),3), 월_pb_prev=round(float(m_prev),3), 월_pb=round(float(m_last),3),
        월_반전o='o' if rev else '',
        월_mfi6=round(mfi6m,1), 월_mfi6_cc='ㅊㅊ' if mfi6m<=40 else '',
        종가수익pct=r.종가수익pct, 시가수익pct=r.시가수익pct,
    ))
T=pd.DataFrame(rows)
T.to_csv('backtest/results/v5_targets_indicator_table.csv',index=False,encoding='utf-8-sig')
pd.set_option('display.width',300); pd.set_option('display.max_columns',50)
print(T[['종목','충족주','당주종가','일_pb','일_bw3','주_pb','주_pb방향','주_pb_o','주_mfi6','주_mfi6_cc','주_mfi10','주_mfi10방향','주_bw3','월_pb_prev2','월_pb_prev','월_pb','월_반전o','월_mfi6','월_mfi6_cc']].to_string(index=False))
