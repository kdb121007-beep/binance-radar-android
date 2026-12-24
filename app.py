import sqlite3
from pathlib import Path
from datetime import datetime, date, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "trade_journal.db"
BASE_URL = "https://fapi.binance.com"
st.set_page_config(page_title="Binance Altcoin Radar V9", page_icon="📡", layout="wide")
st.title("📡 Binance USDT-M Altcoin Radar V9")
st.caption("V7 기능 유지 + 개별 코인 정밀 분석 · 포지션 관리 · 매매일지 · 자동 주문 없음")

# --------------------------- Local trade journal ---------------------------
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_date TEXT NOT NULL,
            exit_date TEXT,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            entry_price REAL NOT NULL,
            exit_price REAL,
            stop_price REAL,
            target1 REAL,
            target2 REAL,
            quantity REAL NOT NULL,
            leverage REAL NOT NULL DEFAULT 1,
            fees REAL NOT NULL DEFAULT 0,
            setup TEXT,
            reason TEXT,
            emotion TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            margin_mode TEXT NOT NULL DEFAULT 'ISOLATED',
            planned_risk_usdt REAL NOT NULL DEFAULT 0
        )
        """)
        existing = {row[1] for row in con.execute("PRAGMA table_info(trades)").fetchall()}
        if "margin_mode" not in existing:
            con.execute("ALTER TABLE trades ADD COLUMN margin_mode TEXT NOT NULL DEFAULT 'ISOLATED'")
        if "planned_risk_usdt" not in existing:
            con.execute("ALTER TABLE trades ADD COLUMN planned_risk_usdt REAL NOT NULL DEFAULT 0")
        con.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status)")
init_db()

def load_trades():
    with db() as con:
        return pd.read_sql_query("SELECT * FROM trades ORDER BY entry_date DESC, id DESC", con)

def add_trade(values):
    with db() as con:
        con.execute("""
        INSERT INTO trades(entry_date,exit_date,symbol,side,status,entry_price,exit_price,
        stop_price,target1,target2,quantity,leverage,fees,setup,reason,emotion,notes,
        margin_mode,planned_risk_usdt,created_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (*values, datetime.now().isoformat(timespec="seconds")))

def close_trade(trade_id, exit_price, exit_date, fees, notes):
    with db() as con:
        con.execute("""UPDATE trades SET status='CLOSED', exit_price=?, exit_date=?, fees=?,
                       notes=CASE WHEN COALESCE(notes,'')='' THEN ? ELSE notes || char(10) || ? END
                       WHERE id=? AND status='OPEN'""",
                    (exit_price, exit_date, fees, notes, notes, int(trade_id)))

def delete_trade(trade_id):
    with db() as con:
        con.execute("DELETE FROM trades WHERE id=?", (int(trade_id),))

def trade_metrics(df):
    closed = df[df.status == "CLOSED"].copy() if not df.empty else pd.DataFrame()
    if closed.empty:
        return closed, {"count":0,"wins":0,"losses":0,"win_rate":0.0,"net":0.0,
                        "gross_profit":0.0,"gross_loss":0.0,"pf":0.0,"avg_win":0.0,
                        "avg_loss":0.0,"expectancy":0.0,"max_loss_streak":0}
    direction = np.where(closed.side.eq("LONG"), 1.0, -1.0)
    closed["gross_pnl"] = (closed.exit_price - closed.entry_price) * closed.quantity * direction
    closed["net_pnl"] = closed.gross_pnl - closed.fees.fillna(0)
    closed["return_pct_on_entry_notional"] = closed.net_pnl / (closed.entry_price * closed.quantity) * 100
    wins = closed[closed.net_pnl > 0]
    losses = closed[closed.net_pnl < 0]
    gp = float(wins.net_pnl.sum())
    gl = float(abs(losses.net_pnl.sum()))
    streak = max_streak = 0
    for pnl in closed.sort_values(["exit_date","id"]).net_pnl:
        if pnl < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        elif pnl > 0:
            streak = 0
    return closed, {
        "count":len(closed), "wins":len(wins), "losses":len(losses),
        "win_rate":len(wins)/len(closed)*100, "net":float(closed.net_pnl.sum()),
        "gross_profit":gp, "gross_loss":gl, "pf":gp/gl if gl else (float("inf") if gp else 0.0),
        "avg_win":float(wins.net_pnl.mean()) if len(wins) else 0.0,
        "avg_loss":float(losses.net_pnl.mean()) if len(losses) else 0.0,
        "expectancy":float(closed.net_pnl.mean()), "max_loss_streak":max_streak
    }

# --------------------------- Binance public market data ---------------------------
@st.cache_resource
def session():
    s = requests.Session()
    s.headers.update({"User-Agent":"Altcoin-Radar-V7/7.0"})
    return s

def api(path, params=None):
    err = None
    for n in range(3):
        try:
            r = session().get(BASE_URL + path, params=params, timeout=15)
            if r.status_code in (418,429):
                time.sleep(2+n*2)
                err = f"Binance rate limit HTTP {r.status_code}"
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            err = str(e)
            time.sleep(.4*(n+1))
    raise RuntimeError(err or "API error")

@st.cache_data(ttl=600, show_spinner=False)
def universe():
    data = api("/fapi/v1/exchangeInfo")
    rows = []
    for x in data.get("symbols",[]):
        if x.get("status")=="TRADING" and x.get("contractType")=="PERPETUAL" and x.get("quoteAsset")=="USDT":
            rows.append({"symbol":x["symbol"],"base":x.get("baseAsset","")})
    return pd.DataFrame(rows)

@st.cache_data(ttl=25, show_spinner=False)
def tickers():
    t = pd.DataFrame(api("/fapi/v1/ticker/24hr"))
    b = pd.DataFrame(api("/fapi/v1/ticker/bookTicker"))
    p = pd.DataFrame(api("/fapi/v1/premiumIndex"))
    return t,b,p

def candles(raw):
    cols=["open_time","open","high","low","close","volume","close_time","quote_volume",
          "trades","taker_base","taker_quote","ignore"]
    x=pd.DataFrame(raw,columns=cols)
    for c in ["open","high","low","close","volume","quote_volume"]:
        x[c]=pd.to_numeric(x[c],errors="coerce")
    return x.iloc[:-1].copy()  # use completed candles only

def indicators(x):
    x=x.copy()
    x["ema9"]=x.close.ewm(span=9,adjust=False).mean()
    x["ema20"]=x.close.ewm(span=20,adjust=False).mean()
    x["ema50"]=x.close.ewm(span=50,adjust=False).mean()
    d=x.close.diff()
    up=d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()
    dn=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean()
    x["rsi"]=100-100/(1+up/dn.replace(0,np.nan))
    pc=x.close.shift()
    tr=pd.concat([(x.high-x.low),(x.high-pc).abs(),(x.low-pc).abs()],axis=1).max(axis=1)
    x["atr"]=tr.rolling(14).mean()
    x["relvol"]=x.quote_volume/x.quote_volume.shift(1).rolling(20).mean()
    tp=(x.high+x.low+x.close)/3
    x["vwap"]=(tp*x.volume).rolling(20).sum()/x.volume.rolling(20).sum()
    return x

def detail(symbol):
    k5=api("/fapi/v1/klines",{"symbol":symbol,"interval":"5m","limit":90})
    k15=api("/fapi/v1/klines",{"symbol":symbol,"interval":"15m","limit":90})
    k1=api("/fapi/v1/klines",{"symbol":symbol,"interval":"1h","limit":60})
    oi=api("/futures/data/openInterestHist",{"symbol":symbol,"period":"5m","limit":6})
    return symbol,k5,k15,k1,oi

def analyze(symbol,k5,k15,k1,oi):
    a5,a15,a1=indicators(candles(k5)),indicators(candles(k15)),indicators(candles(k1))
    if min(len(a5),len(a15),len(a1))<25: raise ValueError("insufficient candles")
    x,y,z=a5.iloc[-1],a15.iloc[-1],a1.iloc[-1]
    bull15=bool(y.ema9>y.ema20>y.ema50 and y.close>y.ema20)
    bear15=bool(y.ema9<y.ema20<y.ema50 and y.close<y.ema20)
    bull1=bool(z.ema9>z.ema20 and z.close>z.ema20)
    bear1=bool(z.ema9<z.ema20 and z.close<z.ema20)
    long_pb=bool(x.low<=x.ema9*1.003 and x.close>x.ema9 and x.close>x.vwap)
    short_pb=bool(x.high>=x.ema9*.997 and x.close<x.ema9 and x.close<x.vwap)
    bo=bool(x.close>a5.high.iloc[-6:-1].max() and x.close>x.open and x.relvol>=1.7)
    bd=bool(x.close<a5.low.iloc[-6:-1].min() and x.close<x.open and x.relvol>=1.7)
    oi_pct=np.nan
    if isinstance(oi,list) and len(oi)>=2:
        oi=sorted(oi,key=lambda q:int(q.get("timestamp",0)))
        old=float(oi[-2].get("sumOpenInterestValue",0) or 0)
        new=float(oi[-1].get("sumOpenInterestValue",0) or 0)
        if old: oi_pct=(new/old-1)*100
    atrp=float(x.atr/x.close*100) if x.close else np.nan
    vgap=float((x.close/x.vwap-1)*100) if x.vwap else np.nan
    return {
        "price":float(x.close),"high":float(x.high),"low":float(x.low),
        "ema9":float(x.ema9),"ema20":float(x.ema20),"atr_pct":atrp,
        "relvol":float(x.relvol) if pd.notna(x.relvol) else np.nan,
        "rsi5":float(x.rsi) if pd.notna(x.rsi) else np.nan,
        "rsi15":float(y.rsi) if pd.notna(y.rsi) else np.nan,
        "vwap_gap":vgap,"oi_pct":oi_pct,
        "mom1h":float((z.close/z.open-1)*100) if z.open else 0,
        "long_align":bull15 and bull1,"short_align":bear15 and bear1,
        "btc_bull":False,"btc_bear":False,
        "long_trigger":bo or long_pb,"short_trigger":bd or short_pb,
        "long_setup":"거래량 동반 돌파" if bo else ("EMA9 눌림" if long_pb else "대기"),
        "short_setup":"거래량 동반 하방 이탈" if bd else ("EMA9 반등" if short_pb else "대기"),
        "long_confirm":bull15 and bull1 and (bo or long_pb) and 42<=x.rsi<=72 and vgap>0,
        "short_confirm":bear15 and bear1 and (bd or short_pb) and 28<=x.rsi<=58 and vgap<0
    }

def build_scan(min_qv,max_spread,n_detail):
    u=universe()
    t,b,p=tickers()
    for c in ["quoteVolume","lastPrice","priceChangePercent"]: t[c]=pd.to_numeric(t[c],errors="coerce")
    for c in ["bidPrice","askPrice"]: b[c]=pd.to_numeric(b[c],errors="coerce")
    p["lastFundingRate"]=pd.to_numeric(p["lastFundingRate"],errors="coerce")
    m=u.merge(t,on="symbol").merge(b[["symbol","bidPrice","askPrice"]],on="symbol").merge(
        p[["symbol","lastFundingRate"]],on="symbol")
    mid=(m.bidPrice+m.askPrice)/2
    m["spread_pct"]=(m.askPrice-m.bidPrice)/mid*100
    m["funding_pct"]=m.lastFundingRate*100
    # Exclude majors, stablecoins, wrapped/leveraged tokens: keep an editable list in code.
    excluded={"BTC","ETH","BNB","XRP","SOL","USDC","FDUSD","USDE","TUSD","USDP","DAI",
              "EUR","USTC","USDS","WBTC","WETH","BTCDOM","BUSD"}
    m=m[~m.base.isin(excluded)]
    m=m[~m.base.str.match(r"^(BULL|BEAR|UP|DOWN)",na=False)]
    m=m[(m.quoteVolume>=min_qv)&m.spread_pct.notna()&(m.spread_pct<=max_spread)]
    m=m.sort_values("quoteVolume",ascending=False).head(n_detail)
    rows=[]; errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(detail,s):s for s in m.symbol}
        for f in as_completed(futures):
            sym=futures[f]
            try:
                _,k5,k15,k1,oi=f.result()
                rows.append({"symbol":sym,**analyze(sym,k5,k15,k1,oi)})
            except Exception as e: errors.append(f"{sym}: {e}")
    if not rows: return pd.DataFrame(),errors
    d=pd.DataFrame(rows)
    m=m.merge(d,on="symbol")
    # BTC is used as a market regime check only; it is not included in altcoin candidates.
    try:
        _,k5,k15,k1,oi=detail("BTCUSDT")
        btc=analyze("BTCUSDT",k5,k15,k1,oi)["mom1h"]
    except Exception: btc=0.0
    m["btc_1h_pct"]=btc
    m["btc_bull_ok"] = btc >= -0.5
    m["btc_bear_ok"] = btc <= 0.5
    m["rs_btc_pct"]=m.mom1h-btc
    qv=m.quoteVolume.fillna(0)
    liq=np.select([qv>=100e6,qv>=50e6,qv>=20e6,qv>=10e6],[20,17,13,8],0)
    spr=np.select([m.spread_pct<=.03,m.spread_pct<=.06,m.spread_pct<=.10],[15,12,7],0)
    rv=m.relvol.fillna(0)
    oi_pos=m.oi_pct.fillna(0)
    m["long_score"]=(liq+spr+np.select([m.rs_btc_pct>=1,m.rs_btc_pct>=.3,m.rs_btc_pct>0],[15,10,5],0)
      +np.select([rv>=3,rv>=2,rv>=1.5],[15,11,7],0)
      +np.select([oi_pos>=2,oi_pos>=.7,oi_pos>0],[10,7,3],0)
      +np.where(m.long_align,15,0)+np.where(m.long_trigger,10,0)
      +np.where(m.vwap_gap>0,5,0)).clip(0,100)
    m["short_score"]=(liq+spr+np.select([m.rs_btc_pct<=-1,m.rs_btc_pct<=-.3,m.rs_btc_pct<0],[15,10,5],0)
      +np.select([rv>=3,rv>=2,rv>=1.5],[15,11,7],0)
      +np.select([oi_pos>=2,oi_pos>=.7,oi_pos>0],[10,7,3],0)
      +np.where(m.short_align,15,0)+np.where(m.short_trigger,10,0)
      +np.where(m.vwap_gap<0,5,0)).clip(0,100)
    # V7: penalize crowded funding, require a supportive BTC regime and a directional OI/price read.
    funding_hot=m.funding_pct.abs()>0.08
    m["funding_hot"]=funding_hot
    m["oi_long_ok"]=(m.oi_pct.fillna(0)>=0.3) | (m.oi_pct.isna())
    m["oi_short_ok"]=(m.oi_pct.fillna(0)>=0.3) | (m.oi_pct.isna())
    # Conservative plan: 1.5 ATR stop and 2R target; require at least 2.0 gross R:R.
    m["stop_dist_pct"]=(m.atr_pct.fillna(0)*1.5).clip(lower=0.5,upper=3.0)
    m["planned_rr"]=2.0
    m["long_confirmed"]=m.long_confirm & (btc>=-0.5) & (~funding_hot) & (m.atr_pct.between(.25,3.0)) & m.oi_long_ok
    m["short_confirmed"]=m.short_confirm & (btc<=0.5) & (~funding_hot) & (m.atr_pct.between(.25,3.0)) & m.oi_short_ok
    m["long_score"]=(m.long_score - np.where(funding_hot,15,0) - np.where(m.atr_pct>3,12,0)
                      + np.where(m.btc_1h_pct>=0,5,0)).clip(0,100)
    m["short_score"]=(m.short_score - np.where(funding_hot,15,0) - np.where(m.atr_pct>3,12,0)
                       + np.where(m.btc_1h_pct<=0,5,0)).clip(0,100)
    m["long_grade"]=np.select([m.long_score>=80,m.long_score>=70,m.long_score>=60],["A","B","C"],default="제외")
    m["short_grade"]=np.select([m.short_score>=80,m.short_score>=70,m.short_score>=60],["A","B","C"],default="제외")
    m["long_a_only"]=m.long_confirmed & (m.long_grade=="A")
    m["short_a_only"]=m.short_confirmed & (m.short_grade=="A")
    m["signal"]=np.select([m.long_a_only,m.short_a_only,m.long_confirmed,m.short_confirmed],
        ["LONG A급","SHORT A급","LONG 확인·등급 미달","SHORT 확인·등급 미달"],default="관망")
    m["warning"]=np.select([funding_hot,(rv>=4)&(m.priceChangePercent.abs()>=8),(m.atr_pct>=3),
        (m.rsi5>=78)|(m.rsi5<=22)],["펀딩 과열: 신규 진입 제외","급등락 추격 금지","ATR 과대","RSI 극단"],default="")
    m["flow"]=np.select([(rv>=2.5)&(oi_pos>=.5)&(m.priceChangePercent>=1.5),
        (rv>=2.5)&(oi_pos>=.5)&(m.priceChangePercent<=-1.5)],["상승 수급 확대","하락 수급 확대"],default="—")
    return m,errors


# --------------------------- Individual coin analysis (V8) ---------------------------
def individual_coin_analysis(symbol, interval):
    raw = api("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": 160})
    frame = indicators(candles(raw))
    if len(frame) < 55:
        raise ValueError("지표 계산에 필요한 완료 캔들이 부족합니다.")
    row = frame.iloc[-1]
    prev = frame.iloc[-2]
    premium = api("/fapi/v1/premiumIndex", {"symbol": symbol})
    oi_hist = api("/futures/data/openInterestHist",
                  {"symbol": symbol, "period": "5m", "limit": 6})
    funding = float(premium.get("lastFundingRate", 0) or 0) * 100
    mark = float(premium.get("markPrice", row.close) or row.close)
    oi_change = np.nan
    if isinstance(oi_hist, list) and len(oi_hist) >= 2:
        oi_hist = sorted(oi_hist, key=lambda q: int(q.get("timestamp", 0)))
        old = float(oi_hist[-2].get("sumOpenInterestValue", 0) or 0)
        new = float(oi_hist[-1].get("sumOpenInterestValue", 0) or 0)
        if old:
            oi_change = (new / old - 1) * 100
    atr_pct = float(row.atr / row.close * 100) if row.close else np.nan
    change = float((row.close / prev.close - 1) * 100) if prev.close else 0.0
    trend_long = bool(row.ema9 > row.ema20 > row.ema50 and row.close > row.ema20)
    trend_short = bool(row.ema9 < row.ema20 < row.ema50 and row.close < row.ema20)
    long_trigger = bool(row.close > row.ema9 and row.close > row.vwap and row.rsi >= 50)
    short_trigger = bool(row.close < row.ema9 and row.close < row.vwap and row.rsi <= 50)
    long_score = sum([trend_long * 35, long_trigger * 25,
                      (pd.notna(row.relvol) and row.relvol >= 1.5) * 15,
                      (pd.notna(row.rsi) and 50 <= row.rsi <= 70) * 10,
                      (pd.notna(oi_change) and oi_change > 0) * 5,
                      (abs(funding) <= 0.08) * 10])
    short_score = sum([trend_short * 35, short_trigger * 25,
                       (pd.notna(row.relvol) and row.relvol >= 1.5) * 15,
                       (pd.notna(row.rsi) and 30 <= row.rsi <= 50) * 10,
                       (pd.notna(oi_change) and oi_change > 0) * 5,
                       (abs(funding) <= 0.08) * 10])
    long_state = "조건 우세" if long_score >= 70 else ("일부 조건 충족" if long_score >= 50 else "대기")
    short_state = "조건 우세" if short_score >= 70 else ("일부 조건 충족" if short_score >= 50 else "대기")
    return frame, {
        "price": float(row.close), "mark": mark, "change": change,
        "ema9": float(row.ema9), "ema20": float(row.ema20), "ema50": float(row.ema50),
        "rsi": float(row.rsi) if pd.notna(row.rsi) else np.nan,
        "atr_pct": atr_pct, "relvol": float(row.relvol) if pd.notna(row.relvol) else np.nan,
        "vwap": float(row.vwap) if pd.notna(row.vwap) else np.nan,
        "funding": funding, "oi_change": oi_change,
        "long_score": int(long_score), "short_score": int(short_score),
        "long_state": long_state, "short_state": short_state,
        "trend_long": trend_long, "trend_short": trend_short,
        "long_trigger": long_trigger, "short_trigger": short_trigger
    }

# --------------------------- Sidebar ---------------------------
with st.sidebar:
    st.header("V7 설정")
    refresh=st.selectbox("자동 갱신",[60,120,300],index=0,format_func=lambda x:f"{x//60}분")
    min_qv=st.number_input("최소 24시간 거래대금 (백만 USDT)",5,500,20,5)*1_000_000
    max_spread=st.number_input("최대 스프레드 (%)",.01,1.0,.10,.01)
    n_detail=st.slider("상세 분석 종목 수",20,80,40,10)
    show_all_grades=st.checkbox("A급 외 B/C 확인 후보도 표시",value=False)
    st.caption("V7: 펀딩 |0.08%| 초과 제외 · ATR 0.25~3.0% · BTC 1시간 레짐 · 최소 2R 계획")
    st.divider()
    st.subheader("리스크 기준")
    capital=st.number_input("선물 계정 자산 (USDT)",min_value=10.0,value=1500.0,step=50.0)
    risk_pct=st.number_input("최대 1회 허용 손실 (%)",min_value=.1,max_value=2.0,value=2.0,step=.1)
    daily_pct=st.number_input("일일 손실 중단 기준 (%)",min_value=1.0,max_value=4.0,value=4.0,step=.5)
    leverage=st.number_input("계산용 레버리지",1,50,5)
    margin_mode=st.selectbox("기본 마진 모드",["ISOLATED","CROSSED"],index=0,
                             format_func=lambda x:"Isolated (격리)" if x=="ISOLATED" else "Cross (교차)")
    max_positions=1
    st.caption("평상시/최대 거래 위험 2% · 일일 중단 4% · 5배 · Isolated · 동시 1개")
    if st.button("시장 데이터 새로고침",use_container_width=True):
        st.cache_data.clear()
st_autorefresh(interval=refresh*1000,key="v7refresh")

# --------------------------- Tabs ---------------------------
scan_tab,coin_tab,position_tab,journal_tab,stats_tab=st.tabs(["📡 시장 스캐너","🔎 개별 코인 분석","🧮 포지션 관리","📝 매매일지","📊 성과 분석"])

with scan_tab:
    st.subheader("알트코인 진입 확인 후보 · A급 우선")
    try:
        with st.spinner("바이낸스 공개 시장 데이터 분석 중..."):
            market,errors=build_scan(min_qv,max_spread,n_detail)
        if market.empty:
            st.warning("분석 결과가 없습니다. 거래대금 기준을 낮추거나 잠시 후 다시 시도하세요.")
        else:
            btc=float(market.btc_1h_pct.iloc[0])
            a,b,c,d=st.columns(4)
            a.metric("분석 종목",len(market))
            b.metric("LONG A급",int(market.long_a_only.sum()))
            c.metric("SHORT A급",int(market.short_a_only.sum()))
            d.metric("BTC 1시간 변화",f"{btc:+.2f}%")
            st.caption(f"갱신: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')} · 신호는 완료된 캔들 기준")
            lt,stt=st.tabs(["LONG 후보","SHORT 후보"])
            cols=["symbol","long_grade","long_score","long_setup","price","priceChangePercent","rs_btc_pct","relvol","oi_pct","rsi5","rsi15","atr_pct","spread_pct","funding_pct","planned_rr","warning"]
            with lt:
                x=market[(market.long_confirmed if show_all_grades else market.long_a_only)].sort_values("long_score",ascending=False)
                if x.empty: st.info("모든 확인 조건을 만족하는 LONG 후보가 없습니다. 관망도 유효한 선택입니다.")
                else: st.dataframe(x[cols].rename(columns={"symbol":"종목","long_grade":"등급","long_score":"점수","long_setup":"셋업","price":"현재가","priceChangePercent":"24h 변화(%)","rs_btc_pct":"BTC 대비 RS(%)","relvol":"상대 거래량","oi_pct":"OI 변화(%)","rsi5":"5m RSI","rsi15":"15m RSI","atr_pct":"ATR(%)","spread_pct":"스프레드(%)","funding_pct":"펀딩(%)","planned_rr":"계획 R:R","warning":"위험 경고"}),use_container_width=True,hide_index=True)
            with stt:
                x=market[(market.short_confirmed if show_all_grades else market.short_a_only)].sort_values("short_score",ascending=False)
                if x.empty: st.info("모든 확인 조건을 만족하는 SHORT 후보가 없습니다. 관망도 유효한 선택입니다.")
                else: st.dataframe(x[["symbol","short_grade","short_score","short_setup","price","priceChangePercent","rs_btc_pct","relvol","oi_pct","rsi5","rsi15","atr_pct","spread_pct","funding_pct","planned_rr","warning"]].rename(columns={"symbol":"종목","short_grade":"등급","short_score":"점수","short_setup":"셋업","price":"현재가","priceChangePercent":"24h 변화(%)","rs_btc_pct":"BTC 대비 RS(%)","relvol":"상대 거래량","oi_pct":"OI 변화(%)","rsi5":"5m RSI","rsi15":"15m RSI","atr_pct":"ATR(%)","spread_pct":"스프레드(%)","funding_pct":"펀딩(%)","planned_rr":"계획 R:R","warning":"위험 경고"}),use_container_width=True,hide_index=True)
            with st.expander("V7 후보 선정 기준 / 점수 해설", expanded=False):
                st.markdown("""
                **1단계 유동성:** Binance USDT 무기한·TRADING 종목만, 24시간 거래대금 기본 2,000만 USDT 이상, 호가 스프레드 0.10% 이하. BTC·ETH·주요 스테이블코인 및 레버리지 토큰 제외. 상위 거래대금 종목만 상세 조회합니다.

                **2단계 진입 구조:** 15분 EMA9/20/50 정렬 + 1시간 EMA9/20 방향 일치, 5분 EMA9 눌림 회복 또는 최근 고점/저점 거래량 돌파, VWAP 방향, RSI 범위 확인.

                **3단계 리스크 필터:** BTC 1시간 방향이 후보 방향에 역행하지 않아야 하며, ATR 0.25~3.0%, 펀딩비 절댓값 0.08% 이하. OI는 보조 확인값이며 데이터가 없으면 중립 처리합니다. 계획 손절은 ATR 기반, 목표는 최소 2R로 표시합니다.

                **점수:** 유동성 최대 20 + 스프레드 최대 15 + BTC 대비 상대강도 최대 15 + 상대 거래량 최대 15 + OI 변화 최대 10 + 멀티타임프레임 정렬 15 + 진입 트리거 10 + VWAP 5, 이후 과열/ATR 및 BTC 레짐 조정 후 100점 상한. A=80~100, B=70~79, C=60~69, 60 미만 제외. 기본 화면은 조건을 통과한 A급만 보여줍니다.

                **주의:** 등급과 신호는 후보 압축용입니다. 점수만으로 진입하지 말고 실제 차트 구조, 손절 위치, 호가, 수수료·슬리피지, 펀딩 및 청산가를 확인하세요. 2R은 수수료 전 계획 비율이지 수익 보장이 아닙니다.
                """)
            st.subheader("초기 수급 및 위험 경고")
            alerts=market[(market.flow!="—")|(market.warning!="")]
            if alerts.empty: st.info("현재 경고 조건 없음")
            else: st.dataframe(alerts[["symbol","flow","warning","priceChangePercent","relvol","oi_pct"]],use_container_width=True,hide_index=True)
            st.subheader("진입 계획 계산기")
            sym=st.selectbox("종목",market.symbol.tolist())
            r=market[market.symbol==sym].iloc[0]
            side=st.radio("방향",["LONG","SHORT"],horizontal=True)
            entry=st.number_input("예상 진입가",min_value=0.0,value=float(r.price),format="%.8f")
            atr_stop=max(.5,min(3.0,float(r.atr_pct)*1.5 if pd.notna(r.atr_pct) else 1.0))
            stop_dist=st.number_input("손절 거리 (%)",.1,20.0,float(atr_stop),.1)
            rr1=st.number_input("1차 익절 R",1.0,5.0,1.0,.5)
            rr2=st.number_input("2차 익절 R",1.0,8.0,2.0,.5)
            stop=entry*(1-stop_dist/100) if side=="LONG" else entry*(1+stop_dist/100)
            tp1=entry*(1+stop_dist*rr1/100) if side=="LONG" else entry*(1-stop_dist*rr1/100)
            tp2=entry*(1+stop_dist*rr2/100) if side=="LONG" else entry*(1-stop_dist*rr2/100)
            risk_cash=capital*risk_pct/100
            notional=risk_cash/(stop_dist/100)
            max_notional=(capital*0.50)*leverage
            notional=min(notional,max_notional)
            qty=notional/entry if entry else 0
            p,q,w,z=st.columns(4)
            p.metric("손절가",f"{stop:.8g}")
            q.metric("1차 익절",f"{tp1:.8g}")
            w.metric("2차 익절",f"{tp2:.8g}")
            z.metric("계산 수량",f"{qty:.6g}")
            actual_risk=notional*stop_dist/100
            st.caption(f"계획 손실 {actual_risk:.2f} USDT · 명목금액 {notional:.2f} USDT · 추정 증거금({leverage}x) {notional/leverage:.2f} USDT · 증거금 예산 상한 50%")
            if notional < risk_cash/(stop_dist/100):
                st.warning("증거금 예산 상한 때문에 수량을 줄였습니다. 실제 계획 손실은 허용 한도보다 낮습니다.")
            if st.button("이 진입 계획을 매매일지에 미리 기록",type="primary"):
                st.session_state["prefill_trade"]={"symbol":sym,"side":side,"entry":entry,"stop":stop,"tp1":tp1,"tp2":tp2,"qty":qty,"risk":actual_risk,"margin_mode":margin_mode}
                st.success("매매일지 입력 화면에 계획을 불러왔습니다. 매매일지 탭에서 저장하세요.")
            st.download_button("스캐너 결과 CSV 다운로드",market.to_csv(index=False).encode("utf-8-sig"),"altcoin_radar_v7.csv","text/csv")
            if errors:
                with st.expander(f"일부 종목 조회 오류 {len(errors)}건"): st.text("\n".join(errors[:20]))
    except Exception as e:
        st.error(f"시장 데이터 분석 오류: {e}")
        st.info("인터넷 연결을 확인하고 분석 종목 수를 줄이거나 갱신 주기를 늘려주세요.")


with coin_tab:
    st.subheader("특정 코인 정밀 분석")
    st.caption("USDT-M 무기한 계약의 완료된 캔들로 지표를 계산합니다. 분석 결과는 참고용이며 자동 주문은 실행하지 않습니다.")
    try:
        symbols_df = universe()
        symbol_list = sorted(symbols_df["symbol"].dropna().tolist())
        default_symbol = "BTCUSDT" if "BTCUSDT" in symbol_list else (symbol_list[0] if symbol_list else "")
        with st.form("v9_individual_coin_form"):
            c1, c2 = st.columns([2, 1])
            chosen_symbol = c1.selectbox("분석할 코인", symbol_list,
                                         index=symbol_list.index(default_symbol) if default_symbol in symbol_list else 0)
            chosen_interval = c2.selectbox("분석 시간봉", ["5m", "15m", "1h", "4h"], index=1,
                                           format_func=lambda x: {"5m":"5분", "15m":"15분", "1h":"1시간", "4h":"4시간"}[x])
            run_coin = st.form_submit_button("선택 코인 분석하기", type="primary", use_container_width=True)
        if run_coin:
            with st.spinner(f"{chosen_symbol} 데이터 분석 중..."):
                frame, info = individual_coin_analysis(chosen_symbol, chosen_interval)
            st.session_state["v9_coin_result"] = {
                "symbol": chosen_symbol, "interval": chosen_interval,
                "info": info, "candles": frame.tail(80).to_json(orient="records", date_format="iso")
            }
        saved = st.session_state.get("v9_coin_result")
        if saved:
            info = saved["info"]
            interval_label = {"5m":"5분", "15m":"15분", "1h":"1시간", "4h":"4시간"}.get(saved["interval"], saved["interval"])
            st.markdown(f"### {saved['symbol']} · {interval_label}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("현재 분석 종가", f"{info['price']:.8g}", f"{info['change']:+.2f}%")
            m2.metric("RSI", f"{info['rsi']:.1f}" if pd.notna(info["rsi"]) else "N/A")
            m3.metric("ATR 변동성", f"{info['atr_pct']:.2f}%" if pd.notna(info["atr_pct"]) else "N/A")
            m4.metric("상대 거래량", f"{info['relvol']:.2f}x" if pd.notna(info["relvol"]) else "N/A")
            a, b = st.columns(2)
            with a:
                st.markdown("#### LONG 분석")
                st.metric("조건 점수", f"{info['long_score']}/100", info["long_state"])
                st.write(f"- EMA 정렬: {'충족' if info['trend_long'] else '미충족'}")
                st.write(f"- 가격·VWAP·RSI 조건: {'충족' if info['long_trigger'] else '미충족'}")
            with b:
                st.markdown("#### SHORT 분석")
                st.metric("조건 점수", f"{info['short_score']}/100", info["short_state"])
                st.write(f"- EMA 정렬: {'충족' if info['trend_short'] else '미충족'}")
                st.write(f"- 가격·VWAP·RSI 조건: {'충족' if info['short_trigger'] else '미충족'}")
            # V9: 초보자용 서술형 해석 리포트
            st.markdown("#### 🧭 한눈에 보는 서술형 분석")
            long_score = info["long_score"]
            short_score = info["short_score"]
            gap = long_score - short_score

            def describe_volume(value):
                if pd.isna(value):
                    return "거래량 자료가 부족해 수급 강도를 판단하기 어렵습니다."
                if value >= 1.5:
                    return f"최근 거래량은 평소보다 약 {value:.2f}배로 활발합니다. 가격 움직임에 참여하는 거래가 늘어난 점은 긍정적이지만, 거래량만으로 방향을 확정할 수는 없습니다."
                if value >= 1.0:
                    return f"거래량은 평소 수준({value:.2f}배)입니다. 뚜렷한 거래량 증가가 확인되지는 않습니다."
                return f"거래량은 평소의 약 {value:.2f}배로 다소 적습니다. 돌파나 추세 움직임의 신뢰도가 낮아질 수 있습니다."

            def describe_rsi(value):
                if pd.isna(value):
                    return "RSI 자료가 부족합니다."
                if value >= 70:
                    return f"RSI는 {value:.1f}로 과열 구간입니다. 상승 추세가 강할 수 있지만 뒤늦은 LONG 진입은 추격 매수가 될 위험이 있습니다."
                if value >= 55:
                    return f"RSI는 {value:.1f}로 매수 쪽 힘이 상대적으로 우세합니다."
                if value <= 30:
                    return f"RSI는 {value:.1f}로 과매도 구간입니다. 하락 압력이 강했을 수 있지만, SHORT 추격보다는 반등 가능성도 경계해야 합니다."
                if value < 45:
                    return f"RSI는 {value:.1f}로 매도 쪽 힘이 상대적으로 우세합니다."
                return f"RSI는 {value:.1f}로 중립권에 있어 방향성이 강하다고 보기 어렵습니다."

            def describe_trend():
                if info["trend_long"]:
                    return "단기·중기 EMA가 정배열이고 가격도 EMA20 위에 있어 상승 추세 조건이 형성돼 있습니다."
                if info["trend_short"]:
                    return "단기·중기 EMA가 역배열이고 가격도 EMA20 아래에 있어 하락 추세 조건이 형성돼 있습니다."
                return "EMA 정렬이 한 방향으로 뚜렷하지 않아 추세가 혼재돼 있습니다."

            volume_text = describe_volume(info["relvol"])
            rsi_text = describe_rsi(info["rsi"])
            trend_text = describe_trend()
            funding_text = (f"펀딩비는 {info['funding']:+.4f}%입니다. "
                            + ("절댓값이 0.08% 이내라 과열 경고 기준에는 걸리지 않았습니다."
                               if abs(info["funding"]) <= 0.08 else
                               "절댓값이 0.08%를 넘어 한쪽 포지션 쏠림에 주의가 필요합니다."))
            oi_text = (f"최근 OI 변화는 {info['oi_change']:+.2f}%입니다. "
                       if pd.notna(info["oi_change"]) else "OI 자료가 없어 미결제약정 변화는 판단할 수 없습니다.")
            atr_text = (f"ATR 변동성은 {info['atr_pct']:.2f}%입니다. "
                        if pd.notna(info["atr_pct"]) else "ATR 변동성 자료가 부족합니다.")
            if pd.notna(info["atr_pct"]) and info["atr_pct"] > 3.0:
                atr_text += "변동성이 큰 편이므로 손절 폭과 주문 수량을 보수적으로 잡아야 합니다."
            elif pd.notna(info["atr_pct"]) and info["atr_pct"] < 0.25:
                atr_text += "변동성이 낮아 단기 목표 수익이 제한될 수 있습니다."
            else:
                atr_text += "손절 폭을 정할 때 현재 변동성을 반영하세요."

            if long_score >= 70 and gap >= 15:
                verdict = "LONG 조건 우세"
                action = f"LONG 진입 적합도 {long_score}/100"
                summary = "상승 추세와 진입 보조 조건이 상대적으로 잘 맞습니다. 다만 점수가 높아도 즉시 시장가 진입을 뜻하지는 않습니다. 눌림 또는 돌파 확인 후 손절 위치와 손익비를 먼저 확인하세요."
            elif short_score >= 70 and gap <= -15:
                verdict = "SHORT 조건 우세"
                action = f"SHORT 진입 적합도 {short_score}/100"
                summary = "하락 추세와 진입 보조 조건이 상대적으로 잘 맞습니다. 다만 점수가 높아도 즉시 시장가 진입을 뜻하지는 않습니다. 반등 저항 확인 후 손절 위치와 손익비를 먼저 확인하세요."
            elif max(long_score, short_score) >= 50:
                verdict = "방향성 혼재 — 추가 확인"
                action = f"LONG {long_score}/100 · SHORT {short_score}/100"
                summary = "일부 조건은 충족하지만 한 방향으로 충분히 정렬되지 않았습니다. 지금은 진입을 서두르기보다 다음 캔들에서 추세와 거래량이 함께 확인되는지 기다리는 편이 낫습니다."
            else:
                verdict = "관망 우세"
                action = f"LONG {long_score}/100 · SHORT {short_score}/100"
                summary = "현재 지표만으로는 LONG과 SHORT 어느 쪽도 뚜렷한 우위를 보이지 않습니다. 조건이 더 모일 때까지 관망하는 것이 합리적입니다."

            st.info(f"**종합 판단: {verdict}**  ·  **{action}**\\n\\n{summary}")
            with st.expander("왜 이런 판단이 나왔나요? — 쉬운 설명", expanded=True):
                st.markdown(f"**추세:** {trend_text}")
                st.markdown(f"**거래량:** {volume_text}")
                st.markdown(f"**RSI:** {rsi_text}")
                st.markdown(f"**펀딩비:** {funding_text}")
                st.markdown(f"**미결제약정(OI):** {oi_text}")
                st.markdown(f"**변동성:** {atr_text}")
                st.markdown(f"**진입 조건:** LONG 보조 조건은 {'충족' if info['long_trigger'] else '아직 미충족'}, SHORT 보조 조건은 {'충족' if info['short_trigger'] else '아직 미충족'}입니다.")
            st.caption("적합도 점수는 EMA·가격 위치·거래량·RSI·펀딩비·OI 조건을 가중 합산한 규칙 기반 점수입니다. 실제 수익 확률이나 승률(예: 70% 확률로 수익)을 의미하지 않습니다.")

            st.markdown("#### 시장·파생 데이터")
            d1, d2, d3 = st.columns(3)
            d1.metric("마크 가격", f"{info['mark']:.8g}")
            d2.metric("펀딩비", f"{info['funding']:+.4f}%")
            d3.metric("OI 5분 변화", f"{info['oi_change']:+.2f}%" if pd.notna(info["oi_change"]) else "N/A")
            st.markdown("#### 주요 지표")
            indicator_rows = [
                ["EMA 9", info["ema9"]], ["EMA 20", info["ema20"]],
                ["EMA 50", info["ema50"]], ["VWAP(20)", info["vwap"]],
                ["RSI(14)", info["rsi"]], ["ATR(14) %", info["atr_pct"]],
                ["상대 거래량", info["relvol"]]
            ]
            st.dataframe(pd.DataFrame(indicator_rows, columns=["지표", "값"]), use_container_width=True, hide_index=True)
            st.markdown("#### 선택 코인 진입 계획 계산")
            side_choice = st.radio("계획 방향", ["LONG", "SHORT"], horizontal=True, key="v9_coin_side")
            entry_default = float(info["price"])
            stop_default_pct = max(0.5, min(3.0, float(info["atr_pct"]) * 1.5 if pd.notna(info["atr_pct"]) else 1.0))
            with st.form("v9_coin_plan_form"):
                p1, p2, p3 = st.columns(3)
                plan_entry = p1.number_input("예상 진입가", min_value=0.00000001, value=entry_default, format="%.8f")
                plan_stop_pct = p2.number_input("손절 거리 (%)", min_value=0.1, max_value=20.0, value=float(stop_default_pct), step=0.1)
                plan_rr = p3.number_input("목표 손익비 (R)", min_value=1.0, max_value=8.0, value=2.0, step=0.5)
                plan_submit = st.form_submit_button("진입 계획 계산")
            if plan_submit:
                stop_price = plan_entry * (1 - plan_stop_pct/100) if side_choice == "LONG" else plan_entry * (1 + plan_stop_pct/100)
                target_price = plan_entry * (1 + plan_stop_pct*plan_rr/100) if side_choice == "LONG" else plan_entry * (1 - plan_stop_pct*plan_rr/100)
                risk_budget = capital * risk_pct / 100
                notional = min(risk_budget/(plan_stop_pct/100), capital*0.5*leverage)
                quantity = notional / plan_entry
                actual_risk = notional * plan_stop_pct/100
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("손절가", f"{stop_price:.8g}")
                q2.metric("목표가", f"{target_price:.8g}")
                q3.metric("수량", f"{quantity:.6g}")
                q4.metric("예상 손실", f"{actual_risk:.2f} USDT")
                st.caption(f"명목금액 {notional:.2f} USDT · 추정 증거금 {notional/leverage:.2f} USDT · 위험 한도 {risk_budget:.2f} USDT · {leverage}배 계산")
                if st.button("이 계획을 매매일지 입력란으로 보내기", key="v9_coin_prefill"):
                    st.session_state["prefill_trade"] = {
                        "symbol": saved["symbol"], "side": side_choice, "entry": plan_entry,
                        "stop": stop_price, "tp1": target_price, "tp2": target_price,
                        "qty": quantity, "risk": actual_risk, "margin_mode": margin_mode
                    }
                    st.success("매매일지 탭에 계획을 불러왔습니다. 매매일지 탭에서 확인 후 저장하세요.")
            st.caption("주의: 개별 분석 점수는 V7 스캐너 등급과 별개의 보조 점수이며, 백테스트로 검증된 승률이나 수익 예측이 아닙니다. 실제 진입 전 수수료·슬리피지·최소 주문 수량·청산가를 확인하세요.")
    except Exception as e:
        st.error(f"개별 코인 분석 오류: {e}")
        st.info("코인 선택 후 다시 분석하거나 잠시 뒤 재시도하세요.")

with position_tab:
    st.subheader("V7 포지션 위험 관리")
    st.caption("계정 자산 1,500 USDT · 거래당 최대 손실 2% · 일일 중단 4% · 5배 · Isolated · 동시 1개. 자동 주문은 하지 않습니다.")
    trades_now=load_trades()
    open_now=trades_now[trades_now.status=="OPEN"] if not trades_now.empty else pd.DataFrame()
    closed_now,metrics_now=trade_metrics(trades_now)
    daily_capital_loss=capital*daily_pct/100
    today_pnl=float(closed_now[closed_now.exit_date==date.today().isoformat()].net_pnl.sum()) if not closed_now.empty else 0.0
    open_risk=float((abs(open_now.entry_price-open_now.stop_price.fillna(open_now.entry_price))*open_now.quantity).sum()) if not open_now.empty else 0.0
    a,b,c,d=st.columns(4)
    a.metric("계정 자산 기준",f"{capital:,.2f} USDT")
    b.metric("거래당 최대 위험",f"{capital*risk_pct/100:.2f} USDT")
    c.metric("오늘 실현손익",f"{today_pnl:+.2f} USDT")
    d.metric("현재 미청산 위험",f"{open_risk:.2f} USDT")
    if today_pnl <= -daily_capital_loss:
        st.error(f"일일 손실 한도 도달: {today_pnl:.2f} / -{daily_capital_loss:.2f} USDT. 당일 신규 진입을 중단하세요.")
    else:
        st.info(f"오늘 실현손익 기준 잔여 손실 한도: {max(0,daily_capital_loss+today_pnl):.2f} USDT. 미실현손익과 기록 누락은 별도 확인해야 합니다.")
    if len(open_now)>=1:
        st.warning("이미 미청산 거래가 있습니다. V7은 동시 포지션 1개를 허용하므로 기존 거래를 청산 기록한 뒤 다음 거래를 검토하세요.")
        st.dataframe(open_now[["id","symbol","side","entry_price","stop_price","quantity","leverage","margin_mode","planned_risk_usdt"]],use_container_width=True,hide_index=True)
    st.divider()
    st.markdown("#### 신규 포지션 계산기")
    with st.form("v7_position_calc"):
        c1,c2,c3=st.columns(3)
        calc_symbol=c1.text_input("종목",value="SOLUSDT").upper().strip()
        calc_side=c2.selectbox("방향",["LONG","SHORT"])
        calc_mode=c3.selectbox("마진 모드",["ISOLATED","CROSSED"],index=0,format_func=lambda x:"Isolated" if x=="ISOLATED" else "Cross")
        c4,c5,c6=st.columns(3)
        calc_entry=c4.number_input("예상 진입가",min_value=0.0,value=100.0,format="%.8f")
        calc_stop=c5.number_input("손절가",min_value=0.0,value=98.5,format="%.8f")
        calc_lev=c6.number_input("레버리지",min_value=1.0,max_value=125.0,value=float(leverage),step=1.0)
        calc_risk_pct=st.number_input("이번 거래 위험률 (%)",min_value=.1,max_value=float(risk_pct),value=float(risk_pct),step=.1)
        calc_fee_pct=st.number_input("왕복 수수료·슬리피지 예산 (%)",min_value=0.0,max_value=1.0,value=.10,step=.01)
        calc_submit=st.form_submit_button("포지션 규모 계산",type="primary",use_container_width=True)
    if calc_submit:
        valid=(calc_entry>0 and calc_stop>0 and ((calc_side=="LONG" and calc_stop<calc_entry) or (calc_side=="SHORT" and calc_stop>calc_entry)))
        if not valid:
            st.error("진입가와 손절가 방향을 확인하세요. LONG 손절은 진입가 아래, SHORT 손절은 진입가 위여야 합니다.")
        else:
            stop_fraction=abs(calc_entry-calc_stop)/calc_entry
            budget=capital*calc_risk_pct/100
            cost_fraction=calc_fee_pct/100
            raw_notional=budget/(stop_fraction+cost_fraction)
            margin_budget=capital*0.50
            max_notional=margin_budget*calc_lev
            notional=min(raw_notional,max_notional)
            qty=notional/calc_entry
            stop_loss=notional*stop_fraction
            cost_est=notional*cost_fraction
            total_risk=stop_loss+cost_est
            used_margin=notional/calc_lev
            x1,x2,x3,x4=st.columns(4)
            x1.metric("주문 수량",f"{qty:.6g}")
            x2.metric("명목 포지션",f"{notional:,.2f} USDT")
            x3.metric("예상 증거금",f"{used_margin:,.2f} USDT")
            x4.metric("손절+비용 위험",f"{total_risk:.2f} USDT")
            st.write(f"손절 가격: **{calc_stop:.8g}** · 손절 예상액: **{stop_loss:.2f} USDT** · 비용 예산: **{cost_est:.2f} USDT** · 위험 한도: **{budget:.2f} USDT**")
            if notional < raw_notional:
                st.warning("증거금 사용 예산(계정 자산의 50%) 때문에 포지션을 축소했습니다.")
            if total_risk > budget+1e-8:
                st.error("계산된 총 위험이 설정 한도를 초과합니다. 거래를 건너뛰거나 수량을 줄이세요.")
            else:
                st.success("계획 위험이 설정 한도 이내입니다. 거래소의 최소 수량·호가 단위와 청산가를 주문 전에 확인하세요.")
    st.divider()
    st.markdown("#### V7 위험 관리 규칙")
    st.markdown("- 기본 마진 모드는 Isolated, 계산용 레버리지는 5배입니다. Cross는 별도 검토 없이 사용하지 않는 것을 권장합니다.")
    st.markdown("- 동시 미청산 포지션은 1개로 제한합니다.")
    st.markdown("- 거래당 계획 손실은 계정 자산의 최대 2%(30 USDT)입니다. 수수료·슬리피지 예산도 계산에 포함합니다.")
    st.markdown("- 일일 실현손실 4%(60 USDT) 도달 시 신규 진입을 중단합니다. 미실현손익은 계정에서 직접 확인해야 합니다.")
    st.markdown("- 초기 증거금 사용 예산은 계정 자산의 50%로 제한합니다. 이는 청산 방지 보장이 아닙니다.")

with journal_tab:
    st.subheader("매매 기록 입력")
    st.caption("기록은 이 프로그램 폴더의 trade_journal.db에 저장됩니다. V5/V6에서 사용한 DB 파일을 이 폴더에 복사하면 기존 매매일지를 이어서 사용할 수 있습니다.")
    pre=st.session_state.get("prefill_trade",{})
    with st.form("new_trade_form",clear_on_submit=True):
        c1,c2,c3=st.columns(3)
        entry_date=c1.date_input("진입 날짜",value=date.today())
        symbol=c2.text_input("종목 (예: SOLUSDT)",value=pre.get("symbol","")).upper().strip()
        side=c3.selectbox("방향",["LONG","SHORT"],index=0 if pre.get("side","LONG")=="LONG" else 1)
        c4,c5,c6=st.columns(3)
        entry_price=c4.number_input("진입 가격",min_value=0.0,value=float(pre.get("entry",0.0)),format="%.8f")
        quantity=c5.number_input("수량 (코인 수량)",min_value=0.0,value=float(pre.get("qty",0.0)),format="%.8f")
        lev=c6.number_input("레버리지",min_value=1.0,max_value=125.0,value=float(leverage),step=1.0)
        journal_margin=st.selectbox("마진 모드",["ISOLATED","CROSSED"],index=0,
                                    format_func=lambda x:"Isolated" if x=="ISOLATED" else "Cross")
        c7,c8,c9=st.columns(3)
        stop_price=c7.number_input("손절 가격",min_value=0.0,value=float(pre.get("stop",0.0)),format="%.8f")
        target1=c8.number_input("1차 익절 가격",min_value=0.0,value=float(pre.get("tp1",0.0)),format="%.8f")
        target2=c9.number_input("2차 익절 가격",min_value=0.0,value=float(pre.get("tp2",0.0)),format="%.8f")
        setup=st.text_input("매매 셋업",placeholder="예: 15분 상승 정렬 + 5분 EMA9 눌림")
        reason=st.text_area("진입 근거",placeholder="왜 진입했는지 기록")
        emotion=st.selectbox("진입 당시 심리",["차분함","확신","조급함","FOMO","복구 심리","피로/집중력 저하","기타"])
        notes=st.text_area("메모 / 복기",placeholder="계획 대비 잘한 점, 개선할 점")
        submitted=st.form_submit_button("매매 기록 저장",type="primary",use_container_width=True)
        if submitted:
            now_trades=load_trades()
            now_open=now_trades[now_trades.status=="OPEN"] if not now_trades.empty else pd.DataFrame()
            planned_risk=abs(entry_price-stop_price)*quantity if stop_price>0 else 0.0
            daily_limit=capital*daily_pct/100
            closed_today,_=trade_metrics(now_trades)
            today_realized=float(closed_today[closed_today.exit_date==date.today().isoformat()].net_pnl.sum()) if not closed_today.empty else 0.0
            if not symbol or entry_price<=0 or quantity<=0:
                st.error("종목, 진입 가격, 수량을 올바르게 입력하세요.")
            elif len(now_open)>=1:
                st.error("동시 포지션은 1개까지입니다. 기존 미청산 거래를 먼저 청산 기록하세요.")
            elif today_realized <= -daily_limit:
                st.error(f"오늘 실현손실이 일일 중단 한도({daily_limit:.2f} USDT)에 도달했습니다. 신규 거래를 중단하세요.")
            elif stop_price<=0 or ((side=="LONG" and stop_price>=entry_price) or (side=="SHORT" and stop_price<=entry_price)):
                st.error("손절가는 LONG은 진입가보다 낮게, SHORT은 진입가보다 높게 입력하세요.")
            elif planned_risk>capital*risk_pct/100+1e-8:
                st.error(f"손절 기준 계획 손실 {planned_risk:.2f} USDT가 거래당 한도 {capital*risk_pct/100:.2f} USDT를 초과합니다. 수량을 줄이세요.")
            else:
                add_trade((entry_date.isoformat(),None,symbol,side,"OPEN",entry_price,None,
                           stop_price or None,target1 or None,target2 or None,quantity,lev,0.0,
                           setup,reason,emotion,notes,journal_margin,planned_risk))
                st.session_state.pop("prefill_trade",None)
                st.success("매매 기록을 저장했습니다.")
                st.rerun()

    st.divider()
    st.subheader("미청산 거래 관리")
    all_trades=load_trades()
    open_df=all_trades[all_trades.status=="OPEN"] if not all_trades.empty else pd.DataFrame()
    if open_df.empty: st.info("현재 미청산으로 기록된 거래가 없습니다.")
    else:
        st.dataframe(open_df[["id","entry_date","symbol","side","entry_price","quantity","stop_price","target1","target2","leverage","setup"]],use_container_width=True,hide_index=True)
        with st.form("close_trade_form"):
            ids=open_df.id.astype(int).tolist()
            close_id=st.selectbox("청산할 거래 ID",ids)
            exit_price=st.number_input("실제 청산 가격",min_value=0.0,format="%.8f")
            exit_date=st.date_input("청산 날짜",value=date.today(),key="close_date")
            fees=st.number_input("왕복 수수료 합계 (USDT)",min_value=0.0,value=0.0,step=.01)
            close_note=st.text_input("청산 메모",placeholder="예: 1차 익절 후 잔량 손절")
            close_submit=st.form_submit_button("거래 청산 기록")
            if close_submit:
                if exit_price<=0: st.error("청산 가격을 입력하세요.")
                else:
                    close_trade(close_id,exit_price,exit_date.isoformat(),fees,close_note)
                    st.success("청산 내역을 저장했습니다.")
                    st.rerun()

    st.divider()
    st.subheader("전체 매매 기록")
    all_trades=load_trades()
    if all_trades.empty: st.info("아직 기록된 거래가 없습니다.")
    else:
        closed_df,met=trade_metrics(all_trades)
        view=all_trades.copy()
        if not closed_df.empty:
            pnl_map=closed_df.set_index("id").net_pnl.to_dict()
            view["실현손익(USDT)"]=view.id.map(pnl_map)
        st.dataframe(view,use_container_width=True,hide_index=True)
        st.download_button("매매일지 CSV 다운로드",all_trades.to_csv(index=False).encode("utf-8-sig"),"trade_journal_v7.csv","text/csv")
        with st.form("delete_trade_form"):
            del_id=st.selectbox("삭제할 기록 ID",all_trades.id.astype(int).tolist())
            confirm=st.checkbox("선택한 기록을 영구 삭제하는 것에 동의합니다.")
            del_submit=st.form_submit_button("선택 기록 삭제")
            if del_submit:
                if confirm:
                    delete_trade(del_id)
                    st.success("기록을 삭제했습니다.")
                    st.rerun()
                else: st.warning("삭제 확인 체크박스를 선택하세요.")

with stats_tab:
    st.subheader("매매 성과 대시보드")
    trades=load_trades()
    closed,met=trade_metrics(trades)
    if met["count"]==0:
        st.info("청산된 거래가 기록되면 승률, 손익, Profit Factor와 성과 차트가 표시됩니다.")
    else:
        c1,c2,c3,c4=st.columns(4)
        c1.metric("청산 거래",met["count"])
        c2.metric("승률",f'{met["win_rate"]:.1f}%')
        c3.metric("누적 순손익",f'{met["net"]:+.2f} USDT')
        pf="∞" if np.isinf(met["pf"]) else f'{met["pf"]:.2f}'
        c4.metric("Profit Factor",pf)
        c5,c6,c7,c8=st.columns(4)
        c5.metric("평균 수익",f'{met["avg_win"]:+.2f} USDT')
        c6.metric("평균 손실",f'{met["avg_loss"]:+.2f} USDT')
        c7.metric("거래당 기대값",f'{met["expectancy"]:+.2f} USDT')
        c8.metric("최대 연속 손실",f'{met["max_loss_streak"]}회')
        closed=closed.sort_values(["exit_date","id"])
        closed["누적 손익"]=closed.net_pnl.cumsum()
        st.subheader("누적 손익")
        st.line_chart(closed.set_index("exit_date")["누적 손익"])
        st.subheader("종목별 성과")
        by_symbol=closed.groupby("symbol",as_index=False).agg(거래수=("id","count"),순손익=("net_pnl","sum"),평균수익률=("return_pct_on_entry_notional","mean"))
        st.dataframe(by_symbol.sort_values("순손익",ascending=False),use_container_width=True,hide_index=True)
        st.subheader("방향별 성과")
        by_side=closed.groupby("side",as_index=False).agg(거래수=("id","count"),순손익=("net_pnl","sum"),승률=("net_pnl",lambda x:(x>0).mean()*100))
        st.dataframe(by_side,use_container_width=True,hide_index=True)
        st.caption("Profit Factor = 총 이익 거래의 순이익 합계 ÷ 손실 거래의 손실 절대값 합계. 수수료 입력이 누락되면 순손익이 실제보다 크게 표시될 수 있습니다.")

st.divider()
st.caption("위 도구는 수동 매매 기록·분석 보조용입니다. 거래소 계정 연결이나 자동 주문은 하지 않습니다. 성과는 기록 정확도에 의존하며 미래 수익을 보장하지 않습니다. 포지션 계산은 손절 거리와 비용 예산 기반의 추정치입니다. 일일 손실 감시는 저장된 실현손익 기준이며 미실현손익·누락 거래는 자동 감지하지 못합니다. 수수료·슬리피지·펀딩·청산가·거래소 수량 단위는 별도 확인해야 합니다.")
