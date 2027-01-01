import os, sys, json, time, warnings
from datetime import datetime, timedelta
import numpy as np, pandas as pd, requests

warnings.filterwarnings('ignore')

# GitHub Secrets se token lega (Public repo me token khula na chhodein)
TG_TOKEN = os.environ.get('TG_TOKEN') or 'YOUR_TELEGRAM_BOT_TOKEN'
CID = os.environ.get('CID') or 'YOUR_CHAT_ID'

API_HOST = 'api.' + 'tele' + 'gram.org'
STATE_FILE = 'mcx_pro_master_state.json'


# Energy (09:15 - 23:00 IST) aur Bullion (17:30 - 22:30 US Session IST)
MCX_MASTER_CONFIG = {
    'CRUDEOIL':   {'sym': 'CL=F', 'mult': 85.0,   'start': 915,  'end': 2300, 'tag': 'ENERGY'},
    'NATURALGAS': {'sym': 'NG=F', 'mult': 85.0,   'start': 915,  'end': 2300, 'tag': 'ENERGY'},
    'GOLDM':      {'sym': 'GC=F', 'mult': 31.0,   'start': 1730, 'end': 2230, 'tag': 'BULLION (US)'},
    'SILVERM':    {'sym': 'SI=F', 'mult': 3100.0, 'start': 1730, 'end': 2230, 'tag': 'BULLION (US)'}
}

def send_msg(txt):
    try:
        r = requests.post(
            'https://' + API_HOST + '/bot' + TG_TOKEN + '/sendMessage',
            json={'chat_id': CID, 'text': txt, 'parse_mode': 'HTML'},
            timeout=10
        )
        print(f"[{datetime.now().strftime('%H:%M:%S')}] MCX Pro Bot TG Status: {r.status_code}")
    except Exception as e:
        print('TG Err:', e)

def fetch_bars(sym, interval, rng):
    y_base = 'https://query1.' + 'finance.' + 'yahoo.com'
    url = f"{y_base}/v8/finance/chart/{sym}?interval={interval}&range={rng}"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    try:
        r = requests.get(url, headers=headers, timeout=12)
        if r.status_code != 200:
            return pd.DataFrame()
        res = r.json().get('chart', {}).get('result')
        if not res:
            return pd.DataFrame()
        data = res[0]
        ts = data.get('timestamp', [])
        q = data['indicators']['quote'][0]
        rows = []
        for i, t in enumerate(ts):
            if q['close'][i] is None or q['open'][i] is None:
                continue
            dt_ist = datetime.utcfromtimestamp(t) + timedelta(hours=5, minutes=30)
            rows.append({
                'dt': dt_ist,
                'date': dt_ist.strftime('%Y-%m-%d'),
                'Open': float(q['open'][i]),
                'High': float(q['high'][i]),
                'Low': float(q['low'][i]),
                'Close': float(q['close'][i]),
                'Volume': float(q['volume'][i] or 1)
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Fetch Err ({sym}):", e)
        return pd.DataFrame()

def rsi(s, p=9):
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/p, adjust=False).mean()
    return 100 - (100 / (1 + (g / l.replace(0, np.nan))))

def wma(s, p=21):
    w = np.arange(1, p + 1)
    return s.rolling(p).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)

def atr(df, p=14):
    h, l, c = df['High'], df['Low'], df['Close'].shift(1)
    tr = pd.concat([h - l, (h - c).abs(), (l - c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/p, adjust=False).mean()

def kvo(df, f=8, sl=13, sg=21):
    hlc = df['High'] + df['Low'] + df['Close']
    tr = np.where(hlc.diff() == 0, -1, np.where(hlc.diff() > 0, 1, -1))
    dm = df['High'] - df['Low']
    cm = np.zeros(len(df))
    for i in range(1, len(df)):
        cm[i] = (cm[i-1] + dm.iloc[i]) if tr[i] == tr[i-1] else (dm.iloc[i-1] + dm.iloc[i])
    vf = pd.Series(df['Volume'].replace(0, 1) * np.abs(2 * (dm / np.where(cm == 0, 1, cm)) - 1) * tr * 100, index=df.index)
    k = vf.ewm(span=f, adjust=False).mean() - vf.ewm(span=sl, adjust=False).mean()
    return k, k.ewm(span=sg, adjust=False).mean()

def add_pro_indicators(df):
    df = df.copy()
    df['R'] = rsi(df['Close'], 9)
    df['TF'] = df['R'].ewm(span=3, adjust=False).mean()
    df['TS'] = wma(df['R'], 21)
    df['EMA21'] = df['Close'].ewm(span=21, adjust=False).mean()
    df['ATR'] = atr(df, 14)
    df['K'], df['KS'] = kvo(df)
    
    tp = (df['High'] + df['Low'] + df['Close']) / 3
    df['tp_v'] = tp * df['Volume']
    df['V'] = df.groupby('date')['tp_v'].cumsum() / df.groupby('date')['Volume'].cumsum()
    
    # Pro Momentum Conditions (RSI > 55 for Bull, RSI < 45 for Bear)
    df['BULL'] = (df['R'] > df['TS']) & (df['TF'] > df['TS']) & (df['R'] > 55) & (df['K'] > df['KS']) & (df['Close'] > df['EMA21']) & (df['Close'] > df['V'])
    df['BEAR'] = (df['R'] < df['TS']) & (df['TF'] < df['TS']) & (df['R'] < 45) & (df['K'] < df['KS']) & (df['Close'] < df['EMA21']) & (df['Close'] < df['V'])
    return df

def run_mcx_pro_master(test_mode=False):
    ist = datetime.utcnow() + timedelta(hours=5, minutes=30)
    tstr = ist.strftime('%Y-%m-%d')
    hm = ist.hour * 100 + ist.minute
    
    if not test_mode and (hm < 900 or hm > 2330):
        print(f"[{ist.strftime('%H:%M:%S')}] MCX Market Closed.")
        return

    # Overnight active positions ko safe rakhne ke liye date reset mein pos preserve kiya hai
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r') as f:
                state = json.load(f)
        except Exception:
            state = {'date': tstr, 'pos': {}, 'last_bucket': {}}
    else:
        state = {'date': tstr, 'pos': {}, 'last_bucket': {}}

    if state.get('date') != tstr:
        state['date'] = tstr
        state['last_bucket'] = {}

    b15_key = f"{tstr}_{ist.hour:02d}:{(ist.minute // 15) * 15:02d}"

    for comm, cfg in MCX_MASTER_CONFIG.items():
        df_1h = fetch_bars(cfg['sym'], '60m', '15d')
        df_15m = fetch_bars(cfg['sym'], '15m', '7d')
        if len(df_1h) < 25 or len(df_15m) < 25:
            continue

        mult = cfg['mult']
        for col in ['Open', 'High', 'Low', 'Close']:
            df_1h[col] *= mult
            df_15m[col] *= mult

        df_1h = add_pro_indicators(df_1h)
        df_15m = add_pro_indicators(df_15m)

        r1h = df_1h.iloc[-1]
        r15 = df_15m.iloc[-1]

        sig_1h = 'BULL' if r1h['BULL'] else ('BEAR' if r1h['BEAR'] else 'NEUTRAL')
        sig_15m = 'BULL' if r15['BULL'] else ('BEAR' if r15['BEAR'] else 'NEUTRAL')

        cls_p = float(r15['Close'])
        vw_p = float(r15['V'])
        ema21 = float(r15['EMA21'])
        atr_v = float(r15['ATR'])
        rsi_v = float(r15['R'])

        print(f"[{ist.strftime('%H:%M:%S')}] [{cfg['tag']}] {comm}: Price={cls_p:.1f} | RSI={rsi_v:.1f} | 1H={sig_1h} | 15M={sig_15m} | EMA21={ema21:.1f} | VWAP={vw_p:.1f}")

        p = state['pos'].get(comm, {'active': False, 'side': '', 'entry': 0.0, 'sl': 0.0})

        if p['active']:
            # 1.5x ATR SL ya 21 EMA Trailing Exit
            if p['side'] == 'BUY' and (cls_p <= p['sl'] or cls_p < ema21):
                pnl = cls_p - p['entry']
                reason = "1.5x ATR SL Hit" if cls_p <= p['sl'] else "21 EMA Trail Exit"
                send_msg(
                    f"🛑 <b>MCX PRO EXIT (BUY): {comm} FUT</b>\n"
                    f"Reason: {reason}\n"
                    f"Entry: {p['entry']:.1f} | Exit: {cls_p:.1f}\n"
                    f"Net PnL: <b>{pnl:+.2f} pts</b>"
                )
                state['pos'][comm] = {'active': False}
            elif p['side'] == 'SELL' and (cls_p >= p['sl'] or cls_p > ema21):
                pnl = p['entry'] - cls_p
                reason = "1.5x ATR SL Hit" if cls_p >= p['sl'] else "21 EMA Trail Exit"
                send_msg(
                    f"🛑 <b>MCX PRO EXIT (SELL): {comm} FUT</b>\n"
                    f"Reason: {reason}\n"
                    f"Entry: {p['entry']:.1f} | Exit: {cls_p:.1f}\n"
                    f"Net PnL: <b>{pnl:+.2f} pts</b>"
                )
                state['pos'][comm] = {'active': False}

        elif (test_mode or (cfg['start'] <= hm <= cfg['end'])) and state['last_bucket'].get(comm) != b15_key:
            if sig_1h == 'BULL' and sig_15m == 'BULL':
                sl_val = cls_p - (1.5 * atr_v)
                state['pos'][comm] = {'active': True, 'side': 'BUY', 'entry': cls_p, 'sl': sl_val}
                state['last_bucket'][comm] = b15_key
                send_msg(
                    f"🟢 <b>MCX PRO {cfg['tag']}: BUY {comm} FUT</b>\n"
                    f"Setup: 1H + 15M BULL (RSI: {rsi_v:.1f} &gt; 55)\n"
                    f"Entry: <b>{cls_p:.1f}</b> | SL (1.5x ATR): <b>{sl_val:.1f}</b>\n"
                    f"Trail: 21 EMA ({ema21:.1f}) | VWAP: {vw_p:.1f}"
                )
            elif sig_1h == 'BEAR' and sig_15m == 'BEAR':
                sl_val = cls_p + (1.5 * atr_v)
                state['pos'][comm] = {'active': True, 'side': 'SELL', 'entry': cls_p, 'sl': sl_val}
                state['last_bucket'][comm] = b15_key
                send_msg(
                    f"🔴 <b>MCX PRO {cfg['tag']}: SELL {comm} FUT</b>\n"
                    f"Setup: 1H + 15M BEAR (RSI: {rsi_v:.1f} &lt; 45)\n"
                    f"Entry: <b>{cls_p:.1f}</b> | SL (1.5x ATR): <b>{sl_val:.1f}</b>\n"
                    f"Trail: 21 EMA ({ema21:.1f}) | VWAP: {vw_p:.1f}"
                )

    with open(STATE_FILE, 'w') as f:
        json.dump(state, f)

if __name__ == '__main__':
    if '--test' in sys.argv:
        if os.path.exists(STATE_FILE):
            os.remove(STATE_FILE)
        send_msg("✅ <b>TEST:</b> MCX Pro Master Bot (RSI 55/45 + 1.5x ATR + 21 EMA) Connected!")
        run_mcx_pro_master(test_mode=True)
    elif '--once' in sys.argv:
        run_mcx_pro_master(test_mode=False)
    else:
        print("MCX Pro Master Live Bot Started (Press Ctrl+C to stop)...")
        while True:
            run_mcx_pro_master(test_mode=False)
            time.sleep(60)
