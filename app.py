import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).parent
st.set_page_config(page_title='WinGo Analytics Lab',layout='wide')
db=sqlite3.connect(ROOT/'history.db')
db.execute('CREATE TABLE IF NOT EXISTS results (id INTEGER PRIMARY KEY, number INTEGER NOT NULL CHECK(number BETWEEN 0 AND 9))')
db.execute('CREATE TABLE IF NOT EXISTS forecasts (id INTEGER PRIMARY KEY, probs TEXT NOT NULL, actual INTEGER)')
db.commit()

def load_csv(file,reverse=False):
    frame=pd.read_csv(file)
    values=pd.to_numeric(frame['result'],errors='raise')
    if not values.between(0,9).all() or not (values%1==0).all(): raise ValueError('Results must be integers 0–9')
    return values.astype(int).tolist()[::-1] if reverse else values.astype(int).tolist()

def distribution(history,method):
    if method=='Uniform baseline': return np.ones(10)/10
    counts=np.bincount(history,minlength=10).astype(float)+1
    if method=='Recent frequency': counts=np.bincount(history[-30:],minlength=10).astype(float)+1
    if method=='Markov transition' and history:
        counts=np.ones(10)
        for a,b in zip(history[:-1],history[1:]):
            if a==history[-1]: counts[b]+=1
    return counts/counts.sum()

def side(n): return 'Big' if n>=5 else 'Small'
def colour(n): return ('Red + Violet' if n==0 else 'Green + Violet' if n==5 else 'Red' if n%2==0 else 'Green')
def predictions(p):
    return int(np.argmax(p)), 'Big' if p[5:].sum()>p[:5].sum() else 'Small', 'Red' if p[::2].sum()>=p[1::2].sum() else 'Green'
def actuals(n): return n,side(n),'Red' if n%2==0 else 'Green'

st.title('WinGo 30s | Analytics Lab')
st.warning('Research only. Historical frequencies do not establish future predictability or profitability. No live game connection.')
if not db.execute('SELECT 1 FROM results LIMIT 1').fetchone():
    st.info('Choose the chronological order of your original CSV before importing.')
    reverse=st.checkbox('Original CSV is newest first',value=True)
    if st.button('Import included CSV'):
        db.executemany('INSERT INTO results(number) VALUES (?)',[(n,) for n in load_csv(ROOT/'history.csv',reverse)])
        db.commit(); st.rerun()
with st.sidebar:
    st.header('Data management')
    upload=st.file_uploader('CSV with result column',type='csv')
    rev=st.checkbox('Uploaded CSV newest first',value=True)
    st.caption('Append only new, non-overlapping rounds. CSV has no unique round IDs; duplicates cannot be detected reliably.')
    if upload and st.button('Append CSV'):
        try:
            if db.execute('SELECT 1 FROM forecasts WHERE actual IS NULL').fetchone(): raise ValueError('Resolve pending forecast before bulk import.')
            db.executemany('INSERT INTO results(number) VALUES (?)',[(n,) for n in load_csv(upload,rev)])
            db.commit(); st.rerun()
        except Exception as e: st.error(str(e))
    n=st.number_input('Next actual result',0,9,0)
    if st.button('Record actual result'):
        db.execute('INSERT INTO results(number) VALUES (?)',(int(n),))
        db.execute('UPDATE forecasts SET actual=? WHERE actual IS NULL',(int(n),))
        db.commit(); st.rerun()
h=[r[0] for r in db.execute('SELECT number FROM results ORDER BY id')]
st.metric('Stored rounds',len(h))
methods=['Uniform baseline','Historical frequency','Recent frequency','Markov transition']
t1,t2,t3,t4=st.tabs(['Historical probabilities','Backtest','Forecast journal','Risk education'])
with t1:
    if h:
        p=np.bincount(h,minlength=10)/len(h)
        st.bar_chart(pd.DataFrame({'Observed frequency':p},index=list(range(10))))
        st.dataframe(pd.DataFrame({'Outcome':['Small','Big','Red','Green','Violet'],'Observed frequency':[p[:5].sum(),p[5:].sum(),p[::2].sum(),p[1::2].sum(),p[0]+p[5]]}))
        st.caption('Violet overlaps red and green. These are descriptive frequencies, not reliable next-round odds.')
    else: st.info('Import results first.')
with t2:
    st.subheader('Walk-forward evaluation')
    st.caption('Each model uses only earlier rounds. First 20 rounds are warm-up. Comparing models on the same sample does not establish an independent advantage.')
    rows=[]
    for method in methods:
        hits=[]; scores=[]
        for i in range(20,len(h)):
            p=distribution(h[:i],method)
            hits.append([a==b for a,b in zip(predictions(p),actuals(h[i]))]); scores.append(-np.log(p[h[i]]))
        if hits:
            a=np.mean(hits,axis=0)*100
            rows.append([method,len(hits),*a,100-a[1],np.mean(scores)])
    if rows: st.dataframe(pd.DataFrame(rows,columns=['Model','Test rounds','Number accuracy %','Side accuracy %','Colour accuracy %','Side error %','Log loss']))
    else: st.info('At least 21 rounds required.')
with t3:
    st.subheader('Baseline forecast journal')
    st.caption('Record a uniform random-model probability forecast before observing the next result. This journal is for testing calibration, not selecting wagers.')
    import json
    if st.button('Record next baseline forecast',disabled=bool(db.execute('SELECT 1 FROM forecasts WHERE actual IS NULL').fetchone())):
        db.execute('INSERT INTO forecasts(probs) VALUES (?)',(json.dumps([0.1]*10),)); db.commit(); st.rerun()
    records=[]
    for i,p,a in db.execute('SELECT id,probs,actual FROM forecasts ORDER BY id'):
        records.append({'Forecast':i,'Expected number probability':'10% each','Expected side probability':'50% each','Actual':a,'Actual side':side(a) if a is not None else 'Pending','Actual colour':colour(a) if a is not None else 'Pending'})
    st.dataframe(pd.DataFrame(records))
    st.download_button('Export journal',pd.DataFrame(records).to_csv(index=False),'journal.csv')
with t4:
    st.subheader('Illustrative expected loss')
    st.caption('Assumes independent uniform outcomes and a hypothetical payout, not verified WinGo terms.')
    payout=st.number_input('Illustrative total payout multiplier',min_value=1.0,max_value=2.0,value=1.96)
    exposure=st.number_input('Hypothetical total amount wagered (₹)',min_value=0.0,value=1000.0)
    st.metric('Expected net result (₹)',f'{exposure*(0.5*payout-1):.2f}')
    st.metric('Expected loss as % of exposure',f'{100*(1-0.5*payout):.2f}%')
    st.write('Actual losses can exceed the expected loss. The entire amount wagered may be lost.')
st.download_button('Export stored results',pd.DataFrame({'result':h,'side':[side(n) for n in h],'colour':[colour(n) for n in h]}).to_csv(index=False),'results.csv')
