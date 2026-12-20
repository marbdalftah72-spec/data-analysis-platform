import sys, time, random, math, json, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from df_core import DataFrame
from query_sql import QueryEngine
import stats_engine as st
import timeseries as ts
from report_gen import generate_html_report, generate_json_summary, profile_dataset

random.seed(42)
regions=['Cairo','Giza','Alexandria','Mansoura','Ismailia','Luxor']
products=['Laptop','Phone','Tablet','Monitor','Keyboard','Mouse','Printer','Camera']
channels=['Online','Store','Partner']
N=100000
rows=[]
t0=time.time()
for i in range(N):
    day=i%730
    seasonal=1+0.3*math.sin(2*math.pi*day/365)+0.15*math.sin(2*math.pi*day/7)
    price=random.choice([500,1200,3000,8000,15000,25000])
    qty=max(1,int(random.gauss(3,1.5)*seasonal))
    rev=price*qty*random.uniform(0.9,1.1)
    rows.append({'day':day,'region':random.choice(regions),'product':random.choice(products),
                 'channel':random.choice(channels),'price':price,'qty':qty,
                 'revenue':round(rev,2),'profit':round(rev*random.uniform(0.05,0.35),2),
                 'discount':round(random.uniform(0,0.3),3) if random.random()>0.02 else None})
gen=time.time()-t0
df=DataFrame(rows)
t0=time.time(); g=df.groupby('region').agg({'revenue':'sum','profit':'mean','qty':'sum'}); t_group=time.time()-t0
t0=time.time(); eng=QueryEngine({'sales':rows}); q=eng.execute("SELECT channel, COUNT(*) n, AVG(revenue) avg_rev FROM sales WHERE revenue>5000 GROUP BY channel ORDER BY avg_rev DESC"); t_sql=time.time()-t0
rev=[r['revenue'] for r in rows[:50000]]
t0=time.time(); desc=st.describe(rev); corr=st.pearson_r([r['price'] for r in rows[:20000]],[r['revenue'] for r in rows[:20000]]); t_stats=time.time()-t0
daily=[0.0]*730
for r in rows: daily[r['day']]+=r['revenue']
t0=time.time(); hw=ts.holt_winters(daily,7); fc=hw.forecast(30); bt=ts.rolling_origin_backtest(daily, lambda tr,h: ts.holt_winters(tr,7).forecast(h), horizon=7, initial_train=365, step=90); t_ts=time.time()-t0
t0=time.time(); prof=profile_dataset(rows[:5000],'sales'); html=generate_html_report(prof); summ=generate_json_summary(prof); t_rep=time.time()-t0
out={'rows':N,'gen_s':round(gen,2),'groupby_s':round(t_group,3),'sql_s':round(t_sql,3),'stats_s':round(t_stats,3),
 'timeseries_s':round(t_ts,2),'report_s':round(t_rep,2),'total_revenue':round(sum(daily),2),
 'mean_revenue':round(desc['mean'],2) if isinstance(desc,dict) and 'mean' in desc else None,
 'corr_price_revenue':round(corr,4),
 'sql_result':q,'forecast_30d_total':round(sum(fc),2),'backtest':str(bt)[:300],'report_html_kb':round(len(html)/1024,1)}
print(json.dumps(out,indent=1,default=str))
os.makedirs('results',exist_ok=True)
open('results/benchmark.json','w').write(json.dumps(out,indent=1,default=str))
