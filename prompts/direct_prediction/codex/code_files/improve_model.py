import os
os.environ['OMP_NUM_THREADS']='4'
import pandas as pd,numpy as np,pickle,lightgbm as lgb
from sklearn.metrics import precision_recall_curve,roc_auc_score,log_loss,f1_score
with open('validation_state.pkl','rb') as f:X,XT,y,tr,va,h2,preds=pickle.load(f)
def report(y,p):
 a,b,t=precision_recall_curve(y,p);f=2*a*b/(a+b+1e-15);i=np.argmax(f[:-1]);return round(f[i],5),round(t[i],5),round(roc_auc_score(y,p),5)
raw=pd.read_csv('train_large.csv'); test=pd.read_csv('test_features.csv'); full=pd.concat([raw,test],ignore_index=True)
wx=full.groupby(['date','origin'])[['origin_wind_kmh','origin_tmin_c','origin_pressure_hpa']].first(); wx.index.names=['date','dest']; wx=full[['date','dest']].join(wx,on=['date','dest'])
XX=pd.concat([X,XT],ignore_index=True)
XX['dest_wind_kmh']=XX.dest_wind_kmh.fillna(wx.origin_wind_kmh)
XX['dest_tmin']=wx.origin_tmin_c
XX['dest_pressure']=wx.origin_pressure_hpa
for c in ['origin_tmax_c','origin_tmin_c','origin_wind_kmh','origin_pressure_hpa','dest_tmax_c']:
    med=XX.groupby(['origin' if c.startswith('origin') else 'dest','month'],observed=True)[c].transform('median');XX[c+'_anomaly']=XX[c]-med
for side in ['origin','dest']:
    w=full.groupby(['date',side])[[side+'_precip_mm',side+'_snow_mm',side+'_wind_kmh']].first()
    day=w.groupby('date').mean(); day.columns=['network_'+c for c in day.columns]
    for c in day: XX[c]=full.date.map(day[c])
dates=pd.to_datetime(full.date); XX['month_sin']=np.sin(dates.dt.dayofyear*2*np.pi/365.25);XX['month_cos']=np.cos(dates.dt.dayofyear*2*np.pi/365.25)
newpred={}; res=[]
for variant in ['base','weather','compact','simple']:
    Z=pd.concat([X,XT],ignore_index=True) if variant=='base' else XX.copy()
    if variant in ['compact','simple']:Z=Z.drop(columns=['route','airline_dest','airline_origin','day_of_month','day_of_year'])
    if variant=='simple':Z=Z.drop(columns=[c for c in Z if 'network_' in c or 'anomaly' in c or c in ['dest_tmin','dest_pressure','temp_diff','speed','time_offset']])
    for leaves,leaf,reg,it in [(7,50,1,200),(12,50,5,100),(20,100,10,100),(31,100,10,100),(7,100,3,300)]:
        name=f'{variant}_{leaves}_{leaf}_{reg}_{it}';m=lgb.LGBMClassifier(n_estimators=it,learning_rate=.025,num_leaves=leaves,min_child_samples=leaf,reg_lambda=reg,colsample_bytree=.9,verbosity=-1,n_jobs=4,cat_smooth=20,cat_l2=10,max_cat_to_onehot=8);m.fit(Z.iloc[:len(y)][tr],y[tr]);p=m.predict_proba(Z.iloc[:len(y)][va])[:,1];newpred[name]=p;res.append((name,*report(y[va],p),*report(y[va].to_numpy()[h2],p[h2])))
    print(variant,res[-5:],flush=True)
base=np.mean([preds[n] for n in ['lgb_12_50_5_100','lgb_20_100_10_100','lgb_31_100_10_100','lgb_7_50_1_200']],axis=0)
for w in [0,.25,.5,.75,1]:
    p=(1-w)*base+w*preds['log_5_0.01']; print('blend logistic',w,report(y[va],p),report(y[va].to_numpy()[h2],p[h2]),flush=True)
with open('stage2_state.pkl','wb') as f:pickle.dump((XX,newpred,res),f)
