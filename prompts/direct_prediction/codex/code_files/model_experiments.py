import os
os.environ['OMP_NUM_THREADS']='4'
import pandas as pd, numpy as np, lightgbm as lgb, json, time
from sklearn.metrics import precision_recall_curve, roc_auc_score, log_loss
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
import pickle
train=pd.read_csv('train_large.csv'); test=pd.read_csv('test_features.csv')
def features(df, extended=True):
    x=df.drop(columns=['id','delayed','date','sched_dep','sched_arr'],errors='ignore').copy()
    d=pd.to_datetime(df.date)
    x['month']=d.dt.month
    x['day_of_month']=d.dt.day
    x['day_of_year']=d.dt.dayofyear
    for c in ['sched_dep','sched_arr']:
        t=df[c].str.split(':',expand=True).astype(int)
        x[c+'_minute']=t[0]*60+t[1]
    x['route']=df.origin+'_'+df.dest
    x['airline_origin']=df.airline+'_'+df.origin
    if extended:
        x['airline_dest']=df.airline+'_'+df.dest
        x['temperature_range']=df.origin_tmax_c-df.origin_tmin_c
        x['temp_diff']=df.origin_tmax_c-df.dest_tmax_c
        x['speed']=df.distance_mi/(df.sched_minutes+1)
        x['time_offset']=((x.sched_arr_minute-x.sched_dep_minute-df.sched_minutes+720)%1440)-720
        x['origin_freezing']=(df.origin_tmin_c<0).astype(int)
        x['max_precip']=df[['origin_precip_mm','dest_precip_mm']].max(axis=1)
        x['max_snow']=df[['origin_snow_mm','dest_snow_mm']].max(axis=1)
        x['max_wind']=df[['origin_wind_kmh','dest_wind_kmh']].max(axis=1)
    for c in x.select_dtypes('object'): x[c]=pd.Categorical(x[c],categories=sorted(set(train.get(c, pd.Series(dtype=str)).dropna()) | set(x[c].dropna())))
    return x
# Build shared category vocabulary without target information.
allx=features(pd.concat([train,test],ignore_index=True)); X=allx.iloc[:len(train)].copy(); XT=allx.iloc[len(train):].copy(); y=train.delayed
tr=train.date<'2019-01-01'; va=~tr; h2=(train.date>='2019-07-01').to_numpy()[va]
def metrics(y,p):
    pr,re,th=precision_recall_curve(y,p); f=2*pr*re/(pr+re+1e-15); i=np.argmax(f[:-1]);
    return dict(f1=float(f[i]),threshold=float(th[i]),auc=float(roc_auc_score(y,p)),loss=float(log_loss(y,p)))
results=[]; preds={}
for leaves,leaf,reg in [(4,100,3),(7,100,3),(12,100,5),(20,100,10),(31,100,10),(12,50,5),(7,200,10),(20,200,10),(7,50,1),(4,200,10)]:
    model=lgb.LGBMClassifier(n_estimators=800,learning_rate=.025,num_leaves=leaves,min_child_samples=leaf,reg_lambda=reg,colsample_bytree=.9,verbosity=-1,n_jobs=4,cat_smooth=20,cat_l2=10,max_cat_to_onehot=8)
    model.fit(X[tr],y[tr])
    for it in [100,200,400,600,800]:
        p=model.predict_proba(X[va],num_iteration=it)[:,1]; name=f'lgb_{leaves}_{leaf}_{reg}_{it}'; m=metrics(y[va],p); mh=metrics(y[va].to_numpy()[h2],p[h2]);
        results.append(dict(name=name,**m,h2_f1=mh['f1'],h2_threshold=mh['threshold'])); preds[name]=p
    print('completed',leaves,leaf,reg,flush=True)
# Smooth additive model with separate effects for categorical variables and numerical splines.
cat=list(X.select_dtypes('category').columns)+['day_of_week','month']; num=[c for c in X if c not in cat]
for knots in [3,5,8]:
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),('num',make_pipeline(SimpleImputer(add_indicator=True),SplineTransformer(n_knots=knots,degree=2),StandardScaler(with_mean=False)),num)])
    a=pre.fit_transform(X[tr]); b=pre.transform(X[va])
    for C in [.01,.1,1,10]:
        model=LogisticRegression(C=C,max_iter=1200,solver='lbfgs');model.fit(a,y[tr]);p=model.predict_proba(b)[:,1]; name=f'log_{knots}_{C}';m=metrics(y[va],p);mh=metrics(y[va].to_numpy()[h2],p[h2]);results.append(dict(name=name,**m,h2_f1=mh['f1'],h2_threshold=mh['threshold']));preds[name]=p
    print('completed spline',knots,flush=True)
r=pd.DataFrame(results);r.to_csv('validation_results.csv',index=False)
with open('validation_state.pkl','wb') as f:pickle.dump((X,XT,y,tr,va,h2,preds),f)
print(r.sort_values('f1',ascending=False).head(20).to_string(index=False),flush=True)
print('H2 ranking',r.sort_values('h2_f1',ascending=False).head(15).to_string(index=False),flush=True)
