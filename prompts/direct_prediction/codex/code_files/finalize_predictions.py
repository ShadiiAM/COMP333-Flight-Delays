import os
os.environ['OMP_NUM_THREADS']='4'
import pandas as pd,numpy as np,pickle,json,lightgbm as lgb
from sklearn.preprocessing import OneHotEncoder,SplineTransformer,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,roc_auc_score,precision_score,recall_score
with open('validation_state.pkl','rb') as f:X,XT,y,tr,va,h2,preds=pickle.load(f)
with open('stage2_state.pkl','rb') as f:XX,more,res=pickle.load(f)
WX=XX.iloc[:len(y)];WT=XX.iloc[len(y):];raw=pd.read_csv('train_large.csv');test=pd.read_csv('test_features.csv')
configs=[(12,50,5,100),(20,100,10,100),(31,100,10,100),(7,50,1,200)]
def fit_predict(mask,idx,predict_test=False):
    pp=[]
    for Z,T in [(X,XT),(WX,WT)]:
        sub=[]
        for leaves,leaf,reg,it in configs:
            model=lgb.LGBMClassifier(n_estimators=it,learning_rate=.025,num_leaves=leaves,min_child_samples=leaf,reg_lambda=reg,colsample_bytree=.9,verbosity=-1,n_jobs=4,cat_smooth=20,cat_l2=10,max_cat_to_onehot=8)
            model.fit(Z.loc[mask],y.loc[mask]);sub.append(model.predict_proba(T if predict_test else Z.loc[idx])[:,1])
        pp.append(np.mean(sub,axis=0))
    cat=list(X.select_dtypes('category').columns)+['day_of_week','month'];num=[c for c in X if c not in cat]
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cat),('num',make_pipeline(SimpleImputer(add_indicator=True),SplineTransformer(n_knots=5,degree=2),StandardScaler(with_mean=False)),num)])
    a=pre.fit_transform(X.loc[mask]);b=pre.transform(XT if predict_test else X.loc[idx]);model=LogisticRegression(C=.01,max_iter=3000,solver='lbfgs');model.fit(a,y.loc[mask]);pp.append(model.predict_proba(b)[:,1])
    return .375*pp[0]+.375*pp[1]+.25*pp[2]
oldbase=np.mean([preds['lgb_'+ '_'.join(map(str,c))] for c in configs],axis=0)
oldwx=np.mean([more['weather_'+ '_'.join(map(str,c))] for c in configs],axis=0)
p1=.375*oldbase+.375*oldwx+.25*preds['log_5_0.01'];y1=y[va].to_numpy()
tr2=raw.date<'2019-07-01';va2=~tr2;p2=fit_predict(tr2,va2);y2=y[va2].to_numpy()
grid=np.arange(.12,.281,.001)
s1=np.array([f1_score(y1,p1>=t) for t in grid]);s2=np.array([f1_score(y2,p2>=t) for t in grid]);scores=(s1+s2)/2
# Average neighboring cutoffs to avoid relying on a single lucky boundary.
smoothed=np.convolve(scores,np.ones(11)/11,mode='valid');best=np.argmax(smoothed)+5;threshold=float(round(grid[best],3))
print('threshold',threshold,'individual optima',grid[np.argmax(s1)],grid[np.argmax(s2)],flush=True)
metrics={'threshold':threshold,'validation_2019':{'f1':f1_score(y1,p1>=threshold),'auc':roc_auc_score(y1,p1),'precision':precision_score(y1,p1>=threshold),'recall':recall_score(y1,p1>=threshold)},'validation_2019_h2':{'f1':f1_score(y2,p2>=threshold),'auc':roc_auc_score(y2,p2),'precision':precision_score(y2,p2>=threshold),'recall':recall_score(y2,p2>=threshold)}}
print(json.dumps(metrics,indent=2),flush=True)
prob=fit_predict(pd.Series(True,index=y.index),None,True)
out=pd.DataFrame({'id':test.id,'delayed':(prob>=threshold).astype(int),'probability':prob})
assert list(out.columns)==['id','delayed','probability'] and len(out)==2000
assert out.id.equals(test.id) and out.id.is_unique and out.notna().all().all()
assert out.probability.between(0,1).all() and out.delayed.isin([0,1]).all()
out.to_csv('predictions.csv',index=False,float_format='%.10f')
check=pd.read_csv('predictions.csv');assert len(check)==2000 and (check.delayed==(check.probability>=threshold).astype(int)).all()
metrics['predicted_delays']=int(out.delayed.sum());metrics['rows']=len(out)
with open('model_summary.json','w') as f:json.dump(metrics,f,indent=2)
print('SAVED',json.dumps(metrics),flush=True)
