from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/customer_churn.csv')
X=df.drop(columns=['customer_id','churn']); y=(df.churn=='Yes').astype(int)
cat=[c for c in X.columns if X[c].dtype=='object']; num=[c for c in X.columns if c not in cat]
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('ohe',OneHotEncoder(handle_unknown='ignore'))]),cat)])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
models={'Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced'),'Random Forest':RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=4,class_weight='balanced',random_state=42,n_jobs=-1),'Gradient Boosting':GradientBoostingClassifier(random_state=42)}
best=None; rows=[]
for name,model in models.items():
    pipe=Pipeline([('pre',pre),('model',model)]); pipe.fit(Xtr,ytr); p=pipe.predict(Xte); pr=pipe.predict_proba(Xte)[:,1]
    row={'model':name,'accuracy':accuracy_score(yte,p),'precision':precision_score(yte,p),'recall':recall_score(yte,p),'f1':f1_score(yte,p),'roc_auc':roc_auc_score(yte,pr)}
    rows.append(row)
    if best is None or row['roc_auc']>best[0]['roc_auc']: best=(row,pipe,p,pr)

out=ROOT/'reports'; out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out/'model_metrics.csv',index=False)
bestrow,bestpipe,p,pr=best
pd.DataFrame({'customer_id':df.iloc[Xte.index].customer_id.values,'actual_churn':yte.values,'predicted_churn':p,'churn_probability':pr}).to_csv(out/'churn_predictions.csv',index=False)
joblib.dump(bestpipe,ROOT/'models/best_model.joblib')
print(bestrow)
