if __name__ == "__main__":
    import os
    from pathlib import Path
    os.chdir(Path(__file__).resolve().parent)
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
    from pathlib import Path
    import shutil, joblib, sklearn, warnings
    def display(value):
        print(value.to_string() if hasattr(value, "to_string") else value)
    from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, learning_curve
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import *
    from sklearn.calibration import calibration_curve, CalibratedClassifierCV
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import RandomizedSearchCV
    SEED=42
    OUT=Path('powerco_updated_outputs'); OUT.mkdir(exist_ok=True)
    if not all(Path(f).exists() for f in ['client_data.csv','price_data.csv']):
        raise FileNotFoundError('Place both CSV files beside main.py')
    client=pd.read_csv('client_data.csv'); price=pd.read_csv('price_data.csv')
    print('Versions:', sklearn.__version__)
    def save(name):
        plt.tight_layout(); plt.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight'); plt.show(); plt.close()
    
    for name,d in [('client',client),('price',price)]:
        audit=pd.DataFrame({'dtype':d.dtypes.astype(str),'missing':d.isna().sum(),'unique':d.nunique()})
        print(name,d.shape,'duplicates',d.duplicated().sum()); display(audit); audit.to_csv(OUT/f'{name}_quality.csv')
        d.describe(include='all').T.to_csv(OUT/f'{name}_summary.csv')
    print(client.churn.value_counts()); print('Imbalance ratio:',client.churn.value_counts().max()/client.churn.value_counts().min())
    num=client.select_dtypes('number'); q1=num.quantile(.25); q3=num.quantile(.75)
    flags=((num<q1-1.5*(q3-q1))|(num>q3+1.5*(q3-q1))).sum(); display(flags); flags.to_csv(OUT/'outliers.csv')
    sns.countplot(data=client,x='churn'); save('class_balance')
    sns.boxplot(data=client,x='churn',y='cons_12m'); plt.yscale('symlog'); save('consumption')
    plt.figure(figsize=(12,9)); sns.heatmap(num.corr(method='spearman'),cmap='coolwarm',center=0); save('correlations')
    for col in ['channel_sales','origin_up','has_gas']:
        print(col); display(client[col].value_counts(dropna=False))
    
    
    before=client.shape
    client=client.drop_duplicates().copy(); price=price.drop_duplicates().copy()
    assert client.id.is_unique and client.churn.isin([0,1]).all()
    for col in client.select_dtypes('object'):
        if col!='id': client[col]=client[col].replace('MISSING',np.nan)
    price['price_date']=pd.to_datetime(price.price_date,errors='coerce')
    print('Price dates:',price.price_date.min(),price.price_date.max())
    
    price=price[price.price_date<pd.Timestamp('2016-01-01')]
    pcols=[x for x in price if x not in ['id','price_date']]
    monthly=price.groupby(['id','price_date'],as_index=False)[pcols].mean().sort_values('price_date')
    g=monthly.groupby('id')[pcols]; agg=g.agg(['mean','std']); agg.columns=[f'{a}_{b}' for a,b in agg.columns]
    change=g.last()-g.first(); change.columns=[f'{x}_change' for x in change]; agg=agg.join(change)
    for window in [3,6]:
        recent=monthly[monthly.price_date>=pd.Timestamp('2016-01-01')-pd.DateOffset(months=window)]
        a=recent.groupby('id')[pcols].mean().add_suffix(f'_last{window}m')
        agg=agg.join(a)
        for col in pcols:
            agg[f'{col}_recent{window}_delta']=agg[f'{col}_last{window}m']-agg[f'{col}_mean']
    price_range = g.max() - g.min()
    for col in pcols:
        agg[f'{col}_range'] = price_range[col]
    data=client.merge(agg,left_on='id',right_index=True,how='left',validate='one_to_one')
    print('Before',before,'after',data.shape,'matched',client.id.isin(agg.index).sum())
    for col in ['price_off_peak_var_mean','price_off_peak_var_change']:
        display(data.groupby('churn')[col].agg(['mean','median','std'])); sns.boxplot(data=data,x='churn',y=col); save(col)
    for col in [c for c in client if c.startswith('date_')]:
        dates=pd.to_datetime(data[col],errors='coerce')
        data[col+'_days']=(pd.Timestamp('2016-01-01')-dates).dt.days
        data[col+'_month']=dates.dt.month
    for a,b in [('cons_last_month','cons_12m'),('forecast_cons_12m','cons_12m'),('margin_net_pow_ele','pow_max'),('net_margin','cons_12m'),('imp_cons','cons_last_month')]:
        if a in data and b in data:
            data[a+'_per_'+b]=data[a]/data[b].abs().clip(lower=1)
    data=data.replace([np.inf,-np.inf],np.nan)
    drop=['id','churn']+[x for x in client if x.startswith('date_')]
    X=data.drop(columns=drop); y=data.churn.astype(int); base=[x for x in X if x in client or x.startswith('date_') or '_per_' in x]
    train,test=train_test_split(X.index,test_size=.2,stratify=y,random_state=SEED)
    fit,val=train_test_split(train,test_size=.25,stratify=y.loc[train],random_state=SEED)
    cv=StratifiedKFold(3,shuffle=True,random_state=SEED)
    def prep(cols,scale=True):
        nums=X[cols].select_dtypes('number').columns.tolist(); cats=[x for x in cols if x not in nums]
        return ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',QuantileTransformer(n_quantiles=200,output_distribution='normal',random_state=SEED) if scale else 'passthrough')]),nums),('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats)])
    
    
    specs={
    'Logistic regression':(LogisticRegression(max_iter=5000),{'model__C':[.001,.01,.1,1,10],'model__class_weight':[None,'balanced']}),
    'KNN':(KNeighborsClassifier(),{'model__n_neighbors':[5,15,31,51,81],'model__weights':['uniform','distance']}),
    'Decision tree':(DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[3,6,10,15,None],'model__min_samples_leaf':[5,15,30,50],'model__class_weight':[None,'balanced']}),
    'SVM':(SVC(kernel='rbf',probability=False,random_state=SEED,cache_size=300),{'model__C':[.3,1,3],'model__gamma':['scale',.01],'model__class_weight':[None,'balanced']})}
    models={}; rows=[]
    for fs,cols in [('Client only',base),('Combined',list(X.columns))]:
        for name,(est,grid) in specs.items():
            label=fs+' / '+name
            search=RandomizedSearchCV(Pipeline([('prep',prep(cols,name in ['Logistic regression','KNN','SVM'])),('model',est)]),grid,n_iter=min(4 if name=='SVM' else 8,int(np.prod([len(v) for v in grid.values()]))),random_state=SEED,scoring={'AP':'average_precision','AUC':'roc_auc','Accuracy':'accuracy'},refit='AP',cv=cv,n_jobs=2,return_train_score=True)
            search.fit(X.loc[fit,cols],y.loc[fit]); models[label]=(search.best_estimator_,cols)
            if name=='SVM':
                calibrated=CalibratedClassifierCV(search.best_estimator_,cv=3,method='sigmoid')
                calibrated.fit(X.loc[fit,cols],y.loc[fit]); models[label]=(calibrated,cols)
            r=search.cv_results_; i=search.best_index_
            rows.append({'model':label,'CV AP':search.best_score_,'CV SD':r['std_test_AP'][i],'train AP':r['mean_train_AP'][i],'CV AUC':r['mean_test_AUC'][i],'CV Accuracy':r['mean_test_Accuracy'][i],'train Accuracy':r['mean_train_Accuracy'][i],'parameters':str(search.best_params_)})
            print(label,search.best_score_,flush=True)
            pd.DataFrame(r).to_csv(OUT/f'cv_{fs}_{name}.csv',index=False)
    comparison=pd.DataFrame(rows).sort_values('CV AP',ascending=False); comparison['gap']=comparison['train AP']-comparison['CV AP']; display(comparison); comparison.to_csv(OUT/'cv_comparison.csv',index=False)
    selected=comparison.iloc[0].model; best,cols=models[selected]
    comparison.set_index('model')[['train AP','CV AP']].plot.barh(figsize=(10,6)); save('generalisation_gap')
    
    
    def evaluate(label,p,t):
        z=p>=t; yy=y.loc[test]; tn,fp,fn,tp=confusion_matrix(yy,z,labels=[0,1]).ravel()
        return dict(model=label,threshold=t,accuracy=accuracy_score(yy,z),precision=precision_score(yy,z,zero_division=0),recall=recall_score(yy,z,zero_division=0),F1=f1_score(yy,z,zero_division=0),ROC_AUC=roc_auc_score(yy,p),AP=average_precision_score(yy,p),Brier=brier_score_loss(yy,p),TN=tn,FP=fp,FN=fn,TP=tp)
    thresholds={}; probs={}; rows=[]
    prior = y.loc[fit].mean()
    rows.append(evaluate('Constant prevalence reference (not a trained model)',np.full(len(test),prior),.5))
    for label,(est,cc) in models.items():
        pv=est.predict_proba(X.loc[val,cc])[:,1]; pr,re,ts=precision_recall_curve(y.loc[val],pv); f=2*pr[:-1]*re[:-1]/np.maximum(pr[:-1]+re[:-1],1e-12); t=float(ts[np.argmax(f)]); thresholds[label]=t
        p=est.predict_proba(X.loc[test,cc])[:,1]; probs[label]=p
        rows.extend([evaluate(label+' default',p,.5),evaluate(label+' tuned',p,t)])
        ConfusionMatrixDisplay.from_predictions(y.loc[test],p>=t); plt.title(label); save('CM_'+label.replace(' / ','_'))
    results=pd.DataFrame(rows); display(results); results.to_csv(OUT/'test_metrics.csv',index=False)
    accuracy_table = pd.DataFrame([{'Model': label, 'Accuracy (default)': accuracy_score(y.loc[test], p >= .5), 'Accuracy (tuned)': accuracy_score(y.loc[test], p >= thresholds[label])} for label,p in probs.items()])
    display(accuracy_table.round(4))
    accuracy_table.to_csv(OUT/'accuracy_comparison.csv',index=False)
    accuracy_table.set_index('Model').plot.barh(figsize=(10,6), xlim=(0,1))
    plt.xlabel('Test accuracy'); plt.title('Accuracy comparison: default vs tuned threshold'); save('accuracy_comparison')
    for kind in ['ROC','PR','Calibration']:
        fig,ax=plt.subplots(figsize=(12,8))
        for label,p in probs.items():
            if kind=='ROC': RocCurveDisplay.from_predictions(y.loc[test],p,name=label,ax=ax)
            elif kind=='PR': PrecisionRecallDisplay.from_predictions(y.loc[test],p,name=label,ax=ax)
            else:
                a,b=calibration_curve(y.loc[test],p,n_bins=8,strategy='quantile'); ax.plot(b,a,'o-',label=label)
        if kind=='Calibration': ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='Mean predicted probability',ylabel='Observed churn fraction'); ax.legend(fontsize=7)
        save(kind)
    p=probs[selected]; threshold=thresholds[selected]; pred=p>=threshold; yy=y.loc[test].to_numpy()
    rng=np.random.default_rng(SEED); boot=[]
    for _ in range(150):
        ix=np.concatenate([rng.choice(np.flatnonzero(yy==k),size=(yy==k).sum(),replace=True) for k in [0,1]])
        boot.append([roc_auc_score(yy[ix],p[ix]),average_precision_score(yy[ix],p[ix]),f1_score(yy[ix],pred[ix]),recall_score(yy[ix],pred[ix])])
    ci=pd.DataFrame(np.percentile(boot,[2.5,97.5],axis=0).T,index=['ROC AUC','AP','F1','Recall'],columns=['lower','upper']); display(ci); ci.to_csv(OUT/'bootstrap_ci.csv')
    errors=pd.DataFrame({'actual':yy,'predicted':pred.astype(int),'score':p,'tenure':X.loc[test,'num_years_antig'].to_numpy()}); errors['error']=np.select([(yy==1)&~pred,(yy==0)&pred],['FN','FP'],default='correct'); display(errors[errors.error!='correct'].head(10)); errors.to_csv(OUT/'errors_anonymous.csv',index=False)
    
    
    imp=permutation_importance(best,X.loc[test,cols].sample(min(400,len(test)),random_state=SEED),y.loc[X.loc[test,cols].sample(min(400,len(test)),random_state=SEED).index],scoring='average_precision',n_repeats=1,random_state=SEED,n_jobs=2)
    importance=pd.DataFrame({'feature':cols,'mean':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean',ascending=False); display(importance.head(15)); importance.to_csv(OUT/'importance.csv',index=False)
    importance.head(15).sort_values('mean').plot.barh(x='feature',y='mean',xerr='sd',legend=False); save('importance')
    segments=pd.DataFrame({'actual':yy,'pred':pred,'tenure':pd.cut(X.loc[test,'num_years_antig'],[-np.inf,3,7,np.inf],labels=['0–3','4–7','8+']).astype(str).to_numpy(),'gas':X.loc[test,'has_gas'].to_numpy()})
    rows=[]
    for col in ['tenure','gas']:
        for group,d in segments.groupby(col):
            tn,fp,fn,tp=confusion_matrix(d.actual,d.pred,labels=[0,1]).ravel(); rows.append({'segment':col,'group':group,'n':len(d),'churners':tp+fn,'recall':tp/(tp+fn) if tp+fn else np.nan,'FPR':fp/(fp+tn) if fp+tn else np.nan,'precision':tp/(tp+fp) if tp+fp else np.nan})
    fair=pd.DataFrame(rows); display(fair); fair.to_csv(OUT/'segments.csv',index=False)
    
    
    if isinstance(best, CalibratedClassifierCV):
        print("SHAP skipped: original transformed-feature explanation is incompatible with calibrated SVM. Permutation importance is available.")
    else:
        import shap
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from scipy.sparse import issparse
        
        # Calibrated SVM is not a Pipeline; explain its full prediction function.
        if isinstance(best, CalibratedClassifierCV):
            preprocessor = best.calibrated_classifiers_[0].estimator[:-1]
            classifier = best.calibrated_classifiers_[0].estimator.steps[-1][1]
        else:
            preprocessor = best[:-1]
            classifier = best.steps[-1][1]
        
        background = preprocessor.transform(
            X.loc[fit, cols].sample(min(20, len(fit)), random_state=SEED)
        )
        
        sample = preprocessor.transform(
            X.loc[test, cols].sample(min(30, len(test)), random_state=SEED)
        )
        
        if issparse(background):
            background = background.toarray()
        
        if issparse(sample):
            sample = sample.toarray()
        
        background = np.asarray(background, dtype=float)
        sample = np.asarray(sample, dtype=float)
        
        feature_names = preprocessor.get_feature_names_out()
        
        explainer = shap.Explainer(
            lambda x: classifier.predict_proba(x)[:, 1],
            background,
            algorithm="permutation",
            feature_names=list(feature_names),
            seed=SEED
        )
        
        shap_values = explainer(
            sample,
            max_evals=2 * sample.shape[1] + 1
        )
        
        shap.plots.beeswarm(shap_values, max_display=15, show=False)
        save("shap_beeswarm")
        
        shap.plots.bar(shap_values, max_display=15, show=False)
        save("shap_bar")
        
        shap.plots.waterfall(shap_values[0], max_display=15, show=False)
        save("shap_waterfall")
        
    print('Selected using CV:',selected,'validation threshold:',threshold)
    display(results[results.model==selected+' tuned']); display(importance.head(10))
    for fn_cost in [50,100,200]:
        cost=results[['model']].assign(illustrative_cost=results.FN*fn_cost+results.FP*10).sort_values('illustrative_cost'); display(cost); cost.to_csv(OUT/f'cost_{fn_cost}.csv',index=False)
    joblib.dump({'pipeline':best,'columns':cols,'threshold':threshold},OUT/'selected_model.joblib')
    (OUT/'README.txt').write_text(f'Selected: {selected}\nThreshold: {threshold}\nSeed: {SEED}\nscikit-learn: {sklearn.__version__}\nPricing cutoff assumed 2016-01-01. Run notebook with both CSV files. Outputs contain no raw customer IDs.')
    shutil.make_archive('powerco_updated_outputs','zip',OUT)
    print('Results saved to:', OUT.resolve())
