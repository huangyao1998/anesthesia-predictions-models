import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold,cross_val_score
from joblib import Parallel,delayed
from pathlib import Path
from tqdm import tqdm
import gc
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso")
ph_df_path=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso\ph_group_for_lasso_train.csv')
ph_df=pd.read_csv(ph_df_path)
df_dict={"ph":ph_df}
save_folder=os.path.join(base_dir,'lasso_results')
os.makedirs(save_folder,exist_ok=True)
N_BOOTSTRAP=100
FREQ_THRESHOLD=0.8
SAMPLE_RATIO=0.8
MIN_CLASS_RATIO=0.15
C_GRID=np.logspace(-4,0,20)
CV_FOLDS=5
RANDOM_SEED=42
N_JOBS=4
GROUP_COL='ph_group'
ABNORMAL_VAL=[1,2,3,4,5,6]
MISSING=7
NORMAL_VAL=0
def run_lasso_stability(X,y,feature_names,tag,N_BOOTSTRAP,FREQ_THRESHOLD,SAMPLE_RATIO,MIN_CLASS_RATIO,
                        C_GRID,CV_FOLDS,RANDOM_SEED,N_JOBS):
    n=len(y)
    n_features=X.shape[1]
    n_classes=len(np.unique(y))
    solver='liblinear'
    clf_kwargs={}
    scoring='roc_auc'
    print(f"\n[{tag}样本{n},类别数{n_classes}，solver={solver}")
    class_counts=pd.Series(y).value_counts().sort_index()
    class_ratio=class_counts/n
    print(pd.DataFrame({'count':class_counts,'ratio':class_ratio.round(4)}))
    n_sub_by_class={}
    full_draw_classes=[]
    for c in class_counts.index:
        n_c=int(class_counts[c])
        ratio_c=float(class_ratio[c])
        if ratio_c<MIN_CLASS_RATIO:
            n_sub_by_class[c]=n_c
            full_draw_classes.append(c)
        else:
            n_sub_by_class[c]=int(n_c*SAMPLE_RATIO)
        print(f'[{tag}全抽类别：{full_draw_classes}')
    cv=StratifiedKFold(n_splits=CV_FOLDS,shuffle=True,random_state=RANDOM_SEED)
    best_c,best_auc=None,-np.inf
    print(f"[{tag}]选c")
    for C in tqdm(C_GRID,desc=f"{tag}选C"):
        clf=LogisticRegression(penalty='l1',solver=solver,C=C ,max_iter=10000,
                               random_state=RANDOM_SEED,class_weight='balanced',**clf_kwargs)
        auc=cross_val_score(clf,X,y,cv=cv,scoring=scoring,n_jobs=1).mean()
        if auc>best_auc:
            best_auc,best_c=auc,C
    print(f"[{tag}]最佳C:{best_c:.4f} CV AUC:{best_auc:.4f}")
    print(f"[{tag}拟合全量模型")
    base_clf=LogisticRegression(penalty='l1',solver=solver,C=best_c,max_iter=10000,
                                random_state=RANDOM_SEED, class_weight='balanced',**clf_kwargs)
    base_clf.fit(X,y)
    if base_clf.coef_.ndim>1:
        coef_abs=np.abs(base_clf.coef_).mean(axis=0)
    else:
        coef_abs=np.abs(base_clf.coef_[0])
    def one_boot(seed):
        r=np.random.default_rng(seed)
        idx_list=[]
        for c in class_counts.index:
            idx_c=np.where(y==c)[0]
            n_take=int(n_sub_by_class[c])
            if c in full_draw_classes:
                idx_list.append(idx_c)
            else:
                idx_list.append(r.choice(idx_c,size=n_take,replace=True))
        idx=np.concatenate(idx_list)
        if len(np.unique(y[idx]))<2:
            return np.zeros(n_features)
        clf=LogisticRegression(penalty='l1',solver=solver,C=best_c,max_iter=10000,
                                       random_state=RANDOM_SEED,class_weight='balanced')
        clf.fit(X[idx],y[idx])
        if clf.coef_.ndim>1:
            return (clf.coef_!=0).any(axis=0).astype(int)
        else:
            return (clf.coef_!=0).any(axis=0)
    print(f'[{tag}] Bootstrap {N_BOOTSTRAP}次')
    counts=Parallel(n_jobs=N_JOBS,backend='threading')(delayed(one_boot)(RANDOM_SEED+b)for b in tqdm(range(N_BOOTSTRAP),desc=f"{tag} Bootstrap"))
    freq=np.sum(counts,axis=0)/N_BOOTSTRAP
    stab_df=pd.DataFrame({'feature':feature_names,'coef_abs_mean':coef_abs,'freq':freq})
    split=stab_df['feature'].str.rsplit('_',n=1)
    stab_df['indicator']=split.str[0]
    stab_df['class_code']=split.str[1]
    stab_df=stab_df.sort_values(['freq','coef_abs_mean'],ascending=False).reset_index(drop=True)
    stable=stab_df[stab_df['freq']>=FREQ_THRESHOLD].copy()
    cols_out = ['feature', 'indicator', 'class_code', 'coef_abs_mean', 'freq']
    stab_df[cols_out].to_csv(os.path.join(save_folder, f"ph_{tag}_stability_feature_2" + '.csv'), index=False)
    stab_df[cols_out].sort_values('freq',ascending=False).to_csv(os.path.join(save_folder, f"ph_{tag}_all_freq_2" + '.csv'), index=False)
    stable[cols_out].to_csv(os.path.join(save_folder, f"ph_{tag}_stable_feature_2" + '.csv'), index=False)
    print(f'[{tag}]稳定危险因素：{len(stable)}/{n_features}')
    if len(stable)>0:
        print(stable[['indicator','class_code','coef_abs_mean','freq']].to_string(index=False))
    return{'tag':tag,'n':n,'n_classes':n_classes,'n_features':n_features,'solver':solver,'best_c':best_c,'cv_auc':best_auc,'n_stable':len(stable)}
print(f"\n{'=' * 60}")
print(f'总样本：{len(ph_df)}')
print(f'group 分布：/n{ph_df[GROUP_COL].value_counts().sort_index()}')
factory_cols = [col for col in ph_df.columns if "label" in str(col)]
print(f"factory列：{factory_cols}")
X_cat=ph_df[factory_cols].astype(str)
encoder=OneHotEncoder(drop='first',sparse=False,handle_unknown='ignore')
X_all=encoder.fit_transform(X_cat)
feature_names=encoder.get_feature_names_out(factory_cols)
print(f"One_Hot 后特征数：{X_all.shape[1]}")
summaries=[]
print(f"\n{'=' * 60}")
print("L1：test vs missing")
print('=' * 60)
y1=(ph_df[GROUP_COL].values==MISSING).astype(int)
s1=run_lasso_stability(X_all,y1,feature_names,tag="L1_test vs missing",N_BOOTSTRAP=N_BOOTSTRAP,FREQ_THRESHOLD=FREQ_THRESHOLD,
                       SAMPLE_RATIO=SAMPLE_RATIO,MIN_CLASS_RATIO=MIN_CLASS_RATIO,C_GRID=C_GRID,CV_FOLDS=CV_FOLDS,
                       RANDOM_SEED=RANDOM_SEED,N_JOBS=N_JOBS)
summaries.append(s1)
gc.collect()
print(f"\n{'=' * 60}")
print("第2层：groups")
print('=' * 60)
y_all= ph_df[GROUP_COL].values
for abn in ABNORMAL_VAL:
    mask=(y_all==NORMAL_VAL)|(y_all==abn)
    X2=X_all[mask]
    y2=(y_all[mask]==abn).astype(int)
    n_normal=int((y2==0).sum())
    print(f"第二层样本：{len(y2)}")
    print(f'类别分布：\n{pd.Series(y2).value_counts().sort_index()}')
    s2=run_lasso_stability(X2,y2,feature_names,tag=f'L2_0vs{abn}',N_BOOTSTRAP=N_BOOTSTRAP,FREQ_THRESHOLD=FREQ_THRESHOLD,
                       SAMPLE_RATIO=SAMPLE_RATIO,MIN_CLASS_RATIO=MIN_CLASS_RATIO,C_GRID=C_GRID,CV_FOLDS=CV_FOLDS,
                       RANDOM_SEED=RANDOM_SEED,N_JOBS=N_JOBS)
    if s2 is not None:
        summaries.append(s2)
        gc.collect()
pd.DataFrame(summaries).to_csv(os.path.join(save_folder,f"ph_summary_2"+'.csv'),index=False)
print(f"文件已保存")
