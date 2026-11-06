import os
os.environ['JOBLIB_TEMP_FOLDER'] = 'D:/tmp_joblib'
os.makedirs('D:/tmp_joblib', exist_ok=True)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import StratifiedKFold,cross_val_score
from joblib import Parallel,delayed
from pathlib import Path
from tqdm import tqdm
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\lasso")
respiratory_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\lasso\judge_respiratory_for_lasso_train.csv")
respiratory_df=pd.read_csv(respiratory_df_path)
df_dict={"respiratory":respiratory_df}
save_folder=os.path.join(base_dir,'lasso_results')
os.makedirs(save_folder,exist_ok=True)
N_BOOTSTRAP=100
FREQ_THRESHOLD=0.8
SAMPLE_RATIO=0.8
MIN_CLASS_RATIO=0.10
C_GRID=np.logspace(-4,0,20)
RANDOM_SEED=42
CV_FOLDS=5
RANDOM_SEED=42
N_JOBS=-1
GROUP_COL='respiratory_group'
def run_lasso_stability(X,y,feature_names,tag,N_BOOTSTRAP,FREQ_THRESHOLD,SAMPLE_RATIO,MIN_CLASS_RATIO,
                        C_GRID,CV_FOLDS,RANDOM_SEED,N_JOBS):
    n = len(y)
    n_features = X.shape[1]
    class_counts = pd.Series(y).value_counts().sort_index()
    class_ratio = class_counts / n
    n_sub_by_class = {}
    full_draw_classes = []
    for c in class_counts.index:
        n_c = int(class_counts[c])
        ratio_c =float( class_ratio[c])
        if ratio_c < MIN_CLASS_RATIO:
            n_sub_by_class[c] = n_c
            full_draw_classes.append(c)
        else:
            n_sub_by_class[c] = int(n_c * SAMPLE_RATIO)
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        best_c, best_auc = None, -np.inf
    def eval_one_C(C):
        clf = LogisticRegression(penalty='l1', solver='liblinear', C=C, max_iter=10000,
                                 random_state=RANDOM_SEED, class_weight='balanced')
        auc = cross_val_score(clf, X, y, cv=cv, scoring='average_precision', n_jobs=1).mean()
        return C, auc
    results = Parallel(n_jobs=-1, backend='loky', return_as='generator')(delayed(eval_one_C)(C) for C in C_GRID)
    results = list(tqdm(results, total=len(C_GRID), desc=f"{tag}选C"))
    best_c, best_auc = max(results, key=lambda x: x[1])
    print(f"[{tag}]最佳C:{best_c:.4f} CV AUC:{best_auc:.4f}")
    print(f"[{tag}拟合全量模型")
    base_clf=LogisticRegression(penalty='l1',solver='liblinear',C=best_c,max_iter=10000,
                                random_state=RANDOM_SEED, n_jobs=1, class_weight='balanced')
    base_clf.fit(X,y)
    coef_abs=np.abs(base_clf.coef_).mean(axis=0)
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
        clf=LogisticRegression(penalty='l1',solver='liblinear',C=best_c,max_iter=10000,
                                       random_state=RANDOM_SEED,class_weight='balanced')
        clf.fit(X[idx],y[idx])
        return(clf.coef_!=0).any(axis=0).astype(int)
    print(f'\nBootstrap {N_BOOTSTRAP}次')
    counts=Parallel(n_jobs=N_JOBS,backend='threading')(delayed(one_boot)(RANDOM_SEED+b)for b in tqdm(range(N_BOOTSTRAP),
                                                                                                     desc=f'{tag}Bootstrap'))
    freq=np.sum(counts,axis=0)/N_BOOTSTRAP
    stab_df=pd.DataFrame({'feature':feature_names,'coef_abs_mean':coef_abs,'freq':freq})
    split=stab_df['feature'].str.rsplit('_',n=1)
    stab_df['indicator']=split.str[0]
    stab_df['class_code']=split.str[1]
    stab_df=stab_df.sort_values(['freq','coef_abs_mean'],ascending=False).reset_index(drop=True)
    stable=stab_df[stab_df['freq']>=FREQ_THRESHOLD].copy()
    cols_out=['feature','indicator','class_code','coef_abs_mean','freq']
    stab_df[cols_out].to_csv(os.path.join(save_folder,f"respiratory_{tag}_stability"+'.csv'),index=False)
    stable[cols_out].to_csv(os.path.join(save_folder,f"respiratory_{tag}_stable_feature"+'.csv'),index=False)
    stab_df[cols_out].sort_values('freq',ascending=False).to_csv(os.path.join(save_folder,f"respiratory_{tag}_all_freq"+'.csv'),index=False)
    print(f'[{tag}]稳定危险因素：{len(stable)}/{n_features}')
    return {'tag': tag, 'n': n, 'n_features': n_features, 'best_c': best_c, 'cv_auc': best_auc,
            'n_stable': len(stable)}
factory_cols = [col for col in respiratory_df.columns if "label" in str(col)]
print(f"factory列：{factory_cols}")
X_cat_all = respiratory_df[factory_cols].astype(str)
encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='error')
X = encoder.fit_transform(X_cat_all)
feature_names = encoder.get_feature_names_out(factory_cols)
print(f"One_Hot 后特征数：{X.shape[1]}")
y= respiratory_df[GROUP_COL].values
scaler=StandardScaler()
X = scaler.fit_transform(X)
s=run_lasso_stability(X,y,feature_names,tag="L_groups",N_BOOTSTRAP=N_BOOTSTRAP,FREQ_THRESHOLD=FREQ_THRESHOLD,
                       SAMPLE_RATIO=SAMPLE_RATIO,MIN_CLASS_RATIO=MIN_CLASS_RATIO,C_GRID=C_GRID,CV_FOLDS=CV_FOLDS,
                       RANDOM_SEED=RANDOM_SEED,N_JOBS=N_JOBS)
pd.DataFrame([s]).to_csv(os.path.join(save_folder,f"respiratory_summary"+'.csv'),index=False)
