"""
lasso筛选危险模块
"""
import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder,MaxAbsScaler
from sklearn.model_selection import StratifiedKFold,cross_val_score
from joblib import Parallel,delayed
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore",category=FutureWarning)
base_dir=Path(__file__).resolve().parents[2]
save_folder=base_dir/"temp_data/temp_dangerous_factory_anaylisis"
os.makedirs(save_folder,exist_ok=True)
results_save_folder=base_dir/"results"
os.makedirs(results_save_folder,exist_ok=True)
def run_lasso_stability(X,y,feature_names,tag,N_BOOTSTRAP,FREQ_THRESHOLD,SAMPLE_RATIO,MIN_CLASS_RATIO,
                        C_GRID,CV_FOLDS,RANDOM_SEED,N_JOBS):
    """
    对每个组别的样本量进行统计，若样本量小于总数的0.1全抽，若大于则每次抽取该样本的0.8
    """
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
    # 选取最佳AUC下的惩罚系数
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    best_c, best_auc = None, -np.inf
    for C in tqdm(C_GRID, desc=f"{tag}选C"):
         clf=LogisticRegression(penalty='l1',solver='liblinear',C=C,max_iter=20000,
                               random_state=RANDOM_SEED,n_jobs=N_JOBS,class_weight='balanced')
         auc=cross_val_score(clf,X,y,cv=cv,scoring='roc_auc_ovr_weighted',n_jobs=1).mean()
         if auc>best_auc:
            best_auc,best_c=auc,C
    print(f"\nbest C:{best_c:.4f}  CV AUC:{best_auc:.4f}")
    # 计算一次全量样本危险因素的权重系数
    base_clf=LogisticRegression(penalty='l1',solver='liblinear',C=best_c,multi_class='ovr',max_iter=20000,
                                random_state=RANDOM_SEED, n_jobs=1, class_weight='balanced')
    base_clf.fit(X,y)
    coef_abs=np.abs(base_clf.coef_).mean(axis=0)
    def one_boot(seed):
        """
        抽样100次以确定稳定的危险因素
        """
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
        clf=LogisticRegression(penalty='l1',solver='liblinear',C=best_c,max_iter=20000,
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
    stab_df[cols_out].to_csv(os.path.join(results_save_folder,f"{tag}_stability"+'.csv'),index=False)
    stable[cols_out].to_csv(os.path.join(results_save_folder,f"{tag}_stable_feature"+'.csv'),index=False)
    stab_df[cols_out].sort_values('freq',ascending=False).to_csv(os.path.join(results_save_folder,f"{tag}_all_freq"+'.csv'),index=False)
    print(f'[{tag}]稳定危险因素：{len(stable)}/{n_features}')
    return {'tag': tag, 'n': n, 'n_features': n_features, 'best_c': best_c, 'cv_auc': best_auc,
            'n_stable': len(stable)}
for dangerous_factory_path in base_dir.glob("temp_data/temp_dangerous_factory_anaylisis/*.csv"):
    if "train_for_model" in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem.split('groups')[0]+"groups"
        factory_cols = [col for col in df.columns if col not in ["group","op_id","age"]]
        X_cat_all = df[factory_cols].astype(str)
        encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='error')
        X = encoder.fit_transform(X_cat_all)
        feature_names = encoder.get_feature_names_out(factory_cols)
        N_BOOTSTRAP = 100
        FREQ_THRESHOLD = 0.8
        SAMPLE_RATIO = 0.8
        MIN_CLASS_RATIO = 0.10
        C_GRID = np.logspace(-4, 0, 20)
        RANDOM_SEED = 42
        CV_FOLDS = 5
        RANDOM_SEED = 42
        N_JOBS = 1
        GROUP_COL = 'group'
        y= df[GROUP_COL].values
        s=run_lasso_stability(X,y,feature_names,tag=f"{name}",N_BOOTSTRAP=N_BOOTSTRAP,FREQ_THRESHOLD=FREQ_THRESHOLD,
                       SAMPLE_RATIO=SAMPLE_RATIO,MIN_CLASS_RATIO=MIN_CLASS_RATIO,C_GRID=C_GRID,CV_FOLDS=CV_FOLDS,
                       RANDOM_SEED=RANDOM_SEED,N_JOBS=N_JOBS)
        pd.DataFrame([s]).to_csv(os.path.join(results_save_folder,f"{name}_dangerous_factory_for_lasso"+'.csv'),index=False)
