import os
os.environ['JOBLIB_TEMP_FOLDER']='D:/tmp_joblib'
os.makedirs('D:/tmp_joblib',exist_ok=True)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import shap
import numpy as np
from tqdm import tqdm
import re
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory（after operate）\RF")
spirit_df_path=base_dir/'judge_spirit_for_RF_train.csv'
spirit_df=pd.read_csv(spirit_df_path)
spirit_df=spirit_df.copy()
spirit_df=spirit_df[spirit_df['spirit_group'].isin([1,0])].copy()
factory_cols_L1=[col for col in spirit_df.columns if 'label' in col]
X1=spirit_df[factory_cols_L1].copy()
y1=spirit_df['spirit_group']
print('类别分布：\n',y1.value_counts())
print('样本量：',len(spirit_df))
print('X1',X1.shape)
print('y1',y1.shape)
preprocessor=ColumnTransformer(transformers=[('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),factory_cols_L1)],remainder='drop')
rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced_subsample',random_state=42,n_jobs=1,max_depth=20,min_samples_leaf=20)
pipe=Pipeline(steps=[('prep',preprocessor),('rf',rf)])
pipe.fit(X1,y1)
cv=StratifiedKFold(n_splits=5,random_state=42,shuffle=True)
cv_scores=cross_val_score(pipe,X1,y1,cv=cv,scoring='f1_macro',n_jobs=-1)
print(f'CV macro-F1:{cv_scores.mean():.4f}±{cv_scores.std():.4f}')
y1_pred=pipe.predict(X1)
print('trains marco-F1:',f1_score(y1,y1_pred,average='macro'))
print(f"\n分类报告：\n",classification_report(y1,y1_pred))
print('\n混淆矩阵：\n',confusion_matrix(y1,y1_pred))
ohe=pipe.named_steps['prep'].named_transformers_['cat']
encoded_names=ohe.get_feature_names_out(factory_cols_L1)
rf_model=pipe.named_steps['rf']
X_transformed=pipe.named_steps['prep'].transform(X1)
explainer=shap.TreeExplainer(rf_model)
idx_major=np.where(y1==0)[0]
idx_minor=np.where(y1==1)[0]
rng=np.random.RandomState(42)
sample_major=rng.choice(idx_major,size=min(2000,len(idx_major)),replace=False)
smple_minor=idx_minor
idx_sample=np.concatenate([sample_major,smple_minor])
X_sample=X_transformed[idx_sample]
y_sample=y1.values[idx_sample]
batch_size=200
shap_values_list=[]
for i in tqdm(range(0,len(X_sample),batch_size),desc="shap计算"):
    batch=X_sample[i:i+batch_size]
    sv=explainer.shap_values(batch)
    shap_values_list.append(sv)
sv_minority=np.concatenate([sv[:,:,1] for sv in shap_values_list],axis=0)
sv_majority=np.concatenate([sv[:,:,0] for sv in shap_values_list],axis=0)
mask_minor=(y_sample==1)
mask_major=(y_sample==0)
sv_minor_only=sv_minority[mask_minor]
sv_major_only=sv_majority[mask_major]
imp_minor=np.abs(sv_minor_only).mean(axis=0)
imp_major=np.abs(sv_major_only).mean(axis=0)
imp_diff=imp_minor-imp_major
shap_df=pd.DataFrame({'feature':encoded_names,'shap_minor':imp_minor,'shap_major':imp_major,'shap_diff':imp_diff,
                      'shap_minor_rank':pd.Series(imp_minor).rank(ascending=False,method='min').astype(int),
                      'shap_diff_rank':pd.Series(imp_diff).rank(ascending=False,method='min').astype(int),}).sort_values('shap_diff',ascending=False)
shap_df.to_csv(base_dir/'spirit_group_shap_df.csv',encoding='utf-8-sig')
top30=shap_df.head(30).iloc[::-1]
fig,ax=plt.subplots(figsize=(10,12))
colors=['#d62728' if v >0 else '#1f77b4' for v in top30['shap_diff']]
ax.barh(top30['feature'],top30['shap_diff'],color=colors)
ax.axvline(0,color='black',linewidth=0.8,linestyle='--')
ax.set_xlabel('SHAP Difference(Minority-Majority)')
ax.set_title('SHAP Difference(TOP30')
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_shap_diff.png',dpi=300)
plt.show()
top30_minor=shap_df.sort_values('shap_minor',ascending=False).head(30).iloc[::-1]
fig,ax=plt.subplots(figsize=(10,12))
ax.barh(top30_minor['feature'],top30_minor['shap_minor'],color='#d62728')
ax.set_xlabel('Mean |SHAP|(Minority)')
ax.set_title('Top 30 Features by Minority SHAP')
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_shap_top30_minority.png',dpi=300)
plt.show()
shap.summary_plot(sv_minor_only,X_sample[mask_minor],feature_names=encoded_names,max_display=30,show=False)
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_shap_beeswarm_minority.png',dpi=300,bbox_inches='tight')
plt.show()
shap.summary_plot(sv_minority,X_sample,feature_names=encoded_names,max_display=30,show=False)
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_shap_beeswarm_all.png',dpi=300,bbox_inches='tight')
plt.show()
gini=pd.Series(rf_model.feature_importances_,index=encoded_names).sort_values(ascending=False)
gini.to_csv(base_dir/'spirit_group_gini.csv',encoding='utf-8-sig')
perm_result=permutation_importance(pipe,X1,y1,n_repeats=10,random_state=42,n_jobs=-1,scoring='f1_macro')
perm=pd.Series(perm_result.importances_std,index=factory_cols_L1).sort_values(ascending=False)
perm_std=pd.Series(perm_result.importances_std,index=factory_cols_L1).loc[perm.index]
print('\n置换重要性：\n',perm)
summary=pd.DataFrame({'feature':perm.index,'perm_importance':perm.values,'perm_std':perm_std.values})
summary['perm_rank']=summary['perm_importance'].rank(ascending=False).astype(int)
summary=summary.sort_values('perm_importance',ascending=False)
summary.to_csv(base_dir/'spirit_group_important_all.csv',index=False,encoding='utf-8-sig')
plt.figure(figsize=(10,10))
plt.barh(perm.index[::-1],perm.values[::-1],xerr=perm_std.values[::-1],color='darkorange')
plt.xlabel('Permutation Importance(macro-F1 drop）')
plt.title('Random Forest Permutation Importance_L1')
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_perm_important.png',dpi=300)
plt.show()
original_feature_names=[re.sub(r'_[^_]+$','',name) for name in gini.index]
gini_merged=gini.groupby(original_feature_names).sum().sort_values(ascending=False)
gini_merged.to_csv(base_dir/'spirit_group_gini_merged.csv',encoding='utf-8-sig')
top_gini_merged=gini_merged.head(30)
plt.figure(figsize=(12,15))
plt.barh(top_gini_merged.index[::-1],top_gini_merged.values[::-1],color='steelblue')
plt.xlabel('Merged Gini Importance')
plt.title('Random Forest merged gini importance(top 30)')
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_merged_gini_importance_t30.png',dpi=300)
top_gini=gini.head(30)
plt.figure(figsize=(10,10))
plt.barh(top_gini.index[::-1],top_gini.values[::-1],color='steelblue')
plt.xlabel('gini importance')
plt.title('Random Forest gini importance(top 30)')
plt.tight_layout()
plt.savefig(base_dir/'spirit_group_gini_importance_t30.png',dpi=300)
plt.show()
