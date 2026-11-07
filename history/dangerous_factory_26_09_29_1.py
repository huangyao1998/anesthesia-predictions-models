import os
os.environ['JOBLIB_TEMP_FOLDER']='D:/tmp_joblib'
os.makedirs('D:/tmp_joblib',exist_ok=True)
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.metrics import classification_report,confusion_matrix,f1_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import shap
from sklearn.preprocessing import OneHotEncoder
import re
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\RF")
R_df_path=base_dir/'r_df_for_RF_general_train.csv'
R_df=pd.read_csv(R_df_path)
R_df=R_df.copy()
def run_RF(X,y,g):
    preprocessor=ColumnTransformer(transformers=[('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),factory_cols_L1)],remainder='drop')
    rf=RandomForestClassifier(n_estimators=500,max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=-1,max_depth=6,min_samples_leaf=10)
    pipe=Pipeline(steps=[('prep',preprocessor),('rf',rf)])
    pipe.fit(X,y)
    cv=StratifiedKFold(n_splits=5,random_state=42,shuffle=True)
    cv_scores=cross_val_score(pipe,X,y,cv=cv,scoring='f1_macro',n_jobs=-1)
    print(f'CV macro-F1:{cv_scores.mean():.4f}±{cv_scores.std():.4f}')
    y_pred=pipe.predict(X)
    print('trains marco-F1:',f1_score(y,y_pred,average='macro'))
    print(f"\n分类报告：\n",classification_report(y,y_pred))
    print('\n混淆矩阵：\n',confusion_matrix(y,y_pred))
    ohe = pipe.named_steps['prep'].named_transformers_['cat']
    encoded_names = ohe.get_feature_names_out(factory_cols_L1)
    rf_model = pipe.named_steps['rf']
    gini = pd.Series(rf_model.feature_importances_, index=encoded_names).sort_values(ascending=False)
    gini.to_csv(base_dir / f'R_group_general_0vs{g}_gini.csv', encoding='utf-8-sig')
    perm_result = permutation_importance(pipe, X, y, n_repeats=30, random_state=42, n_jobs=-1, scoring='f1_macro')
    perm = pd.Series(perm_result.importances_std, index=factory_cols_L1).sort_values(ascending=False)
    perm_std = pd.Series(perm_result.importances_std, index=factory_cols_L1).loc[perm.index]
    print('\n置换重要性：\n', perm)
    summary = pd.DataFrame({'feature': perm.index, 'perm_importance': perm.values, 'perm_std': perm_std.values})
    summary['perm_rank'] = summary['perm_importance'].rank(ascending=False).astype(int)
    summary = summary.sort_values('perm_importance', ascending=False)
    summary.to_csv(base_dir / f'R_group_general_0vs{g}_important_all.csv', index=False, encoding='utf-8-sig')
    plt.figure(figsize=(10, 10))
    plt.barh(perm.index[::-1], perm.values[::-1], xerr=perm_std.values[::-1], color='darkorange')
    plt.xlabel('Permutation Importance(macro-F1 drop）')
    plt.title('Random Forest Permutation Importance')
    plt.tight_layout()
    plt.savefig(base_dir / f'R_group_general_0vs{g}_perm_important.png', dpi=300)
    plt.show()
    top_gini = gini.head(30)
    plt.figure(figsize=(10, 10))
    plt.barh(top_gini.index[::-1], top_gini.values[::-1], color='steelblue')
    plt.xlabel('gini importance')
    plt.title('Random Forest gini importance_L2(top 30)')
    plt.tight_layout()
    plt.savefig(base_dir / f'R_group_general_0vs{g}_gini_importance_t30.png', dpi=300)
    plt.show()
    print('gini type', type(gini))
    print('gini index', gini.index[:10].tolist())
    original_feature_names = [re.sub(r'_[\d\.]+$', '', name) for name in gini.index]
    gini_merged = gini.groupby(original_feature_names).sum().sort_values(ascending=False)
    gini_merged.to_csv(base_dir / f'R_group_general_0vs{g}_gini_merged.csv', encoding='utf-8-sig')
    top_gini_merged = gini_merged.head(30)
    plt.figure(figsize=(12, 15))
    plt.barh(top_gini_merged.index[::-1], top_gini_merged.values[::-1], color='steelblue')
    plt.xlabel('Merged Gini Importance')
    plt.title('Random Forest merged gini importance(top 30)')
    plt.tight_layout()
    plt.savefig(base_dir / f'R_group_general_0vs{g}_merged_gini_importance_t30.png', dpi=300)
    plt.show()
    ohe = pipe.named_steps['prep'].named_transformers_['cat']
    encoded_names = ohe.get_feature_names_out(factory_cols_L1)
    X_enc = pipe.named_steps['prep'].transform(X)
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_enc)
    classes = rf_model.classes_
    for i, cls in enumerate(classes):
        plt.figure()
        shap.summary_plot(shap_values[:, :, i], X_enc, feature_names=encoded_names, show=False)
        plt.title(f"SHAP summary-class:{cls}")
        plt.tight_layout()
        plt.savefig(base_dir / f'R_group_general_0vs{g}_shap_{cls}.png', dpi=300)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=(0, 2))
    shap_bar = pd.Series(mean_abs_shap, index=encoded_names).sort_values(ascending=False).head(30)
    plt.figure(figsize=(10, 10))
    plt.barh(shap_bar.index[::-1], shap_bar.values[::-1], color='seagreen')
    plt.xlabel('mean(|shap value|)')
    plt.title('Shap global importance(top 30)')
    plt.tight_layout()
    plt.savefig(base_dir / f'R_group_general_0vs{g}_shap_ba_t30.png', dpi=300, bbox_inches='tight')
    plt.show()
for g in[1,4]:
    deal_df=R_df[R_df['R_group'].isin([0,g])]
    factory_cols_L1 = [col for col in R_df.columns if 'label' in col]
    X = deal_df[factory_cols_L1].copy()
    y = deal_df['R_group']
    print('类别分布：\n', y.value_counts())
    print('样本量：', len(R_df))
    print('X', X.shape)
    print('y', y.shape)
    s=run_RF(X, y,g)
