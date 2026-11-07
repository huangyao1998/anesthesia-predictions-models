import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix,roc_curve)
import itertools
from pathlib import Path
def evaluate_features_cv_multiclass(df,features,target,random_state=42):
    X = df[features].copy()
    y = df[target].copy()
    cat_features = [col for col in features if col not in ('age')]
    for feature in cat_features:
        X[feature] = X[feature].astype(int).astype('category')
    class_counts = y.value_counts()
    num_classes = len(class_counts)
    print(f"class_counts={class_counts}, num_classes={num_classes}")
    model = xgb.XGBClassifier(enable_categorical=True, n_estimators=30, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist", random_state=random_state,
                              objective='multi:softprob', num_class=num_classes, eval_metric='mlogloss')
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, scoring='roc_auc_ovr', cv=cv)
    return scores.mean()
def best_auc_choice_multiclass(df,features,target,name='defalut',save_folder='defalut'):
    X = df[features].copy()
    y = df[target].copy()
    all_features=features.copy()
    history_num_features=[]
    history_cv_auc=[]
    level_best_features=[]
    base_auc = evaluate_features_cv_multiclass(df, all_features, target, random_state=42)
    history_num_features.append(len(all_features))
    history_cv_auc.append(base_auc)
    print(f'features number:{len(all_features)},features:{all_features}')
    print(f'finding better AUC={base_auc:.4f}')
    current_features = all_features.copy()
    while len(current_features)>1:
        round_best_auc = 0
        round_best_features = []
        for features in current_features:
            test_features=current_features.copy()
            test_features.remove(features)
            auc = evaluate_features_cv_multiclass(df, test_features, target, random_state=42)
            if auc>round_best_auc:
                round_best_auc=auc
                round_best_features=test_features
        current_features = round_best_features
        history_num_features.append(len(round_best_features))
        history_cv_auc.append(round_best_auc)
        level_best_features.append(list(round_best_features))
        print(f'features number:{len(current_features)},features:{round_best_features}')
        print(f'finding better AUC={round_best_auc:.4f}')
    plt.figure(figsize=(10,8))
    sns.set_style("whitegrid")
    plt.plot(history_num_features,history_cv_auc,marker='o',color='#2E86C1',linewidth=2.5,markersize=8,label='CV AUC')
    best_auc=max(history_cv_auc)
    best_idx = history_cv_auc.index(best_auc)
    best_num=history_num_features[best_idx]
    plt.scatter(best_num,best_auc,color='red',s=150,zorder=5,marker='*',label='Optimal Feature Set')
    plt.annotate(f'Best Model :{best_num} Features\nAUC:{best_auc:.4f}',xy=(best_num,best_auc),
                 xytext=(best_num+1,best_auc-0.02),arrowprops=dict(facecolor='black',shrink=0.05,width=1.5,headwidth=6),
                 fontsize=12,fontweight='bold',color='#C0392B')
    plt.title('5-Fold CV AUC vs.Number of Features(Backward Elimination)',fontsize=15,pad=15)
    plt.xlabel('Number of Features',fontsize=13)
    plt.ylabel('Mean 5-Fold CV AUC',fontsize=13)
    plt.xticks(history_num_features)
    plt.gca().invert_xaxis()
    plt.legend(loc='lower left',fontsize=11)
    plt.tight_layout()
    level_best_features=pd.DataFrame(level_best_features)
    level_best_features.to_csv(save_folder / f'{name}_level_auc.csv', index=False)
    plt.savefig(save_folder/f'{name}_feature_selection_for_best_auc.png',dpi=300)
    plt.show()

