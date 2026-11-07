import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix,roc_curve)
import itertools
from pathlib import Path
def base_auc_cv_multiclass(df,features,target,random_state=42):
    X=df[features].copy()
    y=df[target].copy()
    cat_features = [col for col in features if col not in ('age')]
    for feature in cat_features:
        X[feature] =X[feature].astype(int).astype('category')
    class_counts=y.value_counts()
    num_classes=len(class_counts)
    print(f"class_counts={class_counts}, num_classes={num_classes}")
    model = xgb.XGBClassifier(enable_categorical=True, n_estimators=30, max_depth=5, learning_rate=0.05, subsample=0.8,
                              colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist", random_state=random_state,
                              objective='multi:softprob',num_class=num_classes,eval_metric='mlogloss')
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=random_state)
    scores=cross_val_score(model, X, y, scoring='roc_auc_ovr',cv=cv)
    return scores.mean()