import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix,roc_curve)
import itertools
from pathlib import Path
def base_auc_cv(df,features,target,random_state=42):
    X=df[features].copy()
    y=df[target].copy()
    cat_features = [col for col in features if col not in ('age')]
    for feature in cat_features:
        X[feature] =X[feature].astype(int).astype('category')
    pos = (y == 1).sum()
    neg = (y == 0).sum()
    scale = neg / pos
    print(f"pos: {pos}, neg: {neg}, scale: {scale},scale_pos_weight={scale:.2f}")
    model = xgb.XGBClassifier(enable_categorical=True, n_estimators=30, max_depth=3, learning_rate=0.05, subsample=0.8,
                              colsample_bylevel=0.8, reg_lambda=1.0, tree_method="hist", eval_metric="auc",
                              random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, scoring='roc_auc', cv=cv,)
    return scores.mean()
