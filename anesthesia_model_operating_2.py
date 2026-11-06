import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix,roc_curve)
from pathlib import Path
import numpy as np
train_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\operating\ca_L1_df_for_model_1.0.csv")
train_df=pd.read_csv(train_df_path)
train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
train_df=train_df[train_df['ca_group'].isin([0,2,3])]
train_df['ca_group']=train_df['ca_group'].replace({2:1,0:1})
train_df['ca_group']=train_df['ca_group'].replace({3:0})
test_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\operating\ca_L1_df_test.csv")
test_df=pd.read_csv(test_df_path)
test_df=test_df[test_df['ca_group'].isin([0,2,3])]
test_df['ca_group']=test_df['ca_group'].replace({2:1,0:1})
test_df['ca_group']=test_df['ca_group'].replace({3:0})
test_df=test_df[train_df.columns].copy()
assert set (train_df.columns)==set(test_df.columns)
print(train_df.shape,test_df.shape)
features=[col for col in train_df.columns if col not in ('op_id','ca_group')]
target='ca_group'
x_train,y_train=train_df[features].copy(),train_df[target].copy()
x_test,y_test=test_df[features].copy(),test_df[target].copy()
pos=(y_train==1).sum()
neg=(y_train==0).sum()
scale=neg/pos
print(f"pos: {pos}, neg: {neg}, scale: {scale},scale_pos_weight={scale:.2f}")
X_tr,X_val,y_tr,y_val=train_test_split(x_train,y_train,test_size=0.2,stratify=y_train,random_state=42)
cat_features=[col for col in features if col not in('age')]
num_feature='age'
for feature in cat_features:
    x_train[feature]=x_train[feature].astype(int).astype('category')
    x_test[feature]=pd.Categorical(x_test[feature],categories=x_train[feature].cat.categories)
model=xgb.XGBClassifier(enable_categorical=True,n_estimators=100,max_depth=4,learning_rate=0.05,subsample=0.8,
                        colsample_bylevel=0.8,reg_lambda=1.0,tree_method="hist",eval_metric="auc",
                        scale_pos_weight=scale,early_stopping_rounds=50,random_state=42)
model.fit(X_tr,y_tr,eval_set=[(X_val,y_val)],verbose=False)
y_prob=model.predict_proba(x_test)[:,1]
fpr,tpr,thresholds=roc_curve(y_test,y_prob)
best_idx=np.argmax(tpr-fpr)
best_threshold=thresholds[best_idx]
print(f'best threshold: {best_threshold:.4f}')
y_pred=(y_prob>=best_threshold).astype(int)
print(f"AUC:{roc_auc_score(y_test,y_prob):.4f}")
print(f"Accuracy:{accuracy_score(y_test,y_pred):.4f}")
print(f"F1:{f1_score(y_test,y_pred):.4f}")
print('\n分类报告：')
print(classification_report(y_test,y_pred))
print('混淆矩阵：\n',confusion_matrix(y_test,y_pred))
pd.Series(model.feature_importances_,index=features).plot(kind='bar')
plt.title('Feature Importance')
plt.tight_layout()
plt.show()