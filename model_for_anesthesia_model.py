import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score,accuracy_score,f1_score,classification_report,confusion_matrix,roc_curve)
from pathlib import Path
import numpy as np
from model_for_anesthesia_model_def import best_auc_choice
train_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_2.0\operating\ca_L2_df_for_age.csv")
train_df=pd.read_csv(train_df_path)
train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
train_df=train_df[train_df['ca_group'].isin([0,2])]
#train_df['ph_group']=train_df['ph_group'].replace({0:1,2:1,3:1,4:1,5:1})
train_df['ca_group']=train_df['ca_group'].replace({2:1})
current_features=[col for col in train_df.columns if col not in ('op_id','ca_group')]
target='ca_group'
name='ca_L2'
ca_best_auc=best_auc_choice(train_df,current_features,target,name=name)
