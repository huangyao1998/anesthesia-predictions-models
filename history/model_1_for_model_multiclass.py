import pandas as pd
from pathlib import Path
from model_for_anesthesia_model_def_3 import base_auc_cv_multiclass
train_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\after_operating\unsafe_df_for_model_1.0.csv")
save_folder=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\after_operating')
train_df=pd.read_csv(train_df_path)
train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
train_df=train_df[train_df['unsafe_group'].isin([1,2,3,4])]
train_df['unsafe_group']=train_df['unsafe_group'].replace({1:0,2:1,3:2,4:3})
#train_df['R_group']=train_df['R_group'].replace({4:1})
current_features=[col for col in train_df.columns if col not in ('op_id','unsafe_group')]
target='unsafe_group'
base_auc=base_auc_cv_multiclass(train_df,current_features,target,random_state=42)
base_auc_df=pd.DataFrame({'base_auc':[base_auc]})
base_auc_df.to_csv(save_folder/'unsafe_group_base_auc.csv',index=False)
print(f'base_auc:{base_auc}')