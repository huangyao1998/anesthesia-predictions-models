import pandas as pd
from pathlib import Path
from model_for_anesthesia_model_def_4 import  best_auc_choice_multiclass
train_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_3.0\after_operate\unsafe_group_df_for_age.csv")
save_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_3.0\after_operate')
train_df=pd.read_csv(train_df_path)
train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
train_df=train_df[train_df['unsafe_group'].isin([1,2,3,4])]
train_df['unsafe_group']=train_df['unsafe_group'].replace({1:0,2:1,3:2,4:3})
current_features=[col for col in train_df.columns if col not in ('op_id','unsafe_group')]
target='unsafe_group'
base_auc= best_auc_choice_multiclass(train_df,current_features,target,name=target,save_folder=save_dir)
