import pandas as pd
from pathlib import Path
from model_for_anesthesia_model_def import best_auc_choice
train_operate_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_2.0\operating")
for train_df_path in train_operate_dir.glob('*model_2.0_final.csv'):
    train_df=pd.read_csv(train_df_path)
    train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
    col=train_df.columns[1]
    exclude_cols=['op_id',col]
    current_features=[col for col in train_df.columns if col not in exclude_cols]
    target=col
    name=train_df_path.name
    base_auc= best_auc_choice(train_df,current_features,target,name=name,save_folder=train_operate_dir)
train_after_operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models_2.0\after_operate')
for train_df_path in train_after_operate_dir.glob('*df_for_age.csv'):
    if "unsafe" in train_df_path.name:
        continue
    train_df=pd.read_csv(train_df_path)
    train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
    col=train_df.columns[1]
    exclude_cols=['op_id',col]
    current_features=[col for col in train_df.columns if col not in exclude_cols]
    target=col
    name=train_df_path.name
    print(f'{name} is doing')
    base_auc=best_auc_choice(train_df,current_features,target,name=name,save_folder=train_after_operate_dir)
