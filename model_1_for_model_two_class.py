import pandas as pd
from pathlib import Path
from model_for_anesthesia_model_def_2 import base_auc_cv
train_operate_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\operating")
for train_df_path in train_operate_dir.glob('*model_1.0_final.csv'):
    train_df=pd.read_csv(train_df_path)
    train_df=train_df.loc[:,~train_df.columns.str.contains('^Unnamed')]
    col=train_df.columns[1]
    exclude_cols=['op_id',col]
    current_features=[col for col in train_df.columns if col not in exclude_cols]
    target=col
    name=train_df_path.name
    base_auc=base_auc_cv(train_df,current_features,target,random_state=42)
    base_auc_df = pd.DataFrame({'base_auc': [base_auc]})
    base_auc_df.to_csv(train_operate_dir /f'{name}_base_auc.csv', index=False)
    print(f'base_auc:{base_auc}')
train_after_operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\after_operating')
for train_df_path in train_after_operate_dir.glob('*model_1.0.csv'):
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
    base_auc=base_auc_cv(train_df,current_features,target,random_state=42)
    base_auc_df = pd.DataFrame({'base_auc': [base_auc]})
    base_auc_df.to_csv(train_after_operate_dir /f'{name}_base_auc.csv', index=False)
    print(f'base_auc:{base_auc}')

