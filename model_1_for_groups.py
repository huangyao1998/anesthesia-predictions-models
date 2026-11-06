from pathlib import Path
import pandas as pd
operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\operating')
after_operate_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia_models\after_operating')
def L1_group_operate(operate_dir,df_name):
    df_path=operate_dir / f'{df_name}_df_for_model_1.0.csv'
    df=pd.read_csv(df_path)
    col=df.columns[1]
    df[col]=(df[col]!=df[col].max()).astype(int)
    df.to_csv(operate_dir/f'{df_name}_df_for_model_1.0_final.csv',index=False)
def L2_group_operate(operate_dir,df_name):
    df_path = operate_dir / f'{df_name}_df_for_model_1.0.csv'
    df = pd.read_csv(df_path)
    col = df.columns[1]
    max_group= (df[col]==df[col].max())
    df_L2=df[~max_group].copy()
    df_L2.col=df_L2.columns[1]
    df_L2[col]=(df_L2[col]!=0).astype(int)
    df_L2.to_csv(operate_dir / f'{df_name}_df_for_model_1.0_final.csv', index=False)
L1_operate_mask=['ca_L1','glu_L1','k_L1','lac_L1','ph_L1']
for df_name in L1_operate_mask:
    L1_group_operate(operate_dir=operate_dir,df_name=df_name)
    print(f'{df_name} done')
L2_operate_mask=['ca_L2','glu_L2','k_L2','lac_L2']
for df_name in L2_operate_mask:
    L2_group_operate(operate_dir=operate_dir,df_name=df_name)
    print(f'{df_name} done')
def group_vs_group(operate_dir,df_name):
    df_path=operate_dir / f'{df_name}_df_for_model_1.0.csv'
    df=pd.read_csv(df_path)
    col=df.columns[1]
    df[col]=df[col].astype(int)
    max_group=df[col].max()
    for i in range(1,max_group+1):
            vs_df=df[df[col].isin([0,i])].copy()
            vs_df.loc[vs_df[col]==i,col]=1
            vs_df.to_csv(operate_dir / f'{df_name}_df_for_vs_{i}_model_1.0_final.csv', index=False)
operate_group_vs_group_mask=['mbp_0_vs_1','ph_L2_0vs1','R_general_0vs1','R_ungeral']
for df_name in operate_group_vs_group_mask:
    group_vs_group(operate_dir=operate_dir, df_name=df_name)
    print(f'{df_name} done')






