from pathlib import Path
import pandas as pd
test_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso')
base_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice_2.0\ca_group\ca_L2')
age_df_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\operate_dangerous_factory.csv")
age_df=pd.read_csv(age_df_path)
def add_age(age_df,df_prefix,dict_prefix,base_dir):
    test_df_path=test_dir / f'{df_prefix}_group_for_lasso_test.csv'
    dict_df_path=base_dir / f'{dict_prefix}_dangerous_factory.csv'
    dict_df=pd.read_csv(dict_df_path)
    test_df=pd.read_csv(test_df_path)
    age_df=age_df[['op_id','age']]
    features=dict_df['feature'].tolist()
    group_col=test_df.columns[1]
    df_feature=['op_id',group_col]+[c for c in features if c not in ('age')]
    test_df=test_df[df_feature]
    df_for_age=test_df.merge(age_df,on='op_id',how='left')
    if df_for_age['age'].isnull().any()==True:
        missing_rate=df_for_age['age'].isnull().sum()/len(df_for_age['age'])
        print("Missing rate:",missing_rate)
        if missing_rate<=0.05:
            df_for_age['age']=df_for_age['age'].fillna(df_for_age['age'].median())
        elif missing_rate>0.05:
            df_for_age=df_for_age.dropna(subset=['age'])
            df_for_age.to_csv(base_dir / f"{dict_prefix}_df_for_age.csv", index=False)
    else:
        print(f"{dict_prefix} No missing op_id")
        df_for_age.to_csv(base_dir / f"{dict_prefix}_test_df_for_age.csv",index=False)
tasks=[('ca','ca_L2')]
for df_pref,dict_pref in tasks:
    add_age(age_df=age_df,df_prefix=df_pref,dict_prefix=dict_pref,base_dir=base_dir)
    print(f'{dict_pref} done')