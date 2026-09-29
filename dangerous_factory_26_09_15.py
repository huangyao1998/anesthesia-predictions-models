import pandas as pd
from pathlib import Path
base_dir=Path(r'C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\lasso')
ca_group_path=base_dir/"ca_group_dangerous_factory_df_filled.csv"
glu_group_path=base_dir/"glu_group_dangerous_factory_df_filled.csv"
k_group_path=base_dir/"k_group_dangerous_factory_df_filled.csv"
lac_group_path=base_dir/"lac_group_dangerous_factory_df_filled.csv"
mbp_group_path=base_dir/"mbp_group_dangerous_factory_df_filled.csv"
ph_group_path=base_dir/"ph_group_dangerous_factory_df_filled.csv"
R_group_path=base_dir/"R_group_dangerous_factory_df_filled.csv"
ca_group=pd.read_csv(ca_group_path)
glu_group=pd.read_csv(glu_group_path)
k_group=pd.read_csv(k_group_path)
lac_group=pd.read_csv(lac_group_path)
mbp_group=pd.read_csv(mbp_group_path)
ph_group=pd.read_csv(ph_group_path)
R_group=pd.read_csv(R_group_path)
ca_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'hco3_analysis_label','ica_analysis_label','lacate_analysis_label',
                'paco2_analysis_label','ph_analysis_label','sao2_analysis_label','troponin_i_analysis_label',
                'troponin_t_analysis_label','creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
glu_delete_cols=['d_dimer_analysis_label','ica_analysis_label','lacate_analysis_label','troponin_i_analysis_label',
                'troponin_t_analysis_label','hb_analysis_label_mean','hct_analysis_label_mean','ck_analysis_label_mean',
                 'ck_analysis_label_x_mean']
k_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','troponin_i_analysis_label','troponin_t_analysis_label',
               'creatinine_analysis_label_mean','hb_analysis_label_mean','hct_analysis_label_mean','ck_analysis_label_mean',
               'ck_analysis_label_x_mean']
lac_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','troponin_i_analysis_label',
                'troponin_t_analysis_label','creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
mbp_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','paco2_analysis_label','pao2_analysis_label',
                 'ph_analysis_label','troponin_i_analysis_label','troponin_t_analysis_label',
                 'creatinine_analysis_label_mean','hb_analysis_label_mean',
                'hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
ph_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','troponin_i_analysis_label','troponin_t_analysis_label',
                'creatinine_analysis_label_mean','hb_analysis_label_mean','hct_analysis_label_mean',
                'ck_analysis_label_mean','ck_analysis_label_x_mean']
R_delete_cols=['ck_analysis_label','ckmb_analysis_label','d_dimer_analysis_label','hba1c_analysis_label',
                'ica_analysis_label','lacate_analysis_label','paco2_analysis_label','ph_analysis_label',
               'troponin_i_analysis_label', 'troponin_t_analysis_label','creatinine_analysis_label_mean',
               'hb_analysis_label_mean','hct_analysis_label_mean','ck_analysis_label_mean','ck_analysis_label_x_mean']
delete_dict={"ca_group":(ca_group,ca_delete_cols),"glu_group":(glu_group,glu_delete_cols),"k_group":(k_group,k_delete_cols),
             "lac_group":(lac_group,lac_delete_cols),"mbp_group":(mbp_group,mbp_delete_cols),
             "ph_group":(ph_group,ph_delete_cols),"R_group":(R_group,R_delete_cols)}
for fname,(df,delete_cols) in delete_dict.items():
    print(f"dealing with {fname}")
    deal_df=df.copy()
    deal_df.drop(columns=delete_cols,inplace=True,errors="ignore")
    for  col in deal_df.columns:
      deal_df[col]=deal_df[col].fillna(deal_df[col].max()+1)
      deal_df.to_csv(base_dir/f'{fname}_for_lasso.csv',index=False)
    print(f"{fname}_for_lasso.csv created")
