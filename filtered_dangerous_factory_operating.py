import pandas as pd
from pathlib import  Path
import os
import  glob
gini_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\RF_gini")
gini_files=glob.glob(os.path.join(gini_base_dir,"*gini*.csv"))
for gini_file in gini_files:
    df=pd.read_csv(gini_file)
    df.columns=['feature','gini']
    df_top30=df.sort_values(by='gini',ascending=False).head(30)
    df_top30.to_csv(gini_file.replace('.csv','_top30.csv'),index=False,encoding='utf-8-sig')
shap_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\RF_shap_minority")
shap_files=glob.glob(os.path.join(shap_base_dir,"*shap*.csv"))
for shap_file in shap_files:
    df=pd.read_csv(shap_file)
    df_minor_top30=df.sort_values(by='shap_minor',ascending=False).head(30)
    df_minor_top30.to_csv(shap_file.replace('.csv','_minor_top30.csv'),index=False,encoding='utf-8-sig')
perm_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\RF_perm")
perm_files=glob.glob(os.path.join(perm_base_dir,'*important*.csv'))
for perm_file in perm_files:
    df=pd.read_csv(perm_file)
    df_perm_top30=df.sort_values(by='perm_importance',ascending=False).head(30)
    df_perm_top30.to_csv(perm_file.replace('.csv','_top30.csv'),index=False,encoding='utf-8-sig')
lasso_base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous_factory_choice\operating\LASSO")
lasso_files=glob.glob(os.path.join(lasso_base_dir,"*all_freq*.csv"))
for lasso_file in lasso_files:
    df=pd.read_csv(lasso_file)
    df=df[df['coef_abs_mean']!=0]
    df_lasso_top30=df[df['freq']>=0.80]
    df_lasso_top30.to_csv(lasso_file.replace('.csv','_lasso_top30.csv'),index=False,encoding='utf-8-sig')
print('文件已保存')



