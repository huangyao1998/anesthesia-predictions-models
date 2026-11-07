import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from patsy.highlevel import dmatrix,build_design_matrices
from pathlib import Path
def lrtest(ll_full,df_full,ll_reduced,df_reduced):
   lr=2*(ll_full-ll_reduced)
   dfd=df_full-df_reduced
   p=stats.chi2.sf(lr,dfd) if dfd>0 else np.nan
   return lr,dfd,p
def make_dummies(df,cat_cols,normal_label=0):
    df=df.copy()
    dummy_cols=[]
    for col in cat_cols:
        levels=list(pd.Series(df[col]).astype('category').cat.categories)
        levels=[normal_label]+[v for v in levels if v!=normal_label]
        dummies=pd.get_dummies(df[col].astype(pd.CategoricalDtype(levels)),prefix=col,drop_first=True,dtype=int)
        df=pd.concat([df,dummies],axis=1)
        dummy_cols.extend(list(dummies.columns))
        return df,dummy_cols
def _plot_rcs(df,age_col,covariate_cols,model_rcs,name='default',save_path=None):
    age_grid=np.linspace(df[age_col].min(),df[age_col].max(),200)
    pred_df=pd.DataFrame({age_col:age_grid})
    for c in covariate_cols:
        pred_df[c]=0
    design_info=model_rcs.model.data.orig_exog.design_info
    X_pred=build_design_matrices([design_info],pred_df,return_type='dataframe')[0]
    X_pred=X_pred[model_rcs.params.index]
    beta=model_rcs.params.values
    cov=model_rcs.cov_params().values
    eta=X_pred.values@beta
    se=np.sqrt(np.einsum('ij,jk,ik->i',X_pred.values,cov,X_pred.values))
    ref_age=np.median(df[age_col].values)
    ref_df=pd.DataFrame({age_col:[ref_age]})
    for c in covariate_cols:
        ref_df[c]=0
    X_ref=build_design_matrices([design_info],ref_df,return_type='dataframe')[0]
    X_ref=X_ref[model_rcs.params.index]
    eta_ref=float((X_ref.values@beta)[0])
    log_or=eta-eta_ref
    or_=np.exp(log_or)
    lo=np.exp(log_or-1.96*se)
    hi=np.exp(log_or+1.96*se)
    fix,ax=plt.subplots(figsize=(7,5))
    ax.plot(age_grid,or_,color='#c0392b',lw=2,label='OR(RCS)')
    ax.fill_between(age_grid,lo,hi,color='#c0392b',alpha=0.2,label='95% CI')
    ax.axhline(1.0,color='gray',ls='--',lw=1)
    ax.axvline(ref_age, color='gray', ls=':', lw=1,alpha=0.5)
    ax.set_title('RCS:Age vs Outcomes')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path/f'{name}_rcs_age_outcome.png',dpi=300,bbox_inches='tight')
    plt.show()
    print(f'{name}_rcs_age_outcome.png已保存')
def rcs_analysis_binary(df,outcome_col,age_col,covariate_cols,n_knots=4,plot=True,name='default',save_path=None):
    y=df[outcome_col].astype(int).values
    n_event=int(y.sum())
    print(f"n={len(df)}, n_event={n_event}")
    cov_formula="+".join([f'C({col})' for col in covariate_cols])
    f_rcs=f"cr({age_col},df={n_knots})"
    f_lin=f"{age_col}"
    if cov_formula:
        f_rcs+="+"+cov_formula
        f_lin+="+"+cov_formula
    X_rcs=dmatrix(f_rcs,df,return_type='dataframe')
    X_lin=dmatrix(f_lin,df,return_type='dataframe')
    X_null=dmatrix(cov_formula,df,return_type='dataframe')
    if n_event /X_rcs.shape[1]<10:
        print(f'attention! EPV={n_event/X_rcs.shape[1]:.1f}<10')
    m_rcs=sm.Logit(y,X_rcs).fit(disp=0)
    m_lin=sm.Logit(y,X_lin).fit(disp=0)
    m_null=sm.Logit(y,X_null).fit(disp=0)
    for model_name,m in[('RCS',m_rcs),('Lin',m_lin),('not age',m_null)]:
        if not m.mle_retvals.get('converged',False):
            print(f'attention！{model_name} 未收敛')
    print(f'\nnots:{np.round(n_knots,2)}')
    print(f'参数 RCS：{X_rcs.shape[1]},线性：{X_lin.shape[1]},无age：{X_null.shape[1]}')
    lr1,df1,p1=lrtest(m_rcs.llf,X_rcs.shape[1],m_null.llf,X_null.shape[1])
    print(f"\n[step1] RCS vs 无age：LR={lr1:.4f},df={df1},p={p1:.4g}")
    if p1>=0.05:
        print('age不显著')
        return dict(step1_p=p1,step2_p=None,use_rcs=None,knots=n_knots)
    else:
        print('age显著')
    lr2,df2,p2=lrtest(m_rcs.llf,X_rcs.shape[1],m_lin.llf,X_lin.shape[1])
    print(f'[step2]RCS vs 线性：LR={lr2:.4f},df={df2},p={p2:.4g}')
    use_rcs=p2<0.05
    print('use RCS' if use_rcs else 'use lin')
    if plot and use_rcs:
        _plot_rcs(df,age_col,covariate_cols,m_rcs,name=name,save_path=save_path)
        return  dict(step1_p=p1,step2_p=p2,use_rcs=use_rcs,knots=n_knots,model_rcs=m_rcs,
                     model_lin=m_lin,model_null=m_null)
