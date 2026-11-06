import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from patsy import dmatrix, build_design_matrices, design_info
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
def _plot_rcs_multiclass(df,age_col,covariate_cols,model_mnl,design_info,name='default',save_path=None):
    age_grid=np.linspace(df[age_col].min(),df[age_col].max(),200)
    pred_df=pd.DataFrame({age_col:age_grid})
    for c in covariate_cols:
        pred_df[c]=0
    X_pred=build_design_matrices([design_info],pred_df,return_type='dataframe')[0]
    X_pred=X_pred[model_mnl.params.index]
    ref_age=np.median(df[age_col].values)
    ref_df=pd.DataFrame({age_col:[ref_age]})
    for c in covariate_cols:
        ref_df[c]=0
    X_ref=build_design_matrices([design_info],ref_df,return_type='dataframe')[0]
    X_ref=X_ref[model_mnl.params.index]
    eta_ref=X_ref.values@model_mnl.params.values
    eta = X_pred.values @ model_mnl.params.values
    log_or = eta - eta_ref
    or_ = np.exp(log_or)
    try:
        cov = model_mnl.cov_params().values
        n_params = model_mnl.params.shape[0]
        n_classes = model_mnl.params.shape[1]
        se = np.zeros_like(eta)
        for i in range(n_classes):
            start_idx = i * n_params
            end_idx = (i + 1) * n_params
            cov_i = cov[start_idx:end_idx, start_idx:end_idx]
            se[:, i] = np.sqrt(np.einsum('ij,jk,ik->i', X_pred.values, cov_i, X_pred.values))
            lo = np.exp(log_or - 1.96 * se)
            hi = np.exp(log_or + 1.96 * se)
    except Exception:
        lo=None
        hi=None
    fix,ax=plt.subplots(figsize=(8,6))
    colors=['#c0392b','#2980b9','#27ae60','#8e44ad','#f39c12']
    classes=model_mnl.model.endog_names
    if isinstance(classes,str):
        classes=[classes]
    for i in range(or_.shape[1]):
        label_name=f'Class {classes[i] if i <len(classes) else i+1} vs Ref'
        ax.plot(age_grid,or_[:,i],color=colors[i % len(colors)],lw=2,label=label_name)
        if lo is not None and hi is not None:
            ax.fill_between(age_grid,lo[:,i],hi[:,i],color=colors[i % len(colors)],alpha=0.2)
        ax.axhline(1.0,color='gray',ls='--',lw=1)
        ax.axvline(ref_age, color='gray', ls=':', lw=1,alpha=0.5)
        ax.set_title(f'RCS (MUlticlass):Age vs Outcomes-{name}')
        ax.set_xlabel('age(years)')
        ax.set_ylabel('odds ratio (relative to ref group')
        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path/f'{name}_rcs_age_outcome.png',dpi=300,bbox_inches='tight')
        plt.show()
    print(f'{name}_rcs_age_outcome.png已保存')
def rcs_analysis_multiclass(df,outcome_col,age_col,covariate_cols,n_knots=4,plot=True,name='default',save_path=None):
    y=df[outcome_col].astype(int).values-1
    n_event=pd.Series(y).value_counts().min()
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
    m_rcs=sm.MNLogit(y,X_rcs).fit(method='bfgs',disp=0,maxiter=1000)
    m_lin=sm.MNLogit(y,X_lin).fit(method='bfgs',disp=0,maxiter=1000)
    m_null=sm.MNLogit(y,X_null).fit(method='bfgs',disp=0,maxiter=1000)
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
        _plot_rcs_multiclass(df,age_col,covariate_cols,m_rcs,X_rcs.design_info,name='default',save_path=save_path)
        return  dict(step1_p=p1,step2_p=p2,use_rcs=use_rcs,knots=n_knots,model_rcs=m_rcs,
                     model_lin=m_lin,model_null=m_null)
