"""
RCS模块
目的：在其他危险因素已经确定的情况下，比较年龄和其他协变量全量RCS模型和无年龄模型之间及全量模型之间的RCS较线性模型是否有提升
"""
from _pytest import pathlib
from patsy.highlevel import dmatrix,build_design_matrices
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
def lrtest(ll_full,df_full,ll_reduced,df_reduced):
   lr=2*(ll_full-ll_reduced)
   dfd=df_full-df_reduced
   p=stats.chi2.sf(lr,dfd) if dfd>0 else np.nan
   return lr,dfd,p
def make_dummies(df,cat_cols,normal_label=0):
    """
    线性模型，为了避免完全共线性，将各危险因素的正常组设置为哑变量，其余则进行独热编码
    """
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
    """
    RCS画图部分，显示年龄和结果之间的关系
    """
    age_grid=np.linspace(df[age_col].min(),df[age_col].max(),200)# 将数据的年龄区间划分成200个均匀点以便画图
    pred_df=pd.DataFrame({age_col:age_grid})
    # 协变量以众数填充
    for c in covariate_cols:
        pred_df[c]=df[c].mode()[0]
    # 调用训练好的RCS模型数据计算
    design_info=model_rcs.model.data.orig_exog.design_info
    X_pred=build_design_matrices([design_info],pred_df,return_type='dataframe')[0]
    X_pred=X_pred[model_rcs.params.index]
    # 以中位数为基准线用于对比OR
    beta=model_rcs.params.values
    eta=X_pred.values@beta
    ref_age=np.median(df[age_col].values)
    ref_df=pd.DataFrame({age_col:[ref_age]})
    for c in covariate_cols:
        ref_df[c]=0
    X_ref=build_design_matrices([design_info],ref_df,return_type='dataframe')[0]
    X_ref=X_ref[model_rcs.params.index]
    eta_ref=float((X_ref.values@beta)[0])
    log_or=eta-eta_ref
    or_=np.exp(log_or)
    fix,ax=plt.subplots(figsize=(7,5))
    ax.plot(age_grid,or_,color='#c0392b',lw=2,label='OR(RCS)')
    ax.axhline(1.0,color='gray',ls='--',lw=1)
    ax.axvline(ref_age, color='gray', ls=':', lw=1,alpha=0.5)
    ax.set_title('RCS:Age vs Outcomes')
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path/f'{name}_rcs_age_outcome.png',dpi=300,bbox_inches='tight')
    print(f'{name}_rcs_age_outcome.png已保存')
def rcs_analysis_binary(df,outcome_col,age_col,covariate_cols,n_knots=3,plot=True,name='default',save_path=None):
    """
    分析年龄对结局是否有影响，若有是采用RCS曲线还是线性，增加选择可解释性
    """
    y=df[outcome_col].astype(int).values
    n_event=int(y.sum())
    print(f"n={len(df)}, n_event={n_event}")
    # 协变量处理
    cov_formula="+".join([f'C({col})' for col in covariate_cols])
    f_rcs=f"cr({age_col},df={n_knots})"
    f_lin=f"{age_col}"
    if cov_formula:
        f_rcs+="+"+cov_formula
        f_lin+="+"+cov_formula
    # 模型：RCS，线性，无年龄
    X_rcs=dmatrix(f_rcs,df,return_type='dataframe')
    X_lin=dmatrix(f_lin,df,return_type='dataframe')
    X_null=dmatrix(cov_formula,df,return_type='dataframe')
    # 计算EPV，如果小于规则要求的10，则认为结果不可信
    if n_event /X_rcs.shape[1]<10:
        print(f'attention! EPV={n_event/X_rcs.shape[1]:.1f}<10')
    m_rcs=sm.Logit(y,X_rcs).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
    m_lin=sm.Logit(y,X_lin).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
    m_null=sm.Logit(y,X_null).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
    # 比较模型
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
    # 若使用RCS，则画图
    if plot and use_rcs:
        _plot_rcs(df,age_col,covariate_cols,m_rcs,name=name,save_path=save_path)
        return  dict(step1_p=p1,step2_p=p2,use_rcs=use_rcs,knots=n_knots,model_rcs=m_rcs,
                     model_lin=m_lin,model_null=m_null)
def _plot_rcs_multiclass(df,age_col,covariate_cols,model_mnl,design_info,name,save_path=None):
    """
    多分类RCS画图，使用多分类RCS模型
    """
    age_grid=np.linspace(df[age_col].min(),df[age_col].max(),200)
    pred_df=pd.DataFrame({age_col:age_grid})
    for c in covariate_cols:
        pred_df[c] = df[c].mode()[0]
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
    fix,ax=plt.subplots(figsize=(8,6))
    colors=['#c0392b','#2980b9','#27ae60','#8e44ad','#f39c12']
    classes=model_mnl.model.endog_names
    if isinstance(classes,str):
        classes=[classes]
    for i in range(or_.shape[1]):
        label_name=f'Class {classes[i] if i <len(classes) else i+1} vs Ref'
        ax.plot(age_grid,or_[:,i],color=colors[i % len(colors)],lw=2,label=label_name)
        ax.axhline(1.0,color='gray',ls='--',lw=1)
        ax.axvline(ref_age, color='gray', ls=':', lw=1,alpha=0.5)
        ax.set_title(f'RCS (MUlticlass):Age vs Outcomes-{name}')
        ax.set_xlabel('age(years)')
        ax.set_ylabel('odds ratio (relative to ref group')
        ax.legend()
        plt.tight_layout()
        plt.savefig(save_path/f'{name}_rcs_age_outcome.png',dpi=300,bbox_inches='tight')
    print(f'{name}_rcs_age_outcome.png已保存')
def rcs_analysis_multiclass(df,outcome_col,age_col,covariate_cols,n_knots,plot=True,name=None,save_path=None):
    """
    分析年龄对结局是否有影响，若有是采用RCS曲线还是线性，增加选择可解释性(多分类版）
    """
    y=df[outcome_col].astype(int).values-1
    n_event=pd.Series(y).value_counts().min()
    print(f"n={len(df)}, n_event={n_event}")
    cov_formula = "+".join([f'C({col})' for col in covariate_cols])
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
    print("y shape:",y.shape)
    print("X shape:",X_rcs.shape)
    print("x_rcs index",X_rcs.index[:5])
    m_rcs=sm.MNLogit(y,X_rcs).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
    m_lin=sm.MNLogit(y,X_lin).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
    m_null=sm.MNLogit(y,X_null).fit(method="bfgs",maxiter=1000,disp=0,skip_hessian=True)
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
        _plot_rcs_multiclass(df,age_col,covariate_cols,m_rcs,X_rcs.design_info,name=name,save_path=save_path)
        return  dict(step1_p=p1,step2_p=p2,use_rcs=use_rcs,knots=n_knots,model_rcs=m_rcs,
                     model_lin=m_lin,model_null=m_null)
base_dir=pathlib.Path(__file__).resolve().parents[2]
results_save_folder=base_dir/"results"/"RCS"
results_save_folder.mkdir(parents=True,exist_ok=True)
rcs_analysis_binary_df_names=["cycle","digest","have_R","pain","safety"]
rcs_analysis_multiclass_df_names=["mbp","no_R","ph"]
for dangerous_factory_path in base_dir.glob("temp_data/temp_dangerous_factory_anaylisis/*.csv"):
    if "dangerous_factory_train" in dangerous_factory_path.stem:
        df=pd.read_csv(dangerous_factory_path)
        name=dangerous_factory_path.stem.split('groups')[0]+"groups"
        for rcs_analysis_binary_df_name in rcs_analysis_binary_df_names:
            if rcs_analysis_binary_df_name in name:
                outcome_col = "group"
                age_col = 'age'
                exclude_cols = ['op_id', "group", 'age']
                covariate_cols = [col for col in df.columns if col not in exclude_cols]
                age_outcomes = rcs_analysis_binary(df, outcome_col, age_col, covariate_cols, n_knots=3, plot=True,
                                              name=f'{name}',save_path=results_save_folder)
        for rcs_analysis_multiclass_df_name in rcs_analysis_multiclass_df_names:
            if rcs_analysis_multiclass_df_name in name:
                outcome_col = "group"
                age_col = 'age'
                exclude_cols = ['op_id', "group", 'age']
                covariate_cols = [col for col in df.columns if col not in exclude_cols]
                age_outcomes = rcs_analysis_multiclass(df, outcome_col, age_col, covariate_cols, n_knots=3, plot=True,
                                              name=f'{name}',save_path=results_save_folder)

