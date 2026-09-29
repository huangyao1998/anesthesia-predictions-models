import pandas as pd
from pathlib import Path
import numpy as np
from scipy.stats import chi2_contingency,fisher_exact,norm
def calc_or_rr_ci(a,b,c,d,alpha=0.05):
    z=norm.ppf(1-alpha/2)
    a_,b_,c_,d_=a,b,c,d
    if min(a_,b_,c_,d_)==0:
        a_,b_,c_,d_=a_+0.5,b_+0.5,c_+0.5,d_+0.5
    or_val=(a_*d_)/(b_*c_)
    se_log_or=np.sqrt(1/a_+1/b_+1/c_+1/d_)
    or_lo=np.exp(np.log(or_val)-z*se_log_or)
    or_hi=np.exp(np.log(or_val)+z*se_log_or)
    r1=a_/(a_+b_)
    r0=c_/(c_+d_)
    rr_val=r1/r0 if r0>0 else np.nan
    if r1>0 and r0>0:
        se_log_or=np.sqrt(1/a_-1/(a_+b_)+1/c_-1/(c_+d_))
        rr_lo=np.exp(np.log(rr_val)-z*se_log_or)
        rr_hi=np.exp(np.log(rr_val)+z*se_log_or)
    else:
        rr_lo=rr_hi=np.nan
    table=np.array([[a,b],[c,d]])
    total=table.sum()
    if total==0:
        p_val,method=np.nan,"none"
    else:
        row_sum=table.sum(axis=1,keepdims=True)
        col_sum=table.sum(axis=0,keepdims=True)
        expected=row_sum@col_sum/total
        min_exp=expected.min()
        if min_exp>=5:
            try:
                _,p_val,_,_=chi2_contingency(table,correction=False)
                method="chi2"
            except Exception:
                _,p_val=fisher_exact(table)
                method="fisher"
        else:
            try:
                _,p_val=fisher_exact(table)
                method="fisher"
            except Exception:
                p_val,method=np.nan,"none"
    return or_val,or_lo,or_hi,rr_val,rr_lo,rr_hi,p_val,method
def calculate_or_rr(df,group_col,factory_col,alpha=0.05):
    results=[]
    group_categories=sorted([c for c in df[group_col].dropna().unique() if c!=0])
    factory_categories=sorted([c for c in df[factory_col].dropna().unique() if c!=0])
    grp=df[group_col]
    fac=df[factory_col]
    for g in group_categories:
        is_g=(grp==g)
        is_ref=(grp==0)
        for f in factory_categories:
            is_f=(fac==f)
            is_notf=(fac!=f)&(fac!=0)
            a=int((is_g & is_f).sum())
            b=int((is_g & is_notf).sum())
            c=int((is_ref & is_notf).sum())
            d=int((is_ref & is_notf).sum())
            (or_v,or_lo,or_hi,rr_v,rr_lo,rr_hi,p,method)=calc_or_rr_ci(a,b,c,d,alpha)
            results.append({"group":g,"factory":f,"a":a,"b":b,"c":c,"d":d,
                            "OR":or_v,"OR_lower":or_lo,"OR_upper":or_hi,
                            "RR":rr_v,"RR_lower":rr_lo,"RR_upper":rr_hi,
                            "p_value":p,"method":method})
    return pd.DataFrame(results)
def fdr_correction(pvals):
    pvals=np.asarray(pvals,dtype=float)
    n=np.sum(~np.isnan(pvals))
    if n==0:
        return pvals
    order=np.argsort(pvals)
    ranked=np.empty_like(pvals)
    ranked[:]=np.nan
    sorted_p=pvals[order]
    adjusted=sorted_p*n/np.arange(1,n+1)
    adjusted=np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted=np.clip(adjusted,0,1)
    ranked[order]=adjusted
    return ranked
total_factory_dangerous_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total\total_factory_dangerous.csv")
total_factory_dangerous=pd.read_csv(total_factory_dangerous_path)
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\OR及RR")
factory_cols=[col for col in total_factory_dangerous.columns if "label" in str(col)]
group_cols=[col for col in total_factory_dangerous.columns if "group" in str(col)]
ALPHA=0.05
for group_col in group_cols:
    all_results=[]
    for factory_col in factory_cols:
        res=calculate_or_rr(total_factory_dangerous,group_col,factory_col,alpha=ALPHA)
        if not res.empty:
            res["factory_col"]=factory_col
            all_results.append(res)
        if not all_results:
            continue
    final_df=pd.concat(all_results,ignore_index=True)
    final_df["p_fdr"]=fdr_correction(final_df["p_value"].values)
    final_df["sig"]=np.where(final_df["p_fdr"]<0.05,"*",np.where(final_df["p_fdr"]<0.10,".",""))
    final_df=final_df[["group","factory","factory_col","a","b","c","d","OR","OR_lower","OR_upper",
                       "RR","RR_lower","RR_upper","p_value","method","p_fdr","sig"]]
    num_cols=["OR","OR_lower","OR_upper","RR","RR_lower","RR_upper","p_value","p_fdr"]
    final_df[num_cols]=final_df[num_cols].round(3)
    out_file=f"{group_col}.csv"
    final_df.to_csv(save_folder/out_file,index=False)
    print("文件已保存")




