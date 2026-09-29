import pandas as pd
from scipy.stats import chi2_contingency
from pathlib import Path
import numpy as np
total_factory_dangerous_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\total\total_factory_dangerous.csv")
total_factory_dangerous=pd.read_csv(total_factory_dangerous_path)
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\dangerous factory\analysis\find_dangerous_factory\期望值分析")
factory_cols=[col for col in total_factory_dangerous.columns if "label" in str(col)]
group_cols=[col for col in total_factory_dangerous.columns if "group" in str(col)]
for group in group_cols:
    print(f"\n{'='*50}")
    print(f"处理{group}")
    print('='*50)
    results=[]
    for factory in factory_cols:
        table=pd.crosstab(total_factory_dangerous[group],total_factory_dangerous[factory])
        if table.shape[1]<2:
            continue
        chi2,p,dof,expected=chi2_contingency(table)
        for i,group_val in enumerate(table.index):
            for j,factory_val in enumerate(table.columns):
                actual=table.loc[group_val,factory_val]
                expected_val=expected[i,j]
                total=table.loc[group_val].sum()
                results.append({"group":group,"group_value":group_val,"factory":factory,
                                "factory_value":factory_val,"actual_count":actual,"expected_count":round(expected_val,2),
                            "proportion":f"{actual/total:.1%}" if total>0 else "0.0%",
                            "ratio":round(actual/expected_val,2) if expected_val>0 else 0})
    result_df=pd.DataFrame(results)
    result_df=result_df.sort_values(["factory","group_value","factory_value"])
    result_df.to_csv(base_dir / f"期望值分析_{group}.csv",index=False)
print("文件已保存")