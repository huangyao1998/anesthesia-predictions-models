import pandas as pd
from pathlib import Path
from functools import reduce
import numpy as np
base_dir=Path(__file__).resolve().parents[2]
labs_during_anesthesia_path=base_dir/"temp_data/temp_clean_data/04_labs_during_anesthesia_time_dup_clean.csv"###建立读取路径
clean_save_dir=base_dir/"temp_data/temp_clean_data"
temp_ph_groups_save_dir=base_dir/"temp_data/temp_divide_group/temp_PH_groups"
labs_during_anesthesia_df=pd.read_csv(labs_during_anesthesia_path)
labs_during_anesthesia_df["op_id"]=labs_during_anesthesia_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
paco2_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="paco2"]
paco2_labs_during_anesthesia_df=paco2_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"paco2"})###提取术中的paco2数据
hco3_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="hco3"]
hco3_labs_during_anesthesia_df=hco3_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"hco3"})
ph_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="ph"]###提取术中的hco3数据
ph_labs_during_anesthesia_df=ph_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"ph"})
dfs=[ph_labs_during_anesthesia_df,paco2_labs_during_anesthesia_df,hco3_labs_during_anesthesia_df]
acid_base_during_anesthesia_df=reduce(lambda left,right:pd.merge(left,right,on=["op_id","chart_time"],how="inner"),dfs)
print(f"paco2,最大值：{acid_base_during_anesthesia_df["paco2"].max()},最小值：{acid_base_during_anesthesia_df["paco2"].min()}")
print(f"hco3,最大值：{acid_base_during_anesthesia_df["hco3"].max()},最小值：{acid_base_during_anesthesia_df["hco3"].min()}")
print(f"ph,最大值：{acid_base_during_anesthesia_df["ph"].max()},最小值：{acid_base_during_anesthesia_df["ph"].min()}")
ph_calculate=6.1+np.log10(acid_base_during_anesthesia_df["hco3"]/(0.03*acid_base_during_anesthesia_df["paco2"]))
acid_base_during_anesthesia_df['tag']=np.where((acid_base_during_anesthesia_df["ph"]>=ph_calculate-0.04)&
                                               (acid_base_during_anesthesia_df["ph"]<=ph_calculate+0.04),True,False)
acid_base_during_anesthesia_ph_error_df=acid_base_during_anesthesia_df[acid_base_during_anesthesia_df["tag"]==False]
print("因ph与计算结果不符删除条数:")
print(len(acid_base_during_anesthesia_ph_error_df))
acid_base_during_anesthesia_no_error_df=acid_base_during_anesthesia_df[acid_base_during_anesthesia_df["tag"]!=False].copy()
acid_base_during_anesthesia_no_error_df=acid_base_during_anesthesia_no_error_df.sort_values(["op_id","chart_time"])
def acid_base_row_choice(g):
    if len(g)==1:
        return g
    first_time=g["chart_time"].iloc[0]
    within=g[g["chart_time"]-first_time<=10]
    return within.iloc[[-1]]
acid_base_during_anesthesia_clean_df=acid_base_during_anesthesia_no_error_df.groupby("op_id",group_keys=False).apply(acid_base_row_choice).reset_index(drop=True)
acid_base_during_anesthesia_clean_df.to_csv(clean_save_dir/"07_acid_base_during_anesthesia_clean.csv",index=False)
print(f"文件已保存,有{len(acid_base_during_anesthesia_clean_df)}条")

#

















