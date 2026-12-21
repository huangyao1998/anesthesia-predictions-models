"""
术中血气分组前数据清理模块
对术中血压在分组前对不合理数据（比如动脉穿刺前的0记录段，体位变换导致血压错误的记录）进行处理
注：paco2：二氧化碳分压，hco3：碳酸氢根，ph：酸碱度
"""
import pandas as pd
from pathlib import Path
from functools import reduce
import numpy as np
import warnings
warnings.filterwarnings("ignore",category=FutureWarning)
base_dir=Path(__file__).resolve().parents[2]
labs_during_anesthesia_path=base_dir/"temp_data/temp_clean_data/04_labs_during_anesthesia_time_dup_clean.csv"###建立读取路径
clean_save_dir=base_dir/"temp_data/temp_clean_data"
temp_ph_groups_save_dir=base_dir/"temp_data/temp_divide_group/temp_PH_groups"
# 提取麻醉期间的血气分析数据
labs_during_anesthesia_df=pd.read_csv(labs_during_anesthesia_path)
labs_during_anesthesia_df["op_id"]=labs_during_anesthesia_df["op_id"].astype(int)###将术中监测数据文件的op_id格式统一化
paco2_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="paco2"]
paco2_labs_during_anesthesia_df=paco2_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"paco2"})###提取术中的paco2数据
hco3_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="hco3"]
hco3_labs_during_anesthesia_df=hco3_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"hco3"})
ph_labs_during_anesthesia_df=labs_during_anesthesia_df[labs_during_anesthesia_df["item_name"]=="ph"]###提取术中的hco3数据
ph_labs_during_anesthesia_df=ph_labs_during_anesthesia_df[["op_id","chart_time","value"]].rename(columns={"value":"ph"})
dfs=[ph_labs_during_anesthesia_df,paco2_labs_during_anesthesia_df,hco3_labs_during_anesthesia_df]
# 合并表格后进行计算，采用都有才保留的合并方式，因为血气的计算需要3个值共同作用，缺一个就无法验证是否正确，删除确保数据真实性，同时查看极值是否在生理极限范围内
acid_base_during_anesthesia_df=reduce(lambda left,right:pd.merge(left,right,on=["op_id","chart_time"],how="inner"),dfs)
print(f"paco2,最大值：{acid_base_during_anesthesia_df["paco2"].max()},最小值：{acid_base_during_anesthesia_df["paco2"].min()}")
print(f"hco3,最大值：{acid_base_during_anesthesia_df["hco3"].max()},最小值：{acid_base_during_anesthesia_df["hco3"].min()}")
print(f"ph,最大值：{acid_base_during_anesthesia_df["ph"].max()},最小值：{acid_base_during_anesthesia_df["ph"].min()}")
ph_calculate=6.1+np.log10(acid_base_during_anesthesia_df["hco3"]/(0.03*acid_base_during_anesthesia_df["paco2"]))
# 采用Henderson-Hasselbalch方程来验证三方数据是否合规，排除录入错误
acid_base_during_anesthesia_df['tag']=np.where((acid_base_during_anesthesia_df["ph"]>=ph_calculate-0.04)&
                                               (acid_base_during_anesthesia_df["ph"]<=ph_calculate+0.04),True,False)
acid_base_during_anesthesia_ph_error_df=acid_base_during_anesthesia_df[acid_base_during_anesthesia_df["tag"]==False]
print("因ph与计算结果不符删除条数:")
print(len(acid_base_during_anesthesia_ph_error_df))
acid_base_during_anesthesia_no_error_df=acid_base_during_anesthesia_df[acid_base_during_anesthesia_df["tag"]!=False].copy()
# 排除检测错误的数据，若检测结果与术中情况不吻合，在浏览完结果后通常行二次检测，若结果可信则不会再非常短期的时间行二次检查，通常二次检测要在到达药物起作用时间后，
# 所以以10分钟为界限，当10分钟内有多次血气检测时保留检测最后一条
acid_base_during_anesthesia_no_error_df.to_csv(clean_save_dir/"07_acid_base_during_anesthesia_no_error.csv",index=False)
print(f"文件已保存,有{len(acid_base_during_anesthesia_no_error_df)}条")
def acid_base_row_choice(g):
    """
    当整个手术过程在只有一条时保留，
    若多条，将第一条的时间设置为起始点，检查10分钟内的条数，若只有1条该条保留，若有其它保留最后1条
    更新起始条索引
    """
    g=g.sort_values("chart_time").reset_index(drop=True)
    if len(g)==1:
        return g
    selected_rows=[]
    start_id=0
    n=len(g)
    while start_id<n:
        first_time=g.loc[start_id,"chart_time"]
        mask=(g["chart_time"]-first_time)<=10
        rows=g.index[start_id:][mask[start_id:]]
        if len(rows)==1:
            last_row=start_id
        else:
            last_row=rows[-1]
        selected_rows.append(last_row)
        start_id = last_row + 1
    return g.loc[selected_rows]
acid_base_during_anesthesia_clean_df=(acid_base_during_anesthesia_no_error_df.groupby("op_id",group_keys=False).
                                      apply(acid_base_row_choice,include_groups=True).reset_index(drop=True))
acid_base_during_anesthesia_clean_df.to_csv(clean_save_dir/"07_acid_base_during_anesthesia_clean.csv",index=False)
print(f"文件已保存,有{len(acid_base_during_anesthesia_clean_df)}条")

#

















