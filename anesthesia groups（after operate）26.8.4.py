from pathlib import Path
import pandas as pd
import numpy as np
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")###建立共用读取路径
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")###建立存储路径
bt_path=base_dir / "bt_agg.csv"###读取体温文件路径
df_bt=pd.read_csv(bt_path)###读取体温文件
def bt_label(series1):###定义一个函数用来对体温进行评分
    conditions1=[(series1<=35.0),(series1>35.0)&(series1<=36.0),(series1>=36.1)&(series1<=38.0),(series1>=38.1)&(series1<38.5),(series1>=38.5)]###评分条件
    choices1=[2,1,0,1,2]###对应的值
    return np.select(conditions1,choices1,default=-1)###进行匹配，意料之外的情况评分-1
insert_map=[("max_value","max_label"),("min_value","min_label")]###在体温最大值和最小值后插入max_label和min_label列
insert_map.sort(key=lambda x: df_bt.columns.get_loc(x[0]),reverse=True)###对列进行从右到左排列避免插错列
for original_col,new_col in insert_map:
    pos=df_bt.columns.get_loc(original_col)###获取max_value、min_value列的位置
    df_bt.insert(pos+1,new_col,bt_label(df_bt[original_col].round(1)))###体温四舍五入后评分并将值给插入列
df_bt["label"]=df_bt[["max_label","min_label"]].max(axis=1)###生成一列label存储min_label列和max_label列值较大的列
bt_label_df=df_bt.copy()###复制避免报错###复制避免报错
bt_label_df.to_csv(save_folder / "bt_label.csv",index=False)###存储文件###存储文件
print("bt_label.csv已保存")
rr_path=base_dir / "mews_rr_agg.csv"
df_rr=pd.read_csv(rr_path)
def rr_label(series2):###定义一个函数用来对呼吸进行评分
    conditions2=[(series2<=8),(series2>=9)&(series2<=14),(series2>=15)&(series2<=20),(series2>=21)&(series2<=29),(series2>=30)]###评分条件
    choices2=[2,0,1,2,3]###对应的值
    return np.select(conditions2,choices2,default=-1)###进行匹配，意料之外的情况评分-1
df_rr["avg_value"]=df_rr["avg_value"].round().astype(int)###rr四舍五入转化为整数后评分并将值给插入列
df_rr['label']=rr_label(df_rr["avg_value"])##生成一列label存储评分
rr_label_df=df_rr.copy()###复制避免报错
rr_label_df.to_csv(save_folder / "rr_label.csv",index=False)###存储文件
print("rr_label.csv已保存")
###hr、sbp处理逻辑同rr
hr_path=base_dir / "mews_hr_agg.csv"
df_hr=pd.read_csv(hr_path)
def hr_label(series3):
    conditions3=[(series3<=40),(series3>=41)&(series3<=50),(series3>=51)&(series3<=100),(series3>=101)&(series3<=110),(series3>=111)&(series3<130),(series3>=130)]
    choices3=[2,1,0,1,2,3]
    return np.select(conditions3,choices3,default=-1)
df_hr["avg_value"]=df_hr["avg_value"].round().astype(int)
df_hr['label']=hr_label(df_hr["avg_value"])
hr_label_df=df_hr.copy()
hr_label_df.to_csv(save_folder / "hr_label.csv",index=False)
print("hr_label.csv已保存")
sbp_path=base_dir / "mews_nibp_sbp_agg.csv"
df_sbp=pd.read_csv(sbp_path)
def sbp_label(series4):
    conditions4=[(series4<=70),(series4>=71)&(series4<=80),(series4>=81)&(series4<=100),(series4>=101)&(series4<=199),(series4>=200)]
    choices4=[3,2,1,0,2]
    return np.select(conditions4,choices4,default=-1)
df_sbp["avg_value"]=df_sbp["avg_value"].round().astype(int)
df_sbp['label']=sbp_label(df_sbp["avg_value"])
sbp_label_df=df_sbp.copy()
df_sbp.to_csv(save_folder / "sbp_label.csv",index=False)
print("dbp_label.csv已保存")
dfs=[bt_label_df,rr_label_df,hr_label_df,sbp_label_df]
for df in dfs:
    if(df["label"]==-1).any():
        print("label存在-1")
    else:
        print("label不存在-1")