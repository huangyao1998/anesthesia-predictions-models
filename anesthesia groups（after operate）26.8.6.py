from pathlib import Path
import pandas as pd
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）")###建立公共读取路径
###读取各分组文件
auxiliary_group_path=base_dir/"auxiliary_group.csv"
death_group_path=base_dir/"death_group.csv"
icu_group_path=base_dir/"icu_group.csv"
mews_safe_group_path=base_dir/"mews_safe_group.csv"
mews_unsafe_group_path=base_dir/"mews_unsafe_group.csv"
auxiliary_group=pd.read_csv(auxiliary_group_path)
death_group=pd.read_csv(death_group_path)
icu_group=pd.read_csv(icu_group_path)
mews_safe_group=pd.read_csv(mews_safe_group_path)
mews_unsafe_group=pd.read_csv(mews_unsafe_group_path)
all_op_ids=[]###建立一个空集存储各文件的所有id
for name,df in zip(["auxiliary_group","death_group","icu_group","mews_safe_group","mews_unsafe_group"],[auxiliary_group,death_group,icu_group,mews_safe_group,mews_unsafe_group]):###将文件名文件对应，遍历每一个文件
    all_op_ids.extend([(x,name) for x in df.iloc[:,0]])###将该文件名和op_id以元组的形式添加到all_op_ids里
op_id_dict={}###建立一个空字典
for op_id_val,source in all_op_ids:###对于all_op_ids集合里的元组
    op_id_dict.setdefault(op_id_val,set()).add(source)###添加第一次出现的op_id并记录来源于哪个表
for op_id_val,source in op_id_dict.items():###判断是否跨表出现
    if len(source)>1:###如果有
        print(f"op_id:{op_id_val},source:{source}")###打印op_id及来源
total_op_ids=pd.concat([auxiliary_group,death_group,icu_group,icu_group,mews_safe_group,mews_unsafe_group])###合并所有组的op_id
ward_time_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\ward_time.csv")###读取术后时间表
ward_time_df=pd.read_csv(ward_time_path)
ward_time_df["op_id"]=ward_time_df["op_id"].astype("int64")###统一格式
result=ward_time_df[~ward_time_df["op_id"].isin(total_op_ids["op_id"])]###判断w术后时间表里为归类的op_id
result=result["op_id"]###提取这些op_id
result=result.to_frame("op_id")###生成表格
saver_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\groups（after operate）")
result.to_csv(saver_folder / "no_monitor.csv",index=False)###保存
print("no_monitor.csv is saved")
