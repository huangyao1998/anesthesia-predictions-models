"""
麻醉时间段清洗模块
负责将同一患者重复的麻醉时间段进行清洗
"""

import pandas as pd
from pathlib import Path
#手术表格，主要记录患者的基本信息（性别，年龄、身高、体重等），入院时间，麻醉开始时间，麻醉结束时间，出院时间
operations_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\operations.csv")
operations_df=pd.read_csv(operations_path)
# 把没有麻醉开始和结束时间的数据去除（anstart_time:麻醉开始时间，anend_time：麻醉结束时间）
operations_delect_gap=operations_df.dropna(subset=["anstart_time","anend_time"])
# 打印查看还剩多少完整数据
print(len(operations_delect_gap))
# 把清洗过的数据的患者的手术id和患者id及麻醉结束、开始时间筛选出来作为独立表格，用于之后筛选术中数据（subject_id：每个患者的身份id，op_id：每台手术的id）
anesthesia_time_df=operations_delect_gap[["op_id","subject_id","anstart_time","anend_time"]]
# 将整理后的麻醉时间文件储存于术中麻醉分组文件夹备份
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")
anesthesia_time_df.to_csv(save_folder / "anesthesia_time.csv",index=False)
print("文件已保存")
# 将麻醉时间先按照subject_id排序，同一subject_id下再按照anstart_time排序
anesthesia_time_df_sorted=anesthesia_time_df.sort_values(["subject_id","anstart_time"]).reset_index(drop=True)
# 检查患者的每次麻醉时间段是否有错误，排除麻醉时间段重叠
# 将患者按照subject_id分组，如果该id下只有一条记录代表患者只进行过一次手术，跳过，如果有多条记录将下一条的麻醉开始时间和上一条比较，如果重叠进行记录
# 更新麻醉结束时间，保留最大值进行下轮比较。
for id,group in anesthesia_time_df_sorted.groupby("subject_id"):
    if len(group)<2:
        continue
    overlap_cluster=[] # 记录麻醉时间段重叠的行（包括op_id,subject_id,anstart_time,anend_time）
    current_cluster=[group.index[0]]
    max_end=group.iloc[0]["anend_time"]
    for i in range(1,len(group)):
        row=group.iloc[1]
        if row["anstart_time"]<=max_end:
            current_cluster.append(group.index[i])
            max_end=max(max_end,row["anend_time"])
        else:
            if len(current_cluster)>1:
                overlap_cluster.append(current_cluster)
            if overlap_cluster:
                print(f"\nid={id}存在重叠区间，重叠组如下:")
                for cluster in overlap_cluster:
                    print("以下区间相互重叠：")
                    for idx in cluster:
                        row=group.loc[idx]
                        print(f"[{row['anstart_time']},{row['anend_time']}]")
            else:
                 continue







