import pandas as pd
from pathlib import Path
operations_path=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）\operations.csv")##读取文档路径
operations_df=pd.read_csv(operations_path)###读取文档（说明：subject_id:患者id，一个id代表一个独立的患者，anstart_time:麻醉开始时间，anend——time：麻醉结束时间）
operations_delect_gap=operations_df.dropna(subset=["anstart_time","anend_time"])###把没有麻醉开始和结束时间的数据去除
print(len(operations_delect_gap))###打印查看还剩多少
anesthesia_time_df=operations_delect_gap[["op_id","subject_id","anstart_time","anend_time"]]###把清洗过的数据的麻醉结束和开始时间筛选出来作为独立表格，用于之后筛选术中数据
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（operating）")###建立存储路径
anesthesia_time_df.to_csv(save_folder / "anesthesia_time.csv",index=False)###先保存麻醉时间表格
print("文件已保存")###打印结束语
anesthesia_time_df_sorted=anesthesia_time_df.sort_values(["subject_id","anstart_time"]).reset_index(drop=True)###取出subject_id和麻醉开始时间，并去除索引
for id,group in anesthesia_time_df_sorted.groupby("subject_id"):###将麻醉时间表格按照subject_id分组后进行循环
    if len(group)<2:
        continue  ###如果该subject_id下没有数据就跳过
    overlap_cluster=[] ###建立一个空合集，用于储存同一subject_id下麻醉时间段重复的数据（包括subject_id,anstart_time,anend_time)
    current_cluster=[group.index[0]]###建立一个空集合，用于存储第一个subject_id下的数据
    max_end=group.iloc[0]["anend_time"]###建立一个值等于该subject_id下第一行的麻醉结束时间
    for i in range(1,len(group)):###建立一个循环，用于遍历该subject_id下的每一行
        row=group.iloc[1]###建立一个空值等于该subject_id下的第二行，因为第一行的值已经赋给了“max_end”
        if row["anstart_time"]<=max_end:### 用该行的anstart_time的值和max_end的值进行比较，如果该场手术的麻醉开始时间在上一场麻醉时间结束之前则：
            current_cluster.append(group.index[i])###如果重叠将该subject_id的行索引存储到current_cluster集合中
            max_end=max(max_end,row["anend_time"])###更新最大anend_进行比较
        else:
            if len(current_cluster)>1:###如果current_cluster里存在行索引
                overlap_cluster.append(current_cluster)###将该索引添加到overlap_cluster
            if overlap_cluster:###如果overlap_cluster下有数据
                print(f"\nid={id}存在重叠区间，重叠组如下:")###打印重复区间subject_id
                for cluster in overlap_cluster:
                    print("以下区间相互重叠：")###打印重复时间段
                    for idx in cluster:
                        row=group.loc[idx]###取出该行索引对应的行
                        print(f"[{row['anstart_time']},{row['anend_time']}]")###取出改行的麻醉结束和开始时间
            else:
                 continue
###将没有麻醉时间的op_id数据删除，整理麻醉时间表，确定时间没有重叠






