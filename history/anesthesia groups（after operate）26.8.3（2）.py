from pathlib import Path
import pandas as pd
base_dir=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")###建立公共读取路径
###以下为读取mews的子文件（nibp\hr\rr\bt)
mews_nibp_sbp_path=base_dir/"mews_nibp_sbp.csv"
mews_nibp_sbp_df=pd.read_csv(mews_nibp_sbp_path)
mews_hr_path=base_dir/"mews_hr.csv"
mews_hr_df=pd.read_csv(mews_hr_path)
mews_rr_path=base_dir/"mews_rr.csv"
mews_rr_df=pd.read_csv(mews_rr_path)
def  smooth_5min(group):###定义一个函数用于平滑数据
    group=group.sort_values("chart_time")###先对检测时间进行排序
    temp_time=pd.to_datetime("2000-01-01")+pd.to_timedelta(group["chart_time"],unit="m")###转化为数字格式
    group=group.set_index(temp_time)###将时间设置为索引
    group["value_smooth"]=group["value"].rolling("5min",center=True,min_periods=1).mean()###以5min为时间窗取平均值进行平滑去噪
    group=group.reset_index(drop=True)###重置索引
    return group
mews_nibp_sbp_df_smooth=mews_nibp_sbp_df.groupby("op_id").apply(smooth_5min)###对nibp按照手术编号分组后进行平滑去噪
mews_hr_df_smooth=mews_hr_df.groupby("op_id").apply(smooth_5min)###对心率手术编号分组后进行平滑去噪
mews_rr_df_smooth=mews_rr_df.groupby("op_id").apply(smooth_5min)###对呼吸手术编号分组后进行平滑去噪
###以下为建立键值对，字典、命名，保存文件
dfs={"mews_nibp_sbp_smooth.csv":mews_nibp_sbp_df_smooth,"mews_hr_smooth.csv":mews_hr_df_smooth,"mews_rr_smooth.csv":mews_rr_df_smooth}
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")
for fname,df in dfs.items():
    df.to_csv(save_folder/fname,index=False)
    print(f"{fname} is saved")
mews_nibp_sbp_df_smooth_path=base_dir/"mews_nibp_sbp_smooth.csv"
mews_nibp_sbp_df_smooth=pd.read_csv(mews_nibp_sbp_df_smooth_path)
mews_hr_df_smooth_path=base_dir/"mews_hr_smooth.csv"
mews_hr_df_smooth=pd.read_csv(mews_hr_df_smooth_path)
mews_rr_df_smooth_path=base_dir/"mews_rr_smooth.csv"
mews_rr_df_smooth=pd.read_csv(mews_rr_df_smooth_path)
dfs={"mews_nibp_sbp_agg.csv":mews_nibp_sbp_df_smooth,"mews_hr_agg.csv":mews_hr_df_smooth,"mews_rr_agg.csv":mews_rr_df_smooth}
save_folder=Path(r"C:\Users\黄尧\Desktop\anesthesia  predictionmodels\anesthesia groups（after operate）\mews")
###以下为聚合数据部分
for fname,df in dfs.items():
    df["chart_time"]=pd.to_numeric(df["chart_time"])###将检测时间格式转化为数字
    df["end_time"]=pd.to_numeric(df["end_time"])###将最后的检测截止时间格式转化为数字
    df["rel_time"] = df["end_time"] - df["chart_time"]###计算出每个检测时间相对于截止时间的相对时间
    df["hour_bucket"] = df["rel_time"] // 60###聚合时间窗口为60min
    df_agg = df.groupby(["op_id", "hour_bucket"])["value_smooth"].mean().reset_index()###对平滑后的值进行聚合
    df_agg["time"] = df_agg["hour_bucket"] * 60###恢复时间
    df_agg.rename(columns={"value_smooth": "avg_value"}, inplace=True)###重命名计算后的值为avg_value
    df_agg.to_csv(save_folder/fname,index=False)###保存
    print(f"{fname} is saved")
###体温的单独处理
mews_bt_path=base_dir/"mews_bt.csv"
mews_bt_df=pd.read_csv(mews_bt_path)
mews_bt_df["rel_time"]=mews_bt_df['end_time']-mews_bt_df['chart_time']######计算出每个检测时间相对于截止时间的相对时间
mews_bt_df["hour_bucket"]=mews_bt_df["rel_time"]//60###时间窗口为60min
bt_result=mews_bt_df.groupby(["op_id","hour_bucket"])["value"].agg(["max","min"]).reset_index()###筛选出这段时间体温的最大值和最小值
bt_result["time"]=bt_result["hour_bucket"]*60###恢复时间
bt_result.rename(columns={"max":"max_value","min":"min_value"},inplace=True)###保留每个小时内的最高体温和最低体温
bt_agg=bt_result[["op_id","time","max_value","min_value"]]
bt_agg.to_csv(save_folder/"bt_agg.csv",index=False)
print(f"bt_agg is saved")
