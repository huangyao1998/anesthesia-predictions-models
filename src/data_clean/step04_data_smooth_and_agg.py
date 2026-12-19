import numpy as np
from scipy.signal import medfilt, savgol_filter
import pandas as pd
def smooth_keep_peak(value,med_kernel=3,sg_window=3,sg_order=2):
    value=np.asarray(value,dtype=float)
    if len(value)<max(med_kernel,sg_window):
        return value
    value_med=medfilt(value,kernel_size=med_kernel)
    win=sg_window if sg_window%2==1 else sg_window+1
    order=min(sg_order,win-1)
    return savgol_filter(value_med,window_length=win,polyorder=order).round()
def  smooth_15min(group,name):###定义一个函数用于平滑数据
    group=group.sort_values("chart_time")###先对检测时间进行排序
    temp_time=pd.to_datetime("2000-01-01")+pd.to_timedelta(group["chart_time"],unit="m")###转化为数字格式
    group=group.set_index(temp_time)###将时间设置为索引
    group[f"{name}"]=group[f"{name}"].rolling("15min",center=True,min_periods=1).mean()###以5min为时间窗取平均值进行平滑去噪
    group=group.reset_index(drop=True)###重置索引
    return group
def agg_for_smooth(df,name):
    df=df.reset_index(drop=True)
    df["chart_time"]=pd.to_numeric(df["chart_time"])###将检测时间格式转化为数字
    df["end_time"]=pd.to_numeric(df["end_time"])###将最后的检测截止时间格式转化为数字
    df["rel_time"] = df["end_time"] - df["chart_time"]###计算出每个检测时间相对于截止时间的相对时间
    df["hour_bucket"] = df["rel_time"] // 60###聚合时间窗口为60min
    df = df.groupby(["op_id", "hour_bucket"])[f"{name}"].mean().reset_index()###对平滑后的值进行聚合
    df["time"] = df["hour_bucket"] * 60
    df=df[["op_id","time",f"{name}"]].copy()
    return df###恢复时间
    ###重命名计算后的值为avg_value









