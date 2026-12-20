"""
平滑、聚合模块供之后数据调包使用
平滑：1.保留峰值聚合,供术中数据使用，此数据为回顾性数据，术中若出现血压异常，在下一次测量前麻醉医生已行处理，所以，术中异常数值应当是单点样，
若用时间窗口平滑，大量正常数据会把异常数据抹平平滑到正常区间；故采用保留峰值的处理方式；2.时间窗口聚合,供术后数据使用，术后异常确定通常需要多次
测量，根据平均情况确定，故采用窗口平均。
聚合：主要用于术后数据聚合，采取1h窗口聚合
"""
import numpy as np
from scipy.signal import medfilt, savgol_filter
import pandas as pd
def smooth_keep_peak(value,med_kernel=3,sg_window=3,sg_order=2):
    """
    保留峰值平滑
    中值滤波去除极端异常值，保证数据可信度，窗口（med_kernel）为3，原因：1.窗口要为奇数，2.窗口不能过大，否则真实异常容易丢失，3.符合临床逻辑，
    若异常再测一次，2次异常，可排除体位，电刀，仪器异常导致的异常数值）
    对窗口进行保底操作，保证为奇数，对阶数保底，符合数学要求阶数小于窗口
    进行保峰平滑
    """
    value=np.asarray(value,dtype=float)
    if len(value)<max(med_kernel,sg_window):
        return value
    value_med=medfilt(value,kernel_size=med_kernel)
    win=sg_window if sg_window%2==1 else sg_window+1
    order=min(sg_order,win-1)
    return savgol_filter(value_med,window_length=win,polyorder=order).round()
def  smooth_15min(group,name):
    """
    时间窗口平滑，若患者无异常情况5分钟测一次，取15min即确保有3个值
    转化时间格式从相对值转化为时间，将时间设置为索引
    按照15分钟为间隔，从中心向前7.5分钟内的数值，向后7.5分钟内的数值，共同取平均值
    """
    group=group.sort_values("chart_time")
    temp_time=pd.to_datetime("2000-01-01")+pd.to_timedelta(group["chart_time"],unit="m")
    group=group.set_index(temp_time)
    group[f"{name}"]=group[f"{name}"].rolling("15min",center=True,min_periods=1).mean()
    group=group.reset_index(drop=True)
    return group
def agg_for_smooth(df,name):
    """
    将时间转化为数字后，计算出相较于结束检测时间的相对时间
    利用相对时间算出每个检测项目位于监测结束时间前的第几个1小时区间
    分组取平均值在
    """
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









