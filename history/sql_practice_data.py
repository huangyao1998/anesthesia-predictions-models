import sqlite3
import pandas as pd
from pathlib import Path
df_names=["medications","operations","vitals","ward_vitals","labs"]
base_dir=Path(r"C:\data_sql_practice")
for name in df_names:
    df_path=base_dir/f"{name}.csv"
    df=pd.read_csv(df_path)
    conn=sqlite3.connect(base_dir/"sql_practice.db")
    df.to_sql(name=name,con=conn,index=False,if_exists="replace")
    print(f"{name}.csv已保存入数据库")
