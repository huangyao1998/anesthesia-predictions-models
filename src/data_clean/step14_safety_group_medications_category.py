"""
术后药物模块
目的：生成术后疼痛（pain），消化（digest），循环（cycle）目录
"""
import pandas as pd
from pathlib import Path
safety_groups_medications_category_df=[{"drug_name":"palonosetron","group":"digest"},{"drug_name":"phenylephrine","group":"cycle"},
                {"drug_name":"mosapride","group":"digest"},{"drug_name":"famotidine","group":"digest"},
                {"drug_name":"pantoprazole","group":"digest"},{"drug_name":"desmopressin acetate","group":"cycle"},
                {"drug_name":"sucralfate","group":"digest"},{"drug_name":"amlodipine","group":"cycle"},
                {"drug_name":"nicardipine","group":"cycle"},{"drug_name":"aceclofenac","group":"pain"},
                {"drug_name":"lansoprazole lfdt","group":"digest"},{"drug_name":"lansoprazole","group":"digest"},
                {"drug_name":"rabeprazole","group":"digest"},{"drug_name":"zaltoprofen","group":"pain"},
                {"drug_name":"propacetamol","group":"pain"},{"drug_name":"acetaminophen","group":"pain"},
                {"drug_name":"fentanyl","group":"pain"},{"drug_name":"oxycodone","group":"pain"},
                {"drug_name":"itopride","group":"digest"},{"drug_name":"nimodipine","group":"cycle"},
                {"drug_name":"ramosetron","group":"digest"},{"drug_name":"ranitidine","group":"digest"},
                {"drug_name":"metoclopramide","group":"digest"},{"drug_name":"ondansetron","group":"digest"},
                {"drug_name":"lactulose","group":"digest"},{"drug_name":"nizatidine","group":"digest"},
                {"drug_name":"tramadol","group":"pain"}, {"drug_name":"ibuprofen","group":"pain"},
                {"drug_name":"remifentanil","group":"pain"}, {"drug_name":"dexketoprofen","group":"pain"},
                {"drug_name": "nalbuphine", "group": "pain"}, {"drug_name":"morphine sulfate","group":"pain"},
                {"drug_name":"digoxin","group":"pain"},{"drug_name": "gabapentin", "group": "pain"},
                {"drug_name":"nortriptyline","group":"pain"}, {"drug_name":"acetaminophen inj","group":"pain"},
                {"drug_name": "buprenorphine", "group": "pain"}, {"drug_name":"ketoprofen","group":"pain"},
                {"drug_name":"carbamazepine","group":"pain"}, {"drug_name":"","group":"pain"},
                {"drug_name": "fenopron", "group": "pain"}, {"drug_name":"pregabalin","group":"pain"}, {"drug_name":"codeine","group":"pain"},
                {"drug_name":"celecoxib","group":"pain"}, {"drug_name":"morphine","group":"pain"}, {"drug_name":"hydrocodone","group":"pain"},
                {"drug_name": "norepinephrine", "group": "cycle"},{"drug_name": "nitroglycerin", "group": "cycle"},
                {"drug_name": "esmolol", "group": "cycle"},{"drug_name": "pseudoephedrine", "group": "cycle"},
                {"drug_name": "atenolol", "group": "cycle"},{"drug_name": "vasopressin", "group": "cycle"},
                {"drug_name": "lercanidipine", "group": "cycle"},{"drug_name": "dopamine", "group": "cycle"},
                {"drug_name": "isosorbide mononitrate", "group": "cycle"},{"drug_name": "isosorbide dinitrate", "group": "cycle"},
                {"drug_name": "nifedipine", "group": "cycle"},{"drug_name": "labetalol", "group": "cycle"},
                {"drug_name": "labetalol", "group": "cycle"},{"drug_name": "nicorandil", "group": "cycle"},
                {"drug_name": "nebivolol", "group": "cycle"},{"drug_name": "dobutamine", "group": "cycle"},{"drug_name": "ephedrine", "group": "cycle"},
                {"drug_name": "epinephrine", "group": "cycle"},{"drug_name": "hydromorphone", "group": "cycle"},{"drug_name": "theophylline", "group": "cycle"},
                {"drug_name": "timolol", "group": "cycle"},{"drug_name": "betaxolol", "group": "cycle"},{"drug_name": "lacidipine", "group": "cycle"},
                {"drug_name": "s-amlodipine", "group": "cycle"}, {"drug_name": "benidipine", "group": "cycle"}, {"drug_name": "propranolol", "group": "cycle"},
                {"drug_name": "sotalol", "group": "cycle"},{"drug_name": "milrinone", "group": "cycle"},{"drug_name": "isoproterenol", "group": "cycle"},
                {"drug_name": "glyceryl trinitrate", "group": "cycle"},{"drug_name": "felodipine", "group": "cycle"},{"drug_name": "barnidipine", "group": "cycle"},
                {"drug_name": "manidipine", "group": "cycle"}, {"drug_name": "terlipressin", "group": "cycle"}, {"drug_name": "cilnidipine", "group": "cycle"},
                {"drug_name": "arotinolol", "group": "cycle"},{"drug_name": "metoprolol", "group": "cycle"},{"drug_name": "desmopressin", "group": "cycle"},
                {"drug_name": "dioctahedral smectite", "group": "digest"}, {"drug_name": "omeprazole", "group": "digest"},
                {"drug_name": "lafutidine", "group": "digest"},{"drug_name": "ilaprazole", "group": "digest"},{"drug_name": "pelubiprofen", "group": "pain"},
 ]
safety_groups_medications_category_df=pd.DataFrame(safety_groups_medications_category_df)
base_dir=Path(__file__).resolve().parents[2]
saver_folder=base_dir/"dictionaries"
saver_folder.mkdir(parents=True, exist_ok=True)
safety_groups_medications_category_df.to_csv(saver_folder / "safety_groups_medications_category.csv",index=False)
print("safety_groups_medications_category.csv已保存")
