
import os
import pandas as pd

dd = pd.read_csv("reports/audit/data_dictionary_draft.csv")
os.makedirs("data", exist_ok=True)
lines = ["# Data Dictionary", "",
         "| Cột | Mô tả | Kiểu | % thiếu | Min | Max | Số giá trị khác nhau |",
         "|---|---|---|---|---|---|---|"]
for _, r in dd.iterrows():
    lines.append(f"| `{r['column']}` | {r['description']} | {r['dtype']} | {r['pct_missing']} "
                 f"| {r['min']} | {r['max']} | {r['n_unique']} |")
with open("data/data_dictionary.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"Đã ghi data/data_dictionary.md ({len(dd)} cột)")
