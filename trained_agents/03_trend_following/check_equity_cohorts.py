import json

with open("train_indian_market_sp03.py", "r", encoding="utf-8") as f:
    lines = f.readlines()
for i, line in enumerate(lines):
    if "TOP_20_BLUECHIPS" in line:
        print(f"Line {i+1}: {line.strip()}")
        for j in range(i+1, min(i+15, len(lines))):
            print(f"  {lines[j].strip()}")
        break

with open("outputs/sp03_trend_following/indian_market_run_001/evaluation_metrics.json", "r") as f:
    m = json.load(f)

print("\nOriginal Evaluation Metrics Keys:", list(m.keys()))
for k in ["test_set", "unseen_stocks_cohort", "top20_bluechips_cohort", "backtest_sebi_long_only"]:
    if k in m:
        print(f"\n{k}:")
        if isinstance(m[k], dict):
            for sub_k, sub_v in list(m[k].items())[:10]:
                print(f"  {sub_k}: {sub_v}")
        else:
            print(f"  {m[k]}")
