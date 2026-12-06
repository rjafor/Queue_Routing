"""Supplemental class-level rejection audit using frozen policies and held-out traces."""
from pathlib import Path
import numpy as np
import pandas as pd
from train import ROOT, METHODS, BASELINES, TRAIN_SEEDS, TEST_SEEDS, SCENARIOS, slug, evaluate

def main():
    rows=[]
    for m in BASELINES+METHODS:
        for s in ([-1] if m in BASELINES else TRAIN_SEEDS):
            policy=m if s==-1 else np.load(ROOT/'results'/f'{slug(m)}_{s}_policy.npy')
            for scenario in SCENARIOS:
                _,d=evaluate(policy,scenario,TEST_SEEDS,True);d=pd.DataFrame(d);d=d[d.job!=0]
                for j in (1,2):
                    t=d[d.job==j];rows.append(dict(method=m,train_seed=s,scenario=scenario,job_class='small' if j==1 else 'large',rejection_rate=(t.action==2).mean(),arrivals=len(t)))
    out=pd.DataFrame(rows);out.to_csv(ROOT/'results'/'class_rejection_per_seed.csv',index=False)
    out.groupby(['method','scenario','job_class']).rejection_rate.mean().reset_index().to_csv(ROOT/'results'/'class_rejection_summary.csv',index=False)
    print(out.groupby(['method','scenario','job_class']).rejection_rate.mean().unstack().round(4))
if __name__=='__main__':main()
