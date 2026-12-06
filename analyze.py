"""Aggregate matched held-out traces and produce presentation-ready plots."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
METHODS=['Shortest time','Immediate reward','Q-learning','Double DQN']
SCENARIOS=['normal','high_load','changed_mix']
COLORS=['#64748b','#d97706','#0284c7','#0f766e']
LABELS=['Normal','High load','Changed mix']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#23334d','xtick.color':'#334155','ytick.color':'#334155','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
def save(fig,name):fig.tight_layout();fig.savefig(OUT/name,dpi=190,bbox_inches='tight',facecolor='white');plt.close(fig)
def main():
    test=pd.read_csv(OUT/'heldout_test.csv');v=pd.read_csv(OUT/'validation.csv');metrics=['reward','mean_latency','p95_latency','rejection','cpu_util','acc_util','cost_per_arrival']
    # Unit of replication is training seed, with equal weight across the 20 fixed test traces.
    per=test.groupby(['method','train_seed','scenario'])[metrics].mean().reset_index();per.to_csv(OUT/'per_seed_metrics.csv',index=False)
    rows=[];pairs=[];plateaus=[]
    for scenario in SCENARIOS:
        sub=per[per.scenario==scenario];best=max(METHODS[:2],key=lambda m:float(sub[sub.method==m].reward.iloc[0]));baseline=float(sub[sub.method==best].reward.iloc[0]);br=float(sub[sub.method==best].rejection.iloc[0])
        for m in METHODS:
            d=sub[sub.method==m];row={'scenario':scenario,'method':m,'n_train_seeds':len(d) if m in METHODS[2:] else 0}
            for met in metrics:row[met]=float(d[met].mean());row[met+'_sd']=float(d[met].std(ddof=1)) if len(d)>1 else None
            rows.append(row)
            if m in METHODS[2:]:
                # Each learned policy is paired with the same heuristic and identical trace set.
                diffs=d.reward.to_numpy()-baseline;delta=float(diffs.mean());half=2.776445*float(diffs.std(ddof=1))/np.sqrt(len(diffs))
                pairs.append(dict(scenario=scenario,method=m,best_heuristic=best,delta=delta,ci_low=delta-half,ci_high=delta+half,rejection_delta_pp=100*(float(d.rejection.mean())-br)))
    for (m,s),d in v.groupby(['method','seed']):
        d=d.sort_values('step');final=float(d.reward.iloc[-1]);close=np.abs(d.reward.to_numpy()-final)<=.05
        # Earliest three successive evaluation scores within tolerance of final score.
        hits=[int(d.step.iloc[i]) for i in range(len(d)-2) if close[i:i+3].all()]
        plateaus.append(dict(method=m,seed=int(s),first_three_checkpoint_start=hits[0] if hits else None,final_three_within=bool(close[-3:].all()),final_reward=final,elapsed_seconds=float(d.training_seconds.iloc[-1])))
    summary=pd.DataFrame(rows);summary.to_csv(OUT/'summary.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'paired_differences.csv',index=False);pd.DataFrame(plateaus).to_csv(OUT/'plateaus.csv',index=False)
    # Mean and sample SD across five independent training seeds; not uncertainty over traces.
    fig,ax=plt.subplots(figsize=(8.7,4.35))
    for m,c in zip(METHODS[2:],COLORS[2:]):
        g=v[v.method==m].groupby('step').reward.agg(['mean','std']);x=g.index.to_numpy()/1000;y=g['mean'].to_numpy();sd=g['std'].to_numpy();ax.plot(x,y,'o-',label=m,color=c,lw=2,ms=4);ax.fill_between(x,y-sd,y+sd,color=c,alpha=.13)
    # Evaluate best heuristic on validation traces rather than leak test data into chart.
    from train import evaluate,VAL_SEEDS
    for m,c in zip(METHODS[:2],COLORS[:2]):
        r,_=evaluate(m,'normal',VAL_SEEDS);ax.axhline(np.mean([i['reward'] for i in r]),color=c,ls='--',lw=1.5,label=m)
    ax.set(xlabel='Training interactions (thousands of slots)',ylabel='Validation reward per arrival',title='Learning progress on independent validation traces');ax.legend(loc='lower right',frameon=False,ncol=2,fontsize=9);save(fig,'learning_curve.png')
    fig,ax=plt.subplots(figsize=(8.7,4.35));x=np.arange(3);w=.18
    for i,(m,c) in enumerate(zip(METHODS,COLORS)):
        g=summary.set_index(['scenario','method']).loc[[(s,m) for s in SCENARIOS]];ys=g.reward.to_numpy();err=g.reward_sd.fillna(0).to_numpy();ax.bar(x+(i-1.5)*w,ys,w,label=m,color=c,yerr=err,capsize=3); 
        for xp,y,e in zip(x+(i-1.5)*w,ys,err):ax.text(xp,y+e+.023,f'{y:.3f}',ha='center',va='bottom',fontsize=8)
    ax.set_xticks(x,LABELS);ax.set(ylabel='Mean reward per arrival',title='Held-out performance across workload conditions',ylim=(min(0,summary.reward.min()-.2),summary.reward.max()+.24));ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,fontsize=9);save(fig,'test_rewards.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3));
    for ax,met,title,scale in zip(axes,['p95_latency','rejection'],['Mean trace P95 accepted-job latency','Rejection rate'],[1,100]):
        for i,(m,c) in enumerate(zip(METHODS,COLORS)):
            g=summary.set_index(['scenario','method']).loc[[(s,m) for s in SCENARIOS]];ax.bar(x+(i-1.5)*w,g[met]*scale,w,color=c,label=m)
        ax.set_xticks(x,LABELS,rotation=12);ax.set_title(title,fontsize=11);ax.set_ylabel('Slots' if scale==1 else '% of arrivals')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.5,-.04),ncol=4,frameon=False,fontsize=9);fig.tight_layout(rect=(0,.08,1,1));fig.savefig(OUT/'latency_rejection.png',dpi=190,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.0));
    for ax,m,c,title in zip(axes,METHODS[2:],COLORS[2:],['Tabular: absolute TD error','Double DQN: Huber loss']):
        d=v[v.method==m].dropna(subset=['mean_loss']);g=d.groupby('step').mean_loss.agg(['mean','std']);xs=g.index.to_numpy()/1000;ys=g['mean'].to_numpy();std=g['std'].to_numpy();ax.plot(xs,ys,'o-',color=c);ax.fill_between(xs,np.maximum(0,ys-std),ys+std,color=c,alpha=.16);ax.set(xlabel='Training interactions (thousands)',title=title,ylabel='Mean interval diagnostic')
    save(fig,'optimization.png')
    print(summary[['scenario','method','reward','reward_sd','mean_latency','p95_latency','rejection','cpu_util','acc_util']].to_string(index=False));print('\nPAIRED');print(pd.DataFrame(pairs).to_string(index=False));print('\nPLATEAUS');print(pd.DataFrame(plateaus).to_string(index=False))
if __name__=='__main__':main()
