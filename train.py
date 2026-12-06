"""Part 2: masked Q-learning and Double DQN on a bounded FIFO routing model."""
from __future__ import annotations
import argparse, csv, json, random, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
try:
    import gymnasium as gym
    BaseEnv=gym.Env
except ImportError:
    gym=None; BaseEnv=object
ROOT=Path(__file__).resolve().parent
SERVICE=np.array([[0,2,6],[0,3,2]],dtype=int)
COST=(.1,.4)
SCENARIOS={'normal':(.65,.70),'high_load':(.90,.70),'changed_mix':(.65,.40)}
GAMMA=.95; HORIZON=1000
TRAIN_SEEDS=list(range(11,16)); VAL_SEEDS=list(range(2000,2005)); TEST_SEEDS=list(range(3000,3020))
METHODS=['Q-learning','Double DQN']; BASELINES=['Shortest time','Immediate reward']
def slug(m):return m.lower().replace('-','').replace(' ','')
def arrivals(seed,p=.65,small=.70,length=HORIZON+1):
    rng=np.random.default_rng(seed)
    return np.where(rng.random(length)<p,np.where(rng.random(length)<small,1,2),0).astype(int)
def feasible(s):
    c,a,j=map(int,s)
    return (j!=0 and c+SERVICE[0,j]<=12,j!=0 and a+SERVICE[1,j]<=12,True)
STATES=np.array(list(np.ndindex(13,13,3)))
MASK=np.array([feasible(s) for s in STATES]).reshape(13,13,3,3)
VALID={s:np.flatnonzero(MASK[s]) for s in np.ndindex(13,13,3)}
def transition(s,action,next_job):
    """Exact FIFO workload update; action 2 is no-op if there is no job."""
    c,a,j=map(int,s);w=[c,a];latency=cost=0.;rejected=False
    if not MASK[s][action]:raise ValueError('Infeasible action')
    if j==0:reward=0.
    elif action==2:reward=-2.;rejected=True
    else:
        w[action]+=int(SERVICE[action,j]);latency=float(w[action]);cost=COST[action];reward=2.-.2*latency-cost
    return (max(0,w[0]-1),max(0,w[1]-1),int(next_job)),reward,dict(latency=latency,cost=cost,rejected=rejected,busy_cpu=int(w[0]>0),busy_acc=int(w[1]>0))
class QueueEnv(BaseEnv):
    """Gymnasium reset/step signatures; native spaces if Gymnasium is installed."""
    def __init__(self,p=.65,small=.70):
        self.p,self.small=p,small;self.rng=np.random.default_rng()
        if gym is not None:
            self.observation_space=gym.spaces.MultiDiscrete([13,13,3]);self.action_space=gym.spaces.Discrete(3)
    def reset(self,*,seed=None,options=None):
        if gym is not None:super().reset(seed=seed)
        if seed is not None:self.rng=np.random.default_rng(seed)
        self.trace=(options or {}).get('trace')
        if self.trace is None:self.trace=arrivals(self.rng.integers(2**32),self.p,self.small)
        self.t=0;self.s=(0,0,int(self.trace[0]));return np.array(self.s),{'mask':MASK[self.s].copy()}
    def step(self,action):
        self.t+=1;self.s,r,info=transition(self.s,int(action),self.trace[self.t]);info['mask']=MASK[self.s].copy()
        return np.array(self.s),r,False,self.t>=HORIZON,info

def features(s):
    s=np.asarray(s);return np.concatenate((s[...,:2]/12.,np.eye(3)[s[...,2].astype(int)]),axis=-1).astype(np.float32)
FEATURES=features(STATES).reshape(13,13,3,5)
def greedy(q,s):return int(np.argmax(np.where(MASK[s],q,-np.inf)))
def heuristic(s,name):
    c,a,j=map(int,s)
    if j==0:return 2
    mask=MASK[s];L=np.array([c+SERVICE[0,j],a+SERVICE[1,j]])
    if name=='Shortest time':return int(np.argmin(np.where(mask[:2],L,np.inf))) if mask[:2].any() else 2
    return greedy(np.r_[2-.2*L-np.array(COST),-2.],s)
class Network(nn.Sequential):
    def __init__(self):super().__init__(nn.Linear(5,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,3))
class Replay:
    def __init__(self,cap=20000):
        self.s=np.empty((cap,3),np.int64);self.ns=np.empty_like(self.s);self.a=np.empty(cap,np.int64);self.r=np.empty(cap,np.float32);self.cap=cap;self.n=self.i=0
    def add(self,s,a,r,ns):
        self.s[self.i],self.a[self.i],self.r[self.i],self.ns[self.i]=s,a,r,ns;self.i=(self.i+1)%self.cap;self.n=min(self.cap,self.n+1)
    def sample(self,rng):
        i=rng.choice(self.n,64,replace=False);return self.s[i],self.a[i],self.r[i],self.ns[i]
def ddqn_update(net,target,opt,replay,rng):
    s,a,r,ns=replay.sample(rng);x=torch.from_numpy(FEATURES[tuple(s.T)]);nx=torch.from_numpy(FEATURES[tuple(ns.T)])
    pred=net(x).gather(1,torch.from_numpy(a[:,None])).squeeze(1)
    with torch.no_grad():
        chosen=net(nx).masked_fill(~torch.from_numpy(MASK[tuple(ns.T)]),-torch.inf).argmax(1,keepdim=True)
        y=torch.from_numpy(r)+GAMMA*target(nx).gather(1,chosen).squeeze(1)
    loss=F.smooth_l1_loss(pred,y);opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),10.);opt.step();return float(loss.item())
def policy_table(model):
    """Compile frozen policy on all possible states; evaluation has no exploration."""
    if isinstance(model,np.ndarray):values=model
    else:
        with torch.no_grad():values=model(torch.from_numpy(FEATURES.reshape(-1,5))).numpy().reshape(13,13,3,3)
    return np.argmax(np.where(MASK,values,-np.inf),axis=-1)
def evaluate(policy,scenario,seeds,record=False):
    p,small=SCENARIOS[scenario];out=[];detail=[]
    if isinstance(policy,str):policy=np.array([heuristic(tuple(s),policy) for s in STATES]).reshape(13,13,3)
    for seed in seeds:
        trace=arrivals(seed,p,small);s=(0,0,int(trace[0]));reward=0.;lat=[];rej=busy_c=busy_a=cost=n=0
        for t in range(HORIZON):
            a=int(policy[s]);ns,r,i=transition(s,a,trace[t+1]);reward+=r;n+=int(s[2]!=0);rej+=i['rejected'];busy_c+=i['busy_cpu'];busy_a+=i['busy_acc'];cost+=i['cost']
            if i['latency']:lat.append(i['latency'])
            if record:detail.append(dict(slot=t,seed=seed,cpu=s[0],accelerator=s[1],job=s[2],action=a,reward=r,cumulative_reward=reward,latency=i['latency'],next_cpu=ns[0],next_accelerator=ns[1]))
            s=ns
        out.append(dict(trace_seed=seed,scenario=scenario,arrivals=n,accepted=len(lat),reward=reward/n,mean_latency=float(np.mean(lat)) if lat else float('nan'),p95_latency=float(np.percentile(lat,95)) if lat else float('nan'),rejection=rej/n,cpu_util=busy_c/HORIZON,acc_util=busy_a/HORIZON,cost_per_arrival=cost/n))
    return out,detail
def write_csv(path,rows):
    if not rows:return
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def train_one(task):
    method,seed,steps,out,testing=task;out=Path(out);torch.set_num_threads(1);random.seed(seed);torch.manual_seed(seed);rng=np.random.default_rng(seed);env=QueueEnv();s=tuple(env.reset(seed=seed)[0]);start=time.perf_counter();losses=[];val=[]
    if method=='Q-learning':model=np.zeros((13,13,3,3),np.float32)
    else:
        model=Network();target=Network();target.load_state_dict(model.state_dict());opt=torch.optim.Adam(model.parameters(),lr=.001);replay=Replay()
    def checkpoint(t):
        rows,_=evaluate(policy_table(model),'normal',VAL_SEEDS)
        val.append(dict(method=method,seed=seed,step=t,reward=float(np.mean([v['reward'] for v in rows])),mean_loss=float(np.mean(losses)) if losses else '',training_seconds=time.perf_counter()-start));losses.clear()
    checkpoint(0)
    for t in range(1,steps+1):
        eps=1-.95*min(t/80000,1)
        if rng.random()<eps:a=int(rng.choice(VALID[s]))
        elif method=='Q-learning':a=greedy(model[s],s)
        else:
            with torch.no_grad():a=greedy(model(torch.from_numpy(FEATURES[s])).numpy(),s)
        ns,r,_,truncated,_=env.step(a);ns=tuple(ns)
        if method=='Q-learning':
            error=r+GAMMA*float(np.max(model[ns][MASK[ns]]))-model[s+(a,)];model[s+(a,)]+=.1*error;losses.append(abs(float(error)))
        else:
            replay.add(s,a,r,ns)
            if t>=1000 and t%4==0:losses.append(ddqn_update(model,target,opt,replay,rng))
            if t%1000==0:target.load_state_dict(model.state_dict())
        # Continuing-task bootstrap uses the pre-reset state at time limits.
        s=tuple(env.reset()[0]) if truncated else ns
        if t%10000==0 or t==steps:checkpoint(t)
    table=policy_table(model);prefix=f'{slug(method)}_{seed}'
    np.save(out/f'{prefix}_policy.npy',table)
    if method=='Q-learning':np.save(out/f'{prefix}_qtable.npy',model)
    else:torch.save(model.state_dict(),out/f'{prefix}_model.pt')
    write_csv(out/f'{prefix}_validation.csv',val);results=[]
    if testing:
        for scenario in SCENARIOS:
            rows,_=evaluate(table,scenario,TEST_SEEDS);results.extend([dict(method=method,train_seed=seed,**r) for r in rows])
        write_csv(out/f'{prefix}_test.csv',results)
    print(method,seed,'steps',steps,'seconds',round(time.perf_counter()-start,1),'validation',round(val[-1]['reward'],4),flush=True)
    return val,results
def self_test():
    assert transition((0,0,1),0,0)[0]==(1,0,0)
    assert transition((12,12,2),2,1)[1]==-2
    assert MASK[11,11,1].tolist()==[False,False,True]
    assert MASK[0,0,0].tolist()==[False,False,True]
    assert abs(transition((2,0,1),0,0)[1]-1.1)<1e-7
    assert features(np.array([[12,0,2]])).tolist()==[[1.,0.,0.,0.,1.]]
    assert policy_table(np.zeros((13,13,3,3))).shape==(13,13,3)
    assert all(MASK[s][a] for s,a in zip(map(tuple,STATES),policy_table(Network()).flatten()))
    print('PASS: FIFO, capacity, rejection, no-op, reward, features, masked policy',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=100000);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',default=str(ROOT/'results'));p.add_argument('--self-test',action='store_true');p.add_argument('--pilot-only',action='store_true');p.add_argument('--skip-pilot',action='store_true');args=p.parse_args()
    torch.set_num_threads(1);self_test()
    if args.self_test:return
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if not args.skip_pilot:
        tasks=[(m,10,10000,out,False) for m in METHODS]
        with ProcessPoolExecutor(max_workers=min(args.workers,2)) as ex:list(ex.map(train_one,tasks))
    if args.pilot_only:return
    tasks=[(m,s,args.steps,out,True) for s in TRAIN_SEEDS for m in METHODS]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:res=list(ex.map(train_one,tasks))
    val=[x for v,r in res for x in v];rows=[x for v,r in res for x in r]
    for m in BASELINES:
        for scenario in SCENARIOS:
            rr,_=evaluate(m,scenario,TEST_SEEDS);rows.extend([dict(method=m,train_seed=-1,**x) for x in rr])
    write_csv(out/'validation.csv',val);write_csv(out/'heldout_test.csv',rows)
    demo=[]
    for m in BASELINES+METHODS:
        policy=m if m in BASELINES else np.load(out/f'{slug(m)}_11_policy.npy')
        _,d=evaluate(policy,'high_load',[3000],True);demo.extend([dict(method=m,**x) for x in d])
    write_csv(out/'demo_trace.csv',demo)
    (out/'configuration.json').write_text(json.dumps(dict(steps=args.steps,train_seeds=TRAIN_SEEDS,validation_seeds=VAL_SEEDS,test_seeds=TEST_SEEDS,scenarios=SCENARIOS,horizon=HORIZON,gamma=GAMMA,epsilon_decay=80000,tabular_lr=.1,ddqn_lr=.001,replay=20000,batch=64,warmup=1000,target_sync=1000,train_every=4,pilot_seed=10,pilot_steps=10000,python=__import__('sys').version,torch=torch.__version__,numpy=np.__version__,native_gym=gym is not None),indent=2))
if __name__=='__main__':main()
