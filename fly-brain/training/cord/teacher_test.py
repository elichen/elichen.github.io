"""How well does a teacher of the walk hold up? Tidy starts, rough starts (as in training), shoves; the command changes twice in each run.
    python teacher_test.py <walk.npz | policy> <pull> <ahead ms> <runs>"""
import sys
import numpy as np, mujoco
from env import Legs; from teacher import load_model,DT,MUSCLE; from recorded import Steps,Walk
which,pull,ahead,n=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); f=Legs(load_model()); S=None if which=='policy' else Steps(which); import env
for name,rough,push in (('tidy',0,0),('shoves 3',0,3)) if len(sys.argv)<6 else (('rough',1,0),):
    ups,sp,tr,end=[],[],[],[]; by=n_=0; rate=[]; swing=[]
    for seed in range(n):
        rng=np.random.default_rng(seed); f.reset(.05,rng); f.touch=0
        if rough:
            q,ax,t=f.d.qpos,rng.normal(size=3)*[1,1,0],rng.uniform(0,.6); q[f.jq]+=rng.normal(0,.3,len(f.jq))*np.array(['T1' in x or 'T2' in x or 'T3' in x for x in f.meta['joints']]); q[f.f+2]+=rng.uniform(0,.05); q[f.f+3:f.f+7]=np.r_[np.cos(t/2),np.sin(t/2)*ax/np.linalg.norm(ax)]; f.d.qvel[:3]=rng.normal(0,2,3); mujoco.mj_forward(f.m,f.d)
        mu=None; f.recorded,f.walks=None if S is None else Walk(S,ahead/1000,pull),0
        up=1; es=[];
        for c in range(3):
            v=rng.uniform(.7,3); w=0 if c==0 else rng.uniform(-1,1)*min(4,2*v); f.speed,f.yaw=v,w; X=[]; G=[]
            for k in range(400):
                if push and rng.random()<1/150: f.d.qvel[:3]+=rng.normal(0,push,3)*[1,1,.3]
                u=f.advice(); mu=u if mu is None else MUSCLE*mu+(1-MUSCLE)*u; f.act(mu); by+=f.walks>0; n_+=1; X.append((*f.d.qpos[f.f:f.f+2],f.heading())); G.append(f.d.site_xpos[f.feet,:2].copy())
                if c or k>150: up=min(up,f.up())
            G=np.linalg.norm(np.diff(np.array(G)[100:],axis=0),axis=2)/DT; G=np.apply_along_axis(lambda a: np.convolve(a,np.ones(5)/5,'valid'),0,G)>2.5
            if S is not None: per,share=S.at(v,w)[:2]; rate.append((G[1:]&~G[:-1]).sum()/6/(len(G)*DT)*per); swing.append(G.mean()/share)
            X=np.array(X)[100:]; g=np.linalg.norm(np.diff(X[::20,:2],axis=0),axis=1).sum()/(14*20*DT); h=np.unwrap(X[:,2]); sp.append(g-v); tr.append((h[-1]-h[0])/(len(X)*DT)-w)
        ups.append(up); end.append(f.up())
    print(f'{which[-14:]} pull {pull} ahead {ahead} level {env.LEVEL} keep {env.KEEP} steady {env.STEADY} {name}: recorded step {by/n_:.2f} of the time; upright at the end {np.mean(np.array(end)>.9):.2f}, least upright median {np.median(ups):.2f} worst {min(ups):.2f}; speed off {np.mean(sp):+.2f} +- {np.std(sp):.2f} cm/s, turn off {np.std(tr):.2f} rad/s; steps x{np.mean(rate or [0]):.2f}, swing x{np.mean(swing or [0]):.2f} of the recorded',flush=True)
