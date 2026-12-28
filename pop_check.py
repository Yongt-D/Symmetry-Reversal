# Why does the joint region hold the truth in only 90 % of the mixtures with 300 images of Las Vegas?  All of them draw from the same 766 images.  A random reversal of whole images changes the sign of the shift statistics only;
# turns, scales and shears of the labels are the same before and after it, so what the 766 images have of these by chance is in every mixture.   pop_check.py cells|vegas OUT.json    env N (images, default all), REPS, GB
import sys,os,json,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from reversal_audit import audit,COLS,KINDS
torch.cuda.set_per_process_memory_fraction(min(1.,float(os.environ.get("GB","6"))*2**30/torch.cuda.get_device_properties(0).total_memory)); sys.path.insert(0,os.environ.get("AUDIT_TOOLS_DIR",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","experiments","training","t2"))); which,out=sys.argv[1:3]; sys.argv=["fin2.py","x","n","audit_x"]; import fin2 as M; os.chdir(os.environ.get("AUDIT_DATA_DIR","./data"))
pub,lay,pieces,win=dict(cells=("other/cells.npz","n",2,24),vegas=("vegas_b.npz+lab/vegas_bt.lab.npz","b",4,32))[which]; Z=M.load_pack(pub); X0=M.images(Z,"train"); h=X0.shape[1]; Y0=np.unpackbits(Z["train_y_"+lay],axis=-1)[...,:h].astype(np.uint8); pool=np.flatnonzero(Y0.mean((1,2))>.01); R=[]; print("pool",len(pool))
def look(rd,g,t):
    z=torch.zeros(1,t.width,device=t.c.device); d={k:t.normed(z,t.step[k])[:,0].sum(0) for k in t.kinds}; T.update(z={k:float(v[v.abs().argmax()]) for k,v in d.items()},p=t.test(z[0])[2],pall=t.test(z[0])[0],best=t.best(t.kinds,z[0]).tolist(),blocks=t.blocks)
for c in range(int(os.environ.get("REPS","4"))):
    r=np.random.default_rng([5,c]); n=int(os.environ.get("N",len(pool))); i=np.sort(r.permutation(pool)[:n]); X=np.stack([np.asarray(X0[k]) for k in i]); Y=Y0[i].copy(); q=r.random(len(X))<.5; X[q]=X[q][:,::-1,::-1].copy(); Y[q]=Y[q][:,::-1,::-1].copy(); T={}
    audit(X,Y,pieces=pieces,window=win,steps=300,batch=8 if which=="vegas" else 16,rounds=1,regions=False,seed=c,watch=look,log=lambda *a:None,tables=os.environ.get("TAB","cuda")); R.append(dict(n=n,**T)); print("POP",which,n,"rep",c,"p all",round(T["pall"],3),"| z",{k:round(v,2) for k,v in T["z"].items()},"| p",{k:round(v,3) for k,v in T["p"].items()},"| best sizes",np.round(T["best"],2).tolist(),flush=True)
json.dump(R,open(out,"w")); print("POP_DONE")
