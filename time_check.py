# how long the parts of the audit take on a free GPU: time_check.py OUT.json    (600 images of nuclei with 224 x 224 pixels, 600 images of Las Vegas with 512 x 512; five known errors; then three slides with both kinds of regions)
import sys,os,json,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from reversal_audit import audit; import reversal_audit; A=__import__("importlib").import_module("reversal_audit.audit"); E=__import__("importlib").import_module("reversal_audit.exchange")
sys.path.insert(0,os.environ.get("AUDIT_TOOLS_DIR",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","experiments","training","t2"))); out=sys.argv[1]; sys.argv=["fin2.py","x","n","audit_x"]; import fin2 as M; os.chdir(os.environ.get("AUDIT_DATA_DIR","./data")); T={}; S={}
def timed(cls,name,key):
    f=getattr(cls,name)
    def g(*a,**k): torch.cuda.synchronize(); t=time.time(); r=f(*a,**k); torch.cuda.synchronize(); S[key]=S.get(key,0)+time.time()-t; return r
    setattr(cls,name,g)
timed(A.Tables,"find","find"); timed(A.Tables,"regions","regions by reversal"); timed(E.Exchange,"certificate","regions by exchange")
torch.cuda.set_per_process_memory_fraction(.95)
def run(nm,**k): S.clear(); torch.cuda.reset_peak_memory_stats(); t=time.time(); r=audit(log=lambda *a:None,**k); torch.cuda.synchronize(); T[nm]=dict(total=round(time.time()-t,1),rounds=len(r["rounds"]),**{q:round(v,1) for q,v in S.items()},peak=round(torch.cuda.max_memory_allocated()/2**30,1),found=[len(v["found"]) for v in r["rounds"][0].values()]); print("TIME",nm,T[nm],flush=True)
warm=True
for which,pub,lay,pieces,win,bs in (("cells","other/cells.npz","n",2,24,16),("vegas","vegas_b.npz+lab/vegas_bt.lab.npz","b",4,32,8)):
    Z=M.load_pack(pub); X0=M.images(Z,"train"); h=X0.shape[1]; Y0=np.unpackbits(Z["train_y_"+lay],axis=-1)[...,:h].astype(np.uint8); i=np.sort(np.random.default_rng(1).permutation(np.flatnonzero(Y0.mean((1,2))>.01))[:600]); X=np.stack([np.asarray(X0[k]) for k in i]); Y=np.roll(Y0[i],(3,-4),(1,2))
    if warm: audit(X[:64],Y[:64],pieces=pieces,window=win,steps=20,batch=bs,rounds=1,regions=False,log=lambda *a:None); warm=False
    run(f"{which} 600 images, one round without regions",images=X,masks=Y,pieces=pieces,window=win,steps=300,batch=bs,rounds=1,regions=False); run(f"{which} 600 images, complete",images=X,masks=Y,pieces=pieces,window=win,steps=300,batch=bs)
DATA=os.environ.get("AUDIT_DATA_DIR","./data"); RUNS=os.environ.get("AUDIT_RUNS_DIR","./runs")
K=os.path.join(DATA,"other/"); z=np.load(K+"xena.npz"); nm=[str(q) for q in z["train_name"]]; X=np.load(K+str(z["train_file"])) if "train_file" in z.files else z["train_x"]; H=X.shape[1]; Y=np.unpackbits(z["train_y_N"],axis=-1)[...,:H]; g=np.array([q.split("/")[0] for q in nm]); idx=np.array([int(q.split("_")[-1]) for q in nm]); blk=np.array([q.rsplit("_",1)[0] for q in nm]); pos=np.zeros((len(g),2))
for a in set(g): q=g==a; pos[q]=np.load(os.path.join(RUNS,"xen_judge",f"{a}.npz"))["pos"][idx[q]][:,:2]
run("23 slides, two rounds without regions",images=X,masks=Y,group=g,position=pos,block=blk,window=32,steps=600,batch=16,rounds=2,regions=False)
run("23 slides, both tests in the search",images=X,masks=Y,group=g,position=pos,block=blk,window=32,steps=600,batch=16,rounds=2,regions=False,both=True)
q=np.isin(g,sorted(set(g))[:3]); run("three slides with both regions",images=X[q],masks=Y[q],group=g[q],position=pos[q],block=blk[q],window=32,steps=600,batch=16,rounds=1)
json.dump(T,open(out,"w")); print("TIME_DONE")
