# exchange test of the clean program on the 23 slides, against the first program: usage check_exchange.py OUT.json [FIRST.json ...]
import sys,os,json,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from reversal_audit import audit,Exchange,TREND
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(min(1.,float(os.environ.get("GB","3"))*2**30/torch.cuda.get_device_properties(0).total_memory))
torch.set_num_threads(int(os.environ.get("TH","2")))
DATA=os.environ.get("AUDIT_DATA_DIR","./data"); RUNS=os.environ.get("AUDIT_RUNS_DIR","./runs")
K=os.path.join(DATA,"other/"); z=np.load(K+"xena.npz"); nm=[str(q) for q in z["train_name"]]; X=np.load(K+str(z["train_file"])) if "train_file" in z.files else z["train_x"]; H=X.shape[1]; Y=np.unpackbits(z["train_y_N"],axis=-1)[...,:H]
g=np.array([q.split("/")[0] for q in nm]); S=sorted(set(g)); J={a:np.load(os.path.join(RUNS,"xen_judge",f"{a}.npz"))["pos"] for a in S}; idx=[int(q.split("_")[-1]) for q in nm]; pos=np.stack([J[a][i][:2] for a,i in zip(g,idx)]).astype(float); blk=[q.rsplit("_",1)[0] for q in nm]; R={}
def see(rd,a,t):
    t0=time.time(); th,f,p0,p1=t.find(); c=Exchange(t.c,t.phi[:,:,3],t.block.cpu().numpy()).certificate(th); c["found"]=f; R[a]=c; print(a,"p for none",round(c["p_none"],3),{k:[round(c["sizes"][k],1)]+([round(v,1) for v in c["regions"][k]] if c["regions"] else []) for k in TREND},"certified",c["certified"],f"[{time.time()-t0:.0f} s]",flush=True)
audit(X,Y,group=g,position=pos,block=blk,window=32,steps=600,batch=16,rounds=1,regions=False,watch=see,log=lambda *a:None); json.dump(R,open(sys.argv[1],"w"))
O={}; [O.update(json.load(open(f))) for f in sys.argv[2:]]; I=dict(zip(TREND,("turn","scale","shear 1","shear 2"))); D=[]; both=a1=a2=0; E=[]
for a in S:
    if a not in O: continue
    for i,k in enumerate(TREND):
        x,y=R[a]["sizes"][k],-O[a]["best"][i]; D.append(abs(x-y)); p,q=k in R[a]["certified"],O[a]["regions"][I[k]]["certified"]; both+=p and q; a1+=p and not q; a2+=q and not p
        r=O[a]["regions"][I[k]]; lo,hi=-(r["at"]+r["up"]),-(r["at"]-r["down"]); E+=[abs(R[a]["regions"][k][0]-lo),abs(R[a]["regions"][k][1]-hi)]
if D: print(f"EXCHANGE two programs: sizes differ by {np.median(D):.2f} (90 % {np.percentile(D,90):.2f}), ends of the regions by {np.median(E):.2f} ({np.percentile(E,90):.2f}) | certified by both {both}, only by the clean one {a1}, only by the first {a2}")
