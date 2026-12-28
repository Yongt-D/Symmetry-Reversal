# the clean second program on the 23 slides: usage check_slides.py OUT.json
import sys,os,json,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from reversal_audit import audit,bends,columns; from textbook import textbook; TB={}; BE=os.environ.get("BENDS")=="1"
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(min(1.,float(os.environ.get("GB","3"))*2**30/torch.cuda.get_device_properties(0).total_memory))
torch.set_num_threads(int(os.environ.get("TH","2")))
DATA=os.environ.get("AUDIT_DATA_DIR","./data"); RUNS=os.environ.get("AUDIT_RUNS_DIR","./runs")
K=os.path.join(DATA,"other/"); z=np.load(K+"xena.npz"); nm=[str(q) for q in z["train_name"]]; print({k:z[k].shape for k in z.files if z[k].ndim}); X=np.load(K+str(z["train_file"])) if "train_file" in z.files else z["train_x"]; H=X.shape[1]; Y=np.unpackbits(z["train_y_N"],axis=-1)[...,:H]
g=np.array([q.split("/")[0] for q in nm]); S=sorted(set(g)); J={a:np.load(os.path.join(RUNS,"xen_judge",f"{a}.npz"))["pos"] for a in S}; idx=[int(q.split("_")[-1]) for q in nm]; pos=np.stack([J[a][i][:2] for a,i in zip(g,idx)]).astype(float); blk=[q.rsplit("_",1)[0] for q in nm]
t=time.time(); r=audit(X,Y,group=g,position=pos,block=blk,window=32,steps=int(os.environ.get("STEPS","600")),batch=16,rounds=int(os.environ.get("ROUNDS","2")),regions=os.environ.get("REG")=="1",watch=(lambda rd,g,t:TB.update({g:textbook(t)}) if rd==0 else None) if not BE else None,further=bends if BE else None,both=os.environ.get("BOTH")=="1"); print("AUDIT TIME",round(time.time()-t),"s, peak",round(torch.cuda.max_memory_allocated()/2**30,1) if torch.cuda.is_available() else 0,"GB")
json.dump(r["rounds"]+[TB],open(sys.argv[1],"w"),default=float); np.savez(sys.argv[1][:-5]+"_map.npz",a=r["map"][0],b=r["map"][1],name=np.array(nm))
pc=np.stack([np.load(os.path.join(RUNS,"xen_judge",f"{a}.npz"))["piece"][i] for a,i in zip(g,idx)]).astype(float); b=r["map"][1]; q=lambda e:f"median {np.median(e):.2f}, 90 % {np.percentile(e,90):.2f}, >3 px {100*np.mean(e>3):.1f} %"
print("distance to the independent network: published",q(np.hypot(*pc.T)),"| after the audit",q(np.hypot(*(pc+b).T)))
O=json.load(open(os.path.join(RUNS,"thick",os.environ.get("OLD","ex5/sl_cl.json")))); D=[]; same=only1=only2=0; I={"shift":[0,1],"turn":[2],"scale":[3],"shear1":[4],"shear2":[5]}
for a in S:
    n1=r["rounds"][0][a]; o=O[a]; t1=-np.array(n1["error"]); t2=np.array(o["theta"]); f2=[k.replace(" ","") for k in o["active"]]
    for k in [k for k in n1["found"] if k.startswith("bend")]: j=6+2*("bend11","bend12","bend22").index(k); print("BEND",a,k,"size to be applied to the label",(-np.array(n1["error"])[j:j+2]).round(1).tolist())
    for k in I:
        x,y=k in n1["found"],k in f2; same+=x and y; only1+=x and not y; only2+=y and not x
        if x and y: D.append(np.hypot(*(t1[I[k]]-t2[I[k]])) if len(I[k])==2 else abs(t1[I[k]][0]-t2[I[k]][0]))
        elif x or y: print("only in the",("new" if x else "first"),"program:",a,k,np.round((t1 if x else t2)[I[k]],1).tolist())
print(f"errors found by both programs {same}, only by the new one {only1}, only by the first {only2}; sizes differ by {np.median(D):.2f} px in the median, 90 % {np.percentile(D,90):.2f}, largest {max(D):.2f}")
if "regions" in r["rounds"][0][S[0]]: print("regions: certified", sum(1 for a in S for k in I if r["rounds"][0][a]["regions"] and k in r["rounds"][0][a]["found"] and (min(r["rounds"][0][a]["regions"][k]["ends"])<abs(np.array(r["rounds"][0][a]["error"])[I[k]]).max())), "(rough count)")
