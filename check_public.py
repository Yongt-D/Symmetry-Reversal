# the clean second program on the public sets that are believed to be right, with a look at the scores below one pixel: check_public.py OUT.jsonl SET...
import sys,os,json,time,numpy as np,torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from reversal_audit import audit,KINDS,COLS
torch.cuda.set_per_process_memory_fraction(min(1.,float(os.environ.get("GB","3"))*2**30/torch.cuda.get_device_properties(0).total_memory)); torch.set_num_threads(2)
sys.path.insert(0,os.environ.get("AUDIT_TOOLS_DIR",os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","experiments","training","t2"))); out,sets=sys.argv[1],sys.argv[2:]; sys.argv=["fin2.py","x","n","audit_x"]; import fin2 as M; os.chdir(os.environ.get("AUDIT_DATA_DIR","./data"))
def sub(t):                                                             # total score at whole pixels around the published place, peak of a parabola through three points, centre of the scores d pixels away on both sides
    v=torch.stack([torch.stack([torch.tensor([float(x),float(y),0,0,0,0]) for x in range(-7,8)]) for y in range(-7,8)]).view(-1,6).to(t.c); s=t.total(v).view(15,15).cpu().numpy(); s=s-s[7,7]; a=lambda m,o,p:(p-m)/(2*(2*o-m-p)) if 2*o-m-p>0 else float("nan")
    iy,ix=np.unravel_index(s[3:12,3:12].argmax(),(9,9)); iy+=3; ix+=3; peak=[ix-7+a(s[iy,ix-1],s[iy,ix],s[iy,ix+1]),iy-7+a(s[iy-1,ix],s[iy,ix],s[iy+1,ix])]; far={}
    f=lambda p,ax:np.interp(p,np.arange(-7,8),s[7] if ax==0 else s[:,7])
    for d in (1,2,3,4,5):                                              # place c with s(c+d)=s(c-d) along each axis
        c=np.linspace(-2,2,401); far[d]=[float(c[np.argmin(np.abs(f(c+d,ax)-f(c-d,ax)))]) for ax in (0,1)]
    u=t.centre(["shift"],torch.zeros(6,device=t.c.device)); return dict(peak=[float(q) for q in peak],far=far,centre=u[:2].tolist(),pcentre=t.test(u)[0])
for s in sets:
    Z=M.load_pack("other/cells.npz" if s=="cells" else f"hand/{s}.npz"); X=M.images(Z,"train"); h=X.shape[1]; Y=np.unpackbits(Z["train_y_n"],axis=-1)[...,:h].astype(np.uint8); nm=[str(q) for q in Z["train_name"]]; img=np.array([q.rsplit("_",1)[0] for q in nm]) if s!="cells" else np.arange(len(nm)); i=np.flatnonzero(Y.mean((1,2))>.005)
    if len(i)>1200: i=np.sort(np.random.default_rng(0).permutation(i)[:1200])
    I=np.stack([np.asarray(X[k]) for k in i]); ch=os.environ.get("CH","")                       # CH: what the judge may see of the colors: gray (mean of the channels) or one channel r, g, b
    if ch: I=np.repeat((I.mean(-1,keepdims=True) if ch=="gray" else I[...,"rgb".index(ch)][...,None]).round().astype(np.uint8),3,3)
    pos=np.load(f"hand/{s}_pos.npz")["pos"][i].astype(float) if s!="cells" else None; S={}; t0=time.time()
    r=audit(I,Y[i],position=pos,block=img[i],window=24,steps=int(os.environ.get("STEPS","600")),batch=24,rounds=1,regions=False,eps=.2,log=lambda *_:None,watch=lambda rd,g,t:S.update(sub(t))); q=list(r["rounds"][0].values())[0]
    d=dict(set=s,ch=ch,crops=len(i),blocks=q["blocks"],p=q["p_before"],found=q["found"],error=q["error"],secs=round(time.time()-t0,1),**S); open(out,"a").write(json.dumps(d)+"\n"); m=lambda v:"("+",".join(f"{-e+0:+.2f}" for e in v)+")"
    print(f"PUBLIC {s} {ch}: {d['blocks']} images, p {d['p']:.3f}, move to take the error back {m(q['error'][:2])} found {q['found']} | peak of the parabola {m([-e for e in S['peak']])} | centre of symmetry {m(S['centre'])} p {S['pcentre']:.3f} | centre at 1..5 px "+" ".join(m([-e for e in v]) for v in S["far"].values())+f" [{d['secs']} s]",flush=True)
print("PUBLIC_DONE")
