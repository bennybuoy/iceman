#!/usr/bin/env python3
"""Executable witnesses for ICEMAN v0.1.0. Run here with ./verify_proofs.py."""
import os
import sys

ENV = dict(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
os.environ.update(ENV)
sys.dont_write_bytecode = True
sys.modules["scipy"] = None

import csv
import ctypes as ct
import hashlib
import itertools
import json
import math
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ARCHIVE = os.environ.get("ICEMAN_PROOF_ARCHIVE")
BASE = Path(ARCHIVE).resolve() if ARCHIVE else REPO
W17 = BASE / "wave17_v4"
B2 = W17 / "lane_b2_tmt_unmix"
TMT = B2 / "iceman_tmt_raw_v4.h"
EPS = np.finfo(float).eps
checks, witnesses, files = {}, {}, {}
rng = np.random.default_rng(180041)
D = ct.c_double
I = ct.c_int
P = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
IP = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def check(name, condition, category="numerical_lemma", **metrics):
    if name in checks:
        raise ValueError(name)
    checks[name] = dict(pass_test=bool(condition), category=category, **metrics)


def same(name, actual, expected, ulps=128, category="numerical_lemma"):
    """Mixed tolerance in units of eps * max(1, |reference|), not a ULP distance."""
    x, y = np.asarray(actual, float), np.asarray(expected, float)
    if x.shape != y.shape or not x.size:
        raise ValueError((name, x.shape, y.shape))
    error = abs(x-y)
    scaled = float(np.max(error / np.maximum(1., abs(y))))
    check(name, scaled <= ulps*EPS, category=category, max_abs=float(error.max()),
          max_scaled_eps=scaled/EPS, budget_eps=ulps, entries=x.size)


def record(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    files[str(path.relative_to(BASE))] = h.hexdigest()
    return path


def rows(path, delim="\t"):
    with record(path).open() as f:
        return list(csv.DictReader(f, delimiter=delim))


BRIDGE = r"""
#include "iceman_ortho_norm_v4.h"
#include "iceman_unified_v4.h"
#include "iceman_aft_v4.h"
#ifdef ARCHIVE_CHECKS
#include "iceman_tmt_raw_v4.h"
#endif

double mode(int n, double *z, double *se) {
    double buf[n];
    return ortho_mode(n,z,se,buf);
}
int white(double *z, double *sig, double tau, double *out) {
    int off[]={0,3,5,9}, pl[]={0,1,2,0,2,2,1,0,1};
    c1_design d={9,3,3,2,1,off,pl,z,z};
    c1_white w={0};
    int rc=c1_white_init(&w,d,sig,tau);
    if(rc) return rc;
    for(int i=0;i<9;i++){
        double x[9]={0},work[9];
        x[i]=1;
        for(int u=0;u<2;u++){
            c1_apply(w,x,u,work);
            for(int j=0;j<9;j++) out[81*u+9*j+i]=x[j];
        }
    }
    free(w.u);
    return 0;
}
int align(int n, double *b, double *cov, double *out, double *t, double *v){
    c1_alignment m;
    double L=1, stats[4*n], va=0;
    int rc=c1_debias(n,1,1,1,&L,b,cov,NULL,50,1,&m,&va,t,v,stats);
    out[0]=m.alpha[0]; out[1]=m.omega; out[2]=va; out[3]=m.modal;
    out[4]=m.T2; out[5]=m.step;
    return rc;
}
double gate(double modal, double T2){return c1_gate(1,modal,T2);}
void moment(double a, double b, double pi, double tau, double *out){
    ice_cs_moment m=ice_cs_thinned(ice_cs_integrate(a,b,pi),tau);
    out[0]=m.score; out[1]=m.info; out[2]=m.curvature; out[3]=m.miss;
}
double thin(int G,int n,double *y){
    ice_cs_dpc d[n]; double tau[G];
    for(int i=0;i<n;i++) d[i]=(ice_cs_dpc){0,0,1};
    ice_cs_input in={.G=G,.N=n,.y=y,.dpc=d};
    ice_cs_thin(&in,tau);
    return tau[0];
}
int floor_test(double tau,double *out){
    double y[]={1,2,NAN,3,4,NAN},q[6],z[6*ICE_CS_K]={0},var=1,u[2]={0};
    size_t count=2;
    ice_cs_dpc d[6];
    for(int i=0;i<6;i++){
        q[i]=1; z[i*ICE_CS_K]=i%2?1:-1;
        d[i]=(ice_cs_dpc){3,1,1};
    }
    ice_cs_input in={.G=1,.N=6,.P=1,.y=y,.var=&var,.dpc=d,.peptides=&count,.var_stride=1};
    ice_cs_row row={0};
    ice_cs_meta m={.k=1};
    int linear;
    if(!ice_cs_wls(&in,0,q,z,1,u,&linear,1,row.measured))return -1;
    double zero[2]={0};
    ice_cs_table tab={.b=NAN,.retention=&tau};
    if(!ice_cs_step(&in,0,q,z,1,zero,NULL,&row,100,1,NULL,&tab))return -2;
    out[0]=row.se*row.se;out[1]=row.measured[0];
    return ice_cs_adjust(&in,&row,&m,ice_cs_strict,0,out+2);
}
double measured(double *packed,double *a,double *v,double *g,double w){
    ice_cs_row r={0};
    memcpy(r.measured,packed,6*sizeof(double)); memcpy(r.gamma,g,2*sizeof(double));
    return ice_cs_measured_var(&r,2,a,v,w);
}
int aft(int n,int p,int fam,double *y,double *t,double *e,double *x,double *c,double *out){
    af_result z={0}; af_info info={0};
    int rc=ice_aft_v4(1,n,p,fam,y,t,e,x,(af_curve*)c,&z,&info);
    if(rc)return rc;
    double v[]={z.beta,z.se,z.lrt,z.root,z.d_eff-p,z.F,z.p,z.d_obs,z.refined,
                z.integral_diff,z.checks,info.df,z.weight,z.information};
    memcpy(out,v,sizeof v);
    return (int)z.status;
}
double integral(int family,int event,int n,double *v,double *g,double *h){
    af_curve c={v[0],v[1],v[2]};
    return exp(af_missing(c,v[3],v[4],v[5],1/v[6],log(v[6]),event,
                          family,v[7],0,g,h,n));
}
void table(int n,double *x,double *w){
    af_grid a=af_mesh(n,0,0,0,0,0);
    memcpy(x,a.x,n*sizeof(double));memcpy(w,a.w,n*sizeof(double));
}
#ifdef ARCHIVE_CHECKS
int partition(double *out){
    b2_scan s[]={{1,1,0,0,0,500,1,1,0},{2,2,1,2,1,500,1,1,500},{3,1,0,0,2,500,1,1,0}};
    int64_t off[]={0,3,3,6}; int l[3],r[3];
    double mz[]={499.4,499.8,500,499.4,499.8,500};
    float intensity[]={1,2,7,1,2,7};
    b2_csr a={3,s,off,mz,intensity,l,r};b2_part part;
    if(b2_index(&a)) return -1;
    int rc=b2_partition(&a,1,(b2_id){500,1,2,0,2},NULL,0,10,.4,&part,NULL,0);
    out[0]=part.total;out[1]=part.target;out[2]=part.unknown;out[3]=part.sq;out[4]=part.h;
    return rc;
}
int unmix(double *y,double un,double h,double *omega,double *out,double *W){
    return b2_unmix(2,y,1-un,0,NULL,NULL,NULL,un,h,omega,1000,1,out,W);
}
#endif
"""


def build(tmp):
    global lib, iceman, engine
    check("6.source_boundary", not (REPO/"native"/TMT.name).exists(), category="package_runtime")
    if ARCHIVE:
        record(TMT)
        if files[str(TMT.relative_to(BASE))] != "a4db5924dd815312ace6078b840ec8c10efea80194ed5904fdcea85c5aa2b1a4":
            raise RuntimeError("Wave 17 B2 header differs")
    bridge = tmp/"witness.c"
    bridge.write_text(BRIDGE)
    native = REPO/"native"
    flags = ["cc", "-std=c99", "-O0", "-fPIC", "-shared", "-fopenmp", "-ffp-contract=off",
             "-I"+str(native)]
    if ARCHIVE:
        flags.extend(["-DARCHIVE_CHECKS", "-I"+str(B2)])
    for target, sources in [("core", [native/"iceman_ice.c", native/"iceman_v4.c"]),
                            ("bridge", [bridge])]:
        subprocess.run(flags + sources + ["-o",tmp/(target+".so"),"-lm"],check=True,
                       env=dict(os.environ,TMPDIR=str(tmp)))
    os.environ["ICEMAN_ICE_LIB"] = str(tmp/"core.so")
    sys.path.insert(0,str(REPO))
    import iceman
    from iceman import _engine_v8 as engine
    check("1.engine_origin", Path(engine.__file__).resolve()==REPO/"iceman/_engine_v8.py"
          and Path(engine.LIB_PATH)==tmp/"core.so" and iceman.__version__=="0.1.0",
          category="package_runtime")
    lib = ct.CDLL(str(tmp/"bridge.so"))
    for name, ret, args in [
        ("mode",D,[I,P,P]),("ice_ortho_norm",I,[I,I,I,P,IP,P,P]),
        ("ortho_disp",I,[I,I,P,IP,P,P,P,P]),("white",I,[P,P,D,P]),
        ("align",I,[I,P,P,P,P,P]),("gate",D,[D,D]),("moment",None,[D,D,D,D,P]),
        ("thin",D,[I,I,P]),("floor_test",I,[D,P]),("measured",D,[P,P,P,P,D]),
        ("aft",I,[I,I,I,P,P,P,P,P,P]),("integral",D,[I,I,I,P,P,P]),
        ("table",None,[I,P,P]),("partition",I,[P]),("unmix",I,[P,D,D,P,P,P])]:
        if name in ("partition", "unmix") and not ARCHIVE:
            continue
        fn = getattr(lib,name)
        fn.restype, fn.argtypes = ret, args


def phi(x):
    return np.exp(-.5*x*x)/math.sqrt(2*math.pi)


def cdf(x):
    return .5*math.erfc(-x/math.sqrt(2))


def root(f, lo, hi):
    if not f(lo) <= 0 <= f(hi):
        raise ValueError("root not bracketed")
    for _ in range(80):
        m=(lo+hi)/2
        if f(m)<0:
            lo=m
        else:
            hi=m
    return (lo+hi)/2


def mirror(z,se):
    x=np.sort(z)
    while len(x)>3:
        h=(len(x)+1)//2
        j=np.argmin(x[h-1:]-x[:len(x)-h+1])
        x=x[j:j+h]
    if len(x)==3 and np.diff(x)[0]!=np.diff(x)[1]:
        j=np.argmin(np.diff(x))
        x=x[j:j+2]
    a=(x[-1]+x[0])/2
    width=np.ptp(x)
    b=np.maximum(width,1.35*se)
    trace=[a]
    for _ in range(15):
        d=z-a
        w=np.exp(-.5*(d/b)**2)/se**2
        h=w@(1-(d/b)**2)
        v=np.sum((w*d)**2)/max(1.e-30,h*h)
        a+=w@d/sum(w)
        trace.append(a)
    return a*max(0,a*a-v)/max(1.e-30,a*a+v),v,np.array(trace),width


def calibration():
    # Gaussian location functionals. Compute interval endpoints independently.
    p=.2
    def shifts(mu):
        mix=lambda f,x:(1-p)*f(x)+p*f(x-mu)
        F=lambda x:mix(cdf,x)
        f=lambda x:mix(phi,x)
        def hub(a):
            l,r=a-1.345,a+1.345
            return a*(cdf(r)-cdf(l))+phi(r)-phi(l)+1.345*(cdf(l)+cdf(r)-1)
        def centre(d):
            return root(lambda a:f(a-d)-f(a+d),0,mu)
        def mass(d):
            a=centre(d)
            return F(a+d)-F(a-d)
        d=root(lambda d:mass(d)-.5,.1,4)
        a=centre(d)
        med=root(lambda a:F(a)-.5,0,mu)
        h=root(lambda a:mix(hub,a),0,mu)
        same("1.1.roots."+str(mu),[F(med),mix(hub,h),mass(d),f(a-d)-f(a+d)],[.5,0,.5,0])
        x=np.linspace(-6,6,241)
        q=p*phi(x-mu)/f(x)
        actual=(mix(lambda t:(t*t-1)*phi(t),x)/f(x)-(mix(lambda t:t*phi(t),x)/f(x))**2)
        same("1.1.log_curvature."+str(mu),actual,-1+mu**2*q*(1-q))
        check("1.1.unique."+str(mu), max(actual)<=-1+mu**2/4+4*EPS and max(actual)<0)
        return np.array([p*mu,med,h,a])
    b=shifts(1.)
    check("1.1.strict_shift",np.all((0<b)&(b<1)))
    small=shifts(.001)
    check("1.1.local_expansion",np.max(abs(small-.0002))<.001**3)
    witnesses["run_locations"]=b.tolist()
    # Conditional mean inside the shortest interval, computed both analytically and by integration.
    for frac in (.35,.5):
        def mass(d):
            a=centre(d)
            return F(a+d)-F(a-d)
        def F(t):
            return (1-p)*cdf(t)+p*cdf(t-1)
        def f(t):
            return (1-p)*phi(t)+p*phi(t-1)
        def centre(d):
            return root(lambda t:f(t-d)-f(t+d),0,1)
        width=root(lambda t:mass(t)-frac,.01,4.)
        a=centre(width)
        lo,hi=a-width,a+width
        def partial(u):
            return u*(cdf(hi-u)-cdf(lo-u))+phi(lo-u)-phi(hi-u)
        loc=((1-p)*partial(0)+p*partial(1))/frac
        x,w=np.polynomial.legendre.leggauss(32)
        t=a+width*x
        same("1.1.interval_mean_"+str(frac),[width*w@f(t),width*w@(t*f(t))/frac],[frac,loc])
        check("1.1.mean_sign_"+str(frac),0<loc<1 and 0<a<1)
        witnesses["interval_"+str(frac)]=dict(centre=a,mean=loc)
    # Observed profiles have exactly zero row median. The only nonzero run
    # therefore has a readily checked shortest 35% window, with five central entries.
    z=np.array([-10.,-8.,-6.,-3.,.4,.5,.52,.61,.77,2.,4.,7.,10.,14.])
    profile=np.zeros((len(z),144))
    profile[:,0]=z
    target=np.zeros(144)
    target[0]=np.mean(z[4:9])
    target-=target.mean()
    for k in (1,3):
        same(f"1.2.consensus_{k}",engine.pairwise_mode_sync_sym(profile,np.full(len(z),k),
              min_k=3,min_overlap=10,shorth_frac=.35),target,category="package_runtime")

    # Remove the common shift after pooling, using an exactly representable fixture.
    n=144
    arm=np.arange(n)%2
    loading=rng.integers(-400,401,n)/64.
    for k in (1,3):
        ids=np.repeat(np.arange(80),k)
        y=18+rng.integers(-200,201,(len(ids),n))/128.+(ids[:,None]%7==0)*arm
        y[rng.random(y.shape)<.18]=np.nan
        z=y+loading
        centre=lambda a:a-np.nanmedian(a,axis=0)
        check(f"1.2.centre_K{k}",np.array_equal(centre(y),centre(z),equal_nan=True))
        same(f"1.2.order_K{k}",engine._run_order(y,True),engine._run_order(z,True),0,category="package_runtime")
        def de(a):
            frame,_=iceman.de(a.copy(),ids,arm)
            return frame.sort_values("protein_id")[["protein_id","delta"]].to_numpy(float)
        a,c=de(y),de(z)
        check(f"1.2.estimable_K{k}",a.shape==(80,2) and np.isfinite(a).all() and np.ptp(a[:,1])>0,category="compiled_c99")
        same(f"1.2.de_K{k}",a,c,category="compiled_c99")
    def pooled(x):
        return len(engine.pool_within_protein_duplicates_sym(x,x,np.zeros(2,int),
                                                             np.array([0]),np.array([2]))[0])
    pair=np.tile([10.,10.0020002],(n,1)).T
    same("1.2.duplicate_change",[pooled(pair),pooled(pair+20)],[2,1],category="package_runtime")
    x=np.column_stack([np.ones(n),arm])
    q=np.column_stack([np.ones(n),1.-2*arm])/math.sqrt(n)
    s=rng.normal(size=n)
    perp=s-q@(q.T@s)
    same("1.2.project",x.T@perp,np.zeros(2))
    y=rng.normal(size=(24,n))+.6*arm
    y[rng.random(y.shape)<.15]=np.nan
    for k in [1,2,0]:
        counts=np.full(len(y),k,np.int32) if k else np.arange(len(y),dtype=np.int32)%2+1
        contrasts=[]
        for row,count in zip(y,counts):
            if count<counts.max():
                continue
            ok=np.isfinite(row)
            A=q[ok]
            v=np.linalg.inv(A.T@A)
            b=v@A.T@(row-perp)[ok]
            resid=(row-perp)[ok]-A@b
            contrasts.append([b[1],math.sqrt(resid@resid*v[1,1]/(sum(ok)-2))])
        z,se=np.array(contrasts).T
        out=s.copy()
        check(f"1.2.native_rc_{k}",lib.ice_ortho_norm(len(y),n,2,y,counts,x,out)==0,category="compiled_c99")
        same(f"1.2.masked_fit_{k}",out,perp+mirror(z,se)[0]*q[:,1],512,category="compiled_c99")
    se=np.ones(9)
    z=np.array([-.6,-.4,-.2,-.1,0,.1,.2,.4,.6])
    m=lambda z:lib.mode(len(z),z,np.ones_like(z))
    check("1.2.shrinkage_breaks_translation",abs(m(z+1)-m(z)-1)>.001,category="compiled_c99")
    for g in (25,100,400):
        # Consistent pilot by majority atom, with a bounded minority.
        z=np.r_[np.zeros(3*g//4),rng.uniform(-.4,.4,g-3*g//4)]
        result,v,trace,width=mirror(z,np.ones(g))
        same(f"1.3.mode_{g}",m(z),result,category="compiled_c99")
        rho=.8**2/(4*1.35**2)
        errors=abs(trace)
        bound=abs(trace[0])*rho**15+abs(trace[1])*(1-rho**15)/(1-rho)
        check(f"1.3.contraction_{g}",width==0 and np.all(errors[1:]<=rho*errors[:-1]+abs(trace[1])+8*EPS)
              and abs(result)<=bound+math.sqrt(v)+8*EPS and abs(result-trace[-1])<=math.sqrt(v)+8*EPS)
        same(f"1.3.units_{g}",lib.mode(g,z/8,np.ones(g)/8),result/8,category="compiled_c99")
    # Equal-bandwidth population drift and exact Gaussian convolution.
    h=1.35
    t=np.linspace(-12,12,6001)
    for d in (0.,1.,4.):
        score=t*np.exp(-.5*(t/h)**2)@phi(t-d)*(24/6000)
        same("1.3.gauss_score_"+str(d),score,d*(h*h/(1+h*h))**1.5*math.exp(-d*d/(2*(1+h*h))))
    check("1.3.contamination",m(np.r_[np.zeros(8),np.ones(2)])>.05,category="compiled_c99")
    # Smooth skewed density with a stationary mode at zero.
    a=.2
    f=phi(t)*(1+a*t**3*np.exp(-t*t/2))
    score=t*np.exp(-.5*(t/h)**2)@f*(24/6000)
    same("1.3.skew_moment",score,3*a/(2+h**-2)**2.5)
    check("1.3.bias_bound",0<score<=3*a*h**5)
    same("1.4.majority_and_tie",[m(np.r_[np.zeros(4),np.full(6,16.)]),
                                   m(np.r_[np.zeros(5),np.full(5,16.)])],[16,0],category="compiled_c99")
    raw=np.array([0.,1.,3.])
    norm=lambda a:a[-1]-np.median(a[a>.5])
    same("1.4.mask_change",[norm(raw),norm(raw+1)],[1,2])


def dispersion():
    grid=np.linspace(-9,9,3601)
    # Derive truncated residual moments by integration of the joint detection density.
    for j,(mu,sigma,a,b) in enumerate([(0,1,0,1),(.2,.9,-.4,-2),(1,2,1,0),(-.5,.7,1,3)]):
        z=-(a+b*mu)/math.hypot(1,b*sigma)
        rho=b*sigma/math.hypot(1,b*sigma)
        lam=phi(z)/cdf(-z)
        y=mu+sigma*grid
        w=phi(grid)*np.array([cdf(a+b*x) for x in y])*.005
        mean=w@y/w.sum()
        var=w@(y-mean)**2/w.sum()
        same(f"2.selection_{j}",[sum(w),mean,var],[cdf(-z),mu+sigma*rho*lam,
              sigma**2*(1-rho**2*lam*(lam-z))])
    z=np.linspace(-12,12,481)
    l=phi(z)/np.array([cdf(-x) for x in z])
    check("2.Mills",np.all((l>z)&(l*(l-z)>0)&(l*(l-z)<1)))
    for j,(b,obs) in enumerate([(1,[1,1,1,1]),(5,[1,1,1,1]),(5,[0,0,1,1]),(0,[1,1,1,1])]):
        s=np.ones(1)
        group=np.array([0.,0,1,1])
        mask=np.array(obs,np.int32)
        eta=np.array([-1.,1,-2,2])
        alpha=np.zeros(4)
        beta=np.full(4,b,float)
        check(f"2.rc_{j}",lib.ortho_disp(1,4,group,mask,eta,alpha,beta,s)==0,category="compiled_c99")
        same(f"2.floor_{j}",s[0],1/max(.55,1-b*b/(1+b*b)*2/math.pi) if obs[0] else 1,category="compiled_c99")
        check(f"2.bound_{j}",1<=s[0]<=1/.55+EPS,category="compiled_c99")


def confounding():
    x=np.column_stack([np.ones(20),np.arange(20)%2])
    L=np.linalg.solve(x.T@x,x.T)
    R=np.eye(20)-x@L
    z=R@rng.normal(size=(20,2))
    A=np.array([[0.,0],[.45,.3]])
    g=np.array([1.,.8])
    y=(x@A+z)@g+R@rng.normal(size=20)
    same("3.1.protection",np.linalg.lstsq(np.c_[x,z],y,rcond=None)[0][:2],A@g)
    same("3.1.project",R@(x@A+z),z)
    u=np.column_stack([np.ones(9),[0.,1.,2.,0.,1.,0.,1.,2.,3.]])
    sig=np.array([[.7,.22],[.22,.4]])
    pl=np.eye(3)[[0,1,2,0,2,2,1,0,1]]
    U=np.zeros((9,6))
    for j,ix in enumerate([slice(0,3),slice(3,5),slice(5,9)]):
        U[ix,2*j:2*j+2]=u[ix]@np.linalg.cholesky(sig)
    I9=np.eye(9)
    V=I9+U@U.T
    same("3.2.Woodbury",np.linalg.inv(V),I9-U@np.linalg.solve(np.eye(6)+U.T@U,U.T))
    def invroot(M):
        d,Q=np.linalg.eigh(M)
        return (Q/np.sqrt(d))@Q.T
    B=invroot(V)
    for i,tau in enumerate([0.,.35,2.]):
        buf=np.empty((2,9,9))
        check(f"3.2.status_{i}",lib.white(u,sig,tau,buf)==0,category="compiled_c99")
        W,back=buf
        target=V+tau*pl@pl.T
        same(f"3.2.inverse_{i}",back,I9,category="compiled_c99")
        same(f"3.2.identity_{i}",W@target@W.T,I9,category="compiled_c99")
        same(f"3.2.dense_{i}",W,invroot(I9+tau*B@pl@pl.T@B)@B,category="compiled_c99")
        same(f"3.2.rescale_{i}",(W/2)@(4*target)@(W.T/2),I9,category="compiled_c99")
        if tau:
            same(f"3.2.gram_{i}",tau*pl.T@np.linalg.inv(V)@pl,tau*(B@pl).T@(B@pl))
            check(f"3.2.order_{i}",np.max(abs(W-W.T))>1e-4,category="compiled_c99")
    # Even full support does not fix Huber bias.
    same("3.3.majority_Huber",np.clip(np.array([0.,0.,0.,4.,4.])-2*1.345/3,-1.345,1.345).sum(),0.)
    same("3.3.gate",[lib.gate(.54,100),lib.gate(1,2),lib.gate(1,1.5*6.634897),lib.gate(1,20)],[0,0,.5,1],category="compiled_c99")
    # Noise on both coefficients, with non-zero cross covariance.
    signs=np.array(list(itertools.product([-1.,1.],repeat=5)))
    C=np.array([[1.,.04,.1],[.04,.2,.02],[.1,.02,.3]])
    va=np.array([[.3,.01],[.01,.2]])
    err=signs[:,:3]@np.linalg.cholesky(C).T
    da=signs[:,3:]@np.linalg.cholesky(va).T
    gamma=np.array([.4,-.7])
    alpha=np.array([.35,.8])
    w=.8
    a=np.r_[1,-w*alpha]
    G=gamma+err[:,1:]
    corrected=G*(err[:,0]-err[:,1:]@alpha)[:,None]-C[1:,0]+C[1:,1:]@alpha
    same("3.3.corrected_moment",corrected.mean(0),np.zeros(2))
    value=err[:,0]-w*np.sum((alpha+da)*G,axis=1)
    linear=a@C@a+w*w*gamma@va@gamma
    full=linear+w*w*np.trace(va@C[1:,1:])
    same("3.3.linear",np.var(err@a-w*da@gamma),linear)
    same("3.3.product",np.var(value),full)
    same("3.3.packed",lib.measured(C[np.tril_indices(3)],alpha,va,gamma,w),full,category="compiled_c99")
    dep_da=err[:,1:]@np.linalg.solve(C[1:,1:],np.linalg.cholesky(C[1:,1:])@np.linalg.cholesky(va).T)
    dep_val=err[:,0]-w*np.sum((alpha+dep_da)*G,axis=1)
    check("3.3.independence_needed",abs(np.var(dep_val)-full)>1e-3 and full>linear)
    # Verify full native sandwich, including active and inactive gate branches.
    for j,slope in enumerate([0.,.65]):
        g=np.linspace(.5,2,100)
        b=np.column_stack([slope*g+.03*np.cos(np.arange(100)),g])
        cov=np.tile([[.25,.001],[.001,.005]],(100,1,1))
        out=np.empty(6)
        t,v=np.empty(100),np.empty(100)
        check(f"3.3.native_{j}",lib.align(len(g),b,cov,out,t,v)==0,category="compiled_c99")
        a,w,va,modal,T,step=out
        dh=g@g-len(g)*.005
        expected=(g@b[:,0]-len(g)*.001)/dh
        scores=(b[:,0]-g*a)*g-.001+.005*a
        same(f"3.3.irls_{j}",[a,w,modal,va],[expected,j,1,scores@scores/dh**2],category="compiled_c99")
        same(f"3.3.T2_{j}",T,a*a/va,category="compiled_c99")
        same(f"3.3.aligned_{j}",t,b[:,0]-w*a*g,category="compiled_c99")
        same(f"3.3.variance_{j}",v,.25-2*w*a*.001+(w*a)**2*.005+w*w*va*(g*g+.005),category="compiled_c99")
        if j:
            check("3.3.absorption",np.linalg.norm(t)<.05*np.linalg.norm(b[:,0]),category="compiled_c99")
    # Native Huber bias with three nulls, two alternatives.
    b=np.column_stack([[0.,0,0,4,4],np.ones(5)])
    out=np.empty(6)
    check("3.3.robust_status",lib.align(5,b,np.tile([[1.,0],[0,0]],(5,1,1)),out,np.empty(5),np.empty(5))==0,category="compiled_c99")
    check("3.3.robust_stop",abs(out[0]-2*1.345/3)<1e-12 and out[-1]<1e-12,category="compiled_c99",step=out[-1])


def information():
    def moment(a,b,pi,tau):
        out=np.empty(4)
        lib.moment(a,b,pi,tau,out)
        return out
    grid=np.linspace(-10,10,8001)
    dw=phi(grid)*.0025
    for j,(a,b,pi,tau) in enumerate([(3.,1.,1.,.8),(-1.,1.,.95,.65),(3.,1.,1.,1.),(0.,0.,1.,1.)]):
        w=dw*pi*tau/(1+np.exp(-a-b*grid))
        p=w.sum()
        q=1-p
        d1,d2=w@grid,w@(grid**2)
        obs=(d2-p)/q+(d1/q)**2
        u,F,J,Qm=moment(a,b,pi,tau)
        same(f"4.moments_{j}",[u,F,J,Qm],[-d1/q,d2+d1**2/q,obs,q],category="compiled_c99")
        same(f"4.mean_information_{j}",F,p+q*J,category="compiled_c99")
        u0,f0,j0,q0=moment(a,b,pi,1.)
        h=tau*q0/q
        same(f"4.thin_{j}",[u,F,J],[h*u0,tau*(f0-(1-h)*q0*u0*u0),h*(j0-(1-h)*u0*u0)],category="compiled_c99")
        if not j:
            check("4.curvature",J<0 and 0<4+2*J<4<6*F,category="compiled_c99")
            witnesses["information"]=dict(missing=J,expected=6*F,observed=4+2*J,measured=4.)
    y=np.zeros((2,100))
    y[:,20:]=np.nan
    tau=lib.thin(2,100,y)
    same("4.inverse_probability",tau,.4+math.sqrt(2*math.log(2)*64/9900),category="compiled_c99")
    same("4.empty_retention",lib.thin(2,100,np.full_like(y,np.nan)),1.,category="compiled_c99")
    for j,tau in enumerate([.8,1.]):
        v=np.empty(4)
        check(f"4.native_{j}",lib.floor_test(tau,v)==0,category="compiled_c99")
        F=moment(3.,1.,1.,tau)[1]
        same(f"4.floor_{j}",[v[0],v[1],v[3]**2],[1/(6*F),.25,
                                               max(1/(6*F),.25)],category="compiled_c99")
        check(f"4.dominance_{j}",v[3]**2>=v[0]-EPS,category="compiled_c99")
    check("4.reverse_order",6*moment(3.,1.,1.,.8)[1]<6,category="compiled_c99")


def survival():
    # Positive ratio is required. Evaluate analytic bound away from cancellation.
    r=2.**(-np.arange(2,14,dtype=float))
    check("5.1.bounded",np.all(abs(np.log1p(r)/r-1)<r))
    n=112
    x=np.c_[np.ones(n),np.arange(n)%2,rng.normal(size=n)]
    M=np.array([[1.,2.,0.],[0,0,-1.],[0,2,0]])
    eta=np.array([.1,.2,-.05])
    C=x.T@x
    t=x.T@rng.normal(size=n)
    same("5.2.schur",t@np.linalg.solve(C,t),(M.T@t)@np.linalg.solve(M.T@C@M,M.T@t))
    y=x@eta+rng.normal(size=n)
    T=np.exp(.4*y+x@eta+rng.normal(size=n)*.65)
    e=(np.arange(n)%5!=0).astype(float)
    c=np.tile([0.,.8,.94],(n,1))
    censored=y.copy()
    censored[::6]=np.nan
    perm=rng.permutation(n)
    def fit(fam,X,ix,exposure):
        out=np.zeros(14)
        rc=lib.aft(n,3,fam,exposure[ix],T[ix],e[ix],X[ix],c[ix],out)
        return rc,out
    for fam in (1,2):
        for label,Y in (("complete",y),("joint",censored)):
            key=f"5.2.{fam}_{label}"
            rc,o=fit(fam,x,np.arange(n),Y)
            check(key+"_fit",rc==0 and np.isfinite(o).all() and o[2]>0 and o[4]>0,category="compiled_c99",status=rc)
            for i,(X,ix) in enumerate([(x@M,np.arange(n)),(x,perm),(x@M,perm)]):
                code,v=fit(fam,X,ix,Y)
                check(key+f"_status{i}",code==0,category="compiled_c99",status=code)
                same(key+f"_recode{i}",v,o,category="compiled_c99")
            same(key+"_root",[o[3],o[5],o[7],o[12]],[math.copysign(math.sqrt(o[2]),o[0]),o[2],
                  e[np.isfinite(Y)].sum(),10/(o[7]+10)],category="compiled_c99")
            check(key+"_df",o[7]<=o[4]+3<=np.isfinite(Y).sum() and e.sum()<=o[11]+3<=n,category="compiled_c99")
            if label=="joint":
                check(key+"_audit",o[8]==1 and o[10]>0 and o[9]<=1e-10,category="compiled_c99")
            witnesses[key]=dict(root=o[3],df=o[4],max_quad_diff=o[9])
    bad=x@np.array([[1.,1.,0.],[0,2.**-46,0],[0,0,1.]])
    check("5.2.rank_guard",np.unique(bad[:,1]).size==2 and fit(1,bad,perm,y)[0]==-4,category="compiled_c99")
    check("5.2.tested_sign",fit(1,x,perm,-y)[1][3]<0<fit(1,x,perm,y)[1][3],category="compiled_c99")


def integrated_derivatives(family,event,y,t,tau,z,s,weights):
    """Differentiate at fixed latent y. Native code differentiates after standardisation."""
    if family==2:
        k=np.exp(z)
        u=k-event
    elif event:
        u,k=z,np.ones_like(z)
    else:
        u=phi(z)/np.array([cdf(-x) for x in z])
        k=u*(u-z)
    scores=np.array([t/tau,t*t-1,u/s,z*u-event,y*u/s])
    W=weights/weights.sum()
    mean=scores@W
    H=np.zeros((5,5))
    H[0,0]=1/tau**2
    H[1,0]=2*(W@t)/tau
    H[1,1]=2*(W@(t*t))
    A=k/s**2
    B=(u+z*k)/s
    H[2,2]=W@A
    H[3,2]=W@B
    H[3,3]=W@(z*(u+z*k))
    H[4,2]=W@(y*A)
    H[4,3]=W@(y*B)
    H[4,4]=W@(y*y*A)
    dev=scores-mean[:,None]
    H-=(dev*W)@dev.T
    return np.r_[mean,H[np.tril_indices(5)]]


def quadrature():
    for n in (61,121):
        x,w=np.empty(n),np.empty(n)
        lib.table(n,x,w)
        check(f"5.3.nodes_{n}",np.all(w>0) and np.max(abs(x))<1,category="compiled_c99")
        same(f"5.3.moments_{n}",[w@(x**j) for j in range(2*n)],
             [0 if j%2 else 2/(j+1) for j in range(2*n)],category="compiled_c99")
    # Independent composite trapezoid on [-14,14], direct real density.
    t=np.linspace(-14,14,28001)
    for family,event,slope in itertools.product([1,2],[0,1],[0.,.7,4.]):
        params=np.array([.25,slope,.92,-.2,1.1,.45,.85,.56])
        a,b,pi,mu,tau,l,s,beta=params
        y=mu+tau*t
        z=(l-beta*y)/s
        m=1-pi/(1+np.exp(-a-b*y))
        if family==1:
            f=phi(z)/s if event else np.array([cdf(-x) for x in z])
        else:
            f=np.exp(event*(z-math.log(s))-np.exp(z))
        ref=.001*(phi(t)*m)@f
        vals=[]
        for n in (61,121):
            g,h=np.zeros(5),np.zeros((5,5))
            v=lib.integral(family,event,n,params,g,h)
            vals.append(np.r_[v,g,h[np.tril_indices(5)]])
        key=f"5.3.{family}_{event}_{slope}"
        same(key+"_integral",[arr[0] for arr in vals],[ref,ref],category="compiled_c99")
        same(key+"_derivatives",vals[0],vals[1],256,category="compiled_c99")
        fixed=integrated_derivatives(family,event,y,t,tau,z,s,phi(t)*m*f)
        same(key+"_fixed_latent",vals[0][1:],fixed,256,category="compiled_c99")
        if family==1 and event:
            k=beta*tau/s
            z0=(l-beta*mu)/s
            R=1+k*k
            same(key+"_square",t*t+z*z,R*(t-k*z0/R)**2+z0**2/R)
    # ellipses for logistic-normal drop-out only, middle panel, standard normal
    rho=2.
    d=4*(rho-1/rho)/2
    M=math.exp(d*d/2)/math.sqrt(2*math.pi)
    check("5.3.strip",.4*d<math.pi/2 and 2*cdf(-12)<2*phi(12)/12)
    for n in [4,8,12]:
        x,w=np.polynomial.legendre.leggauss(n)
        value=4*w@(phi(4*x)/(1+np.exp(.4*4*x)))
        bound=8*4*M*rho**(1-2*n)/(rho-1)
        check(f"5.3.ellipse_{n}",abs(value-(cdf(4)-.5))<=bound,bound=bound,error=abs(value-(cdf(4)-.5)))
    # A polynomial with all quadrature nodes as double zeros.
    x1,_=np.polynomial.legendre.leggauss(2)
    x2,_=np.polynomial.legendre.leggauss(3)
    poly=np.polynomial.Polynomial.fromroots(np.r_[x1,x2])**2
    check("5.3.shared_error",np.max(abs(poly(np.r_[x1,x2])))<EPS and poly.integ()(1)-poly.integ()(-1)>.0001)


def interference():
    if ARCHIVE:
        buf=np.zeros(5)
        check("6.partition_status",lib.partition(buf)==0,category="archived_recount")
        same("6.partition",buf,[10,7,3,5,5/9],category="archived_recount")
    f=np.array([.1,.2,.05])
    signs=np.array(list(itertools.product([-1.,1.],repeat=3)))
    R=np.array([.5,.5])+signs[:,:,None]*np.array([-.1,.1])
    W=np.array([[.01,-.01],[-.01,.01]])
    H=f@f/f.sum()**2
    same("6.independent",np.cov(np.einsum("j,ijk->ik",f,R).T,bias=True),f.sum()**2*H*W)
    same("6.dependent",np.cov((R[:,0,:]*f.sum()).T,bias=True),f.sum()**2*W)
    for n in (1,2,7,20):
        weights=np.vstack([rng.random((50,n)),np.ones(n),np.eye(n)[0]])
        h=np.sum(weights**2,axis=1)/weights.sum(axis=1)**2
        same(f"6.bounds_{n}",[h.min(),h.max()],[1/n,1])
    y=.8*np.array([.5,.5])+.2*np.array([.1,.9])
    if ARCHIVE:
        out,C=np.empty(2),np.empty((2,2))
        for i,scale in enumerate([1.,10.]):
            check(f"6.unmix_{i}",lib.unmix(y,.2,H,W*scale,out,C)==0,category="archived_recount")
            same(f"6.reporter_{i}",out,[.42,.58],category="archived_recount")
            same(f"6.cov_{i}",C,(.2**2*H*W*scale+(np.diag(y)-np.outer(y,y))/1000)/
                 (np.outer(y,y)*math.log(2)**2),category="archived_recount")
            same(f"6.direction_{i}",[out[1]-out[0],math.log2(out[1]/out[0])],[.16,math.log2(29/21)],category="archived_recount")
    same("6.nonidentification",.8*np.array([.4,.6])+.2*np.array([.5,.5]),y)


def archived():
    # Recount archived results, retaining the exact units and paired identifiers.
    a=W17/"lane_c1_unified_clinical"/"sim.jsonl"
    b=W17/"lane_c1_v2_unified_debias"/"sim.jsonl"
    pilot={x["seed"]:x for x in map(json.loads,record(a).read_text().splitlines())
           if x["conf"] and not x["mixed"]}
    paired=[x for x in map(json.loads,record(b).read_text().splitlines()) if x["seed"] in pilot]
    check("3.archive_pairs",len(pilot)==len(paired)==50 and set(pilot)=={x["seed"] for x in paired}
          and all(pilot[x["seed"]]["unified"]["joint"]["fp"]==x["pilot"]["fp"] for x in paired),category="archived_recount")
    counts=[sum((x["joint"] if k in ("patient","cap") else x)[k]["fp"]>0 for x in paired)
            for k in ("pilot","cap_only","patient","cap")]
    same("3.archive_any",counts,[50,50,7,0],0,category="archived_recount")
    witnesses["confounded_any"]=counts
    d=W17/"lane_d_human_reaudit"
    samples=rows(d/"D/samples.tsv")
    ids={x["id"] for x in samples}
    arms=Counter((x["site"],float(x["AD"])) for x in samples)
    check("3.discovery_units",len(samples)==len(ids)==98 and arms=={
        ("Sweden",0):31,("Sweden",1):29,("Magdeburg",0):12,("Magdeburg",1):26},category="archived_recount")
    ann=rows(d/"annotation.tsv")
    mask=np.array([x["id"] in ids for x in ann])
    with np.load(record(d/"data.npz")) as data:
        keep=np.isfinite(data["pg"][:,mask]).sum(1)>=10
    proteins={x["group"] for x,ok in zip(rows(d/"groups.tsv"),keep,strict=True) if ok}
    check("3.discovery_filter",len(proteins)==1495 and proteins=={x["group"] for x in rows(d/"D/features.tsv")},category="archived_recount")
    results=[]
    for label in ("profile0","equivalent0"):
        table=rows(d/"D"/(label+".tsv"))
        check("3.ids_"+label,{x["protein_id"] for x in table}==proteins and len(table)==len(proteins),category="archived_recount")
        hits=[x for x in table if x["q_bh"] not in ("","NA") and float(x["q_bh"])<=.05]
        results.append([sum(x["status"]=="0" for x in table),len(hits)])
    same("3.archived_calls",results,[[1477,452],[1472,0]],0,category="archived_recount")
    witnesses["discovery_success_calls"]=results
    pilot=W17/"lane_c3_powered_aft"
    with np.load(record(pilot/"data/PDAC.npz")) as data:
        j=data["j"][2]
        obs=np.isfinite(data["y"][3160])
        check("5.1.shuffle",len(set(data["ids"]))==len(j)==97 and
              np.array_equal(np.sort(j),np.arange(97)) and np.array_equal(data["strata"],data["strata"][j])
              and data["e"].sum()==71 and obs.sum()==35 and data["e"][j][obs].sum()==28,category="archived_recount")
    with np.load(record(pilot/"results/PDAC2.npz")) as data:
        z=data["z"][3160]
    row=rows(pilot/"clinical_calls.csv",",")[10]
    check("5.1.row",row["panel"]=="PDAC2" and row["index"]=="3160",category="archived_recount")
    same("5.1.archive",z[[2,16,18,19,20]],[float(row[k]) for k in ("lrt","d_obs","r","rao","modified")],category="archived_recount")
    r,q,modified=z[18:21]
    same("5.1.PDAC",[math.copysign(math.sqrt(z[2]),z[0]),r+math.log(q/r)/r],[r,modified],category="archived_recount")
    witnesses["PDAC2"]=dict(r=r,q=q,modified=modified,ratio=q/r)
    for mode in ("MS2","MS3"):
        with np.load(record(BASE/"wave13_v2_build/c99_block2"/(mode+".npz"))) as data:
            yeast=set(data["p"][data["de"]])
            human=set(data["p"][~data["de"]])
            X=data["X"]
            cond=np.c_[1-X[:,1:5].sum(axis=1),X[:,1:5]]
            same("6.cells_"+mode,np.c_[1-X[:,5],X[:,5]].T@cond,np.full((2,5),3.),0,category="archived_recount")
            check("6.labels_"+mode,not yeast&human and np.all(cond.sum(axis=1)==1),category="archived_recount")
        calls=[]
        for arm in ("isopure","full"):
            folder=B2/"results"/mode/arm
            table=rows(folder/"S5.tsv")
            stats=json.loads(record(folder/"metrics.json").read_text())["S5"]
            ids={x["protein_id"] for x in table}
            hits={x["protein_id"] for x in table if x["q_dcov"] and float(x["q_dcov"])<=.05}
            check("6.hits_"+mode+arm,len(table)==len(ids) and hits<=yeast|human and
                  set(stats["fp_ids"])==hits&human and set(stats["tp_ids"])==hits&yeast,category="archived_recount")
            tp,fp=len(hits&yeast),len(hits&human)
            same("6.score_"+mode+arm,[tp,fp,fp/(tp+fp)],[stats["tp"],stats["fp"],stats["fdp"]],category="archived_recount")
            witnesses[mode+"_"+arm]=[tp,fp,fp/(tp+fp)]
            calls.append(hits&human)
        a,b=calls
        witnesses[mode+"_lost_shared_new"]=[len(a-b),len(a&b),len(b-a)]


def symbolic():
    # Sparse polynomial ring over Q. Exponent lists are sorted variable names.
    class Poly(dict):
        def add(self,other):
            out=Poly(self)
            for key,v in other.items():
                out[key]=out.get(key,Q(0))+v
                if not out[key]:
                    del out[key]
            return out
        def __neg__(self):
            return Poly({k:-v for k,v in self.items()})
        def __sub__(self,b):
            return self.add(-b)
        __add__=add
        def __mul__(self,b):
            c=Poly()
            for i,v in self.items():
                for j,w in b.items():
                    c=c+Poly({tuple(sorted(i+j)):v*w})
            return c
    one=Poly({():Q(1)})
    t,q,d,f,s,h,z,l,r=[Poly({(i,):Q(1)}) for i in "tqdfshzlr"]
    m=one-t+t*q
    check("2.symbolic_variance",one-r*r+r*r*(one+z*l-l*l)==one-r*r*l*(l-z))
    # Clear denominators in thinned information and missing curvature.
    check("4.symbolic_F",t*(f*m*q-(m-t*q)*d*d)==t*(f*q-d*d)*m+t*t*d*d*q)
    check("4.symbolic_J",t*q*(h*m-(m-t*q)*s*s)==t*q*(h-s*s)*m+t*t*q*q*s*s)


def supplements():
    # Variance-standardised location, with a fixed-width, asymmetric two-sided sample.
    m=128
    z=np.r_[np.zeros(80),np.full(32,.3),np.full(16,-.3)]
    h=1.35
    a,v,trace,width=mirror(z,np.ones(m))
    K=np.exp(-.5*(z/h)**2)
    f0=z@K/m
    c=math.exp(-.5*(.6/h)**2)
    lam=.6**2/(4*h*h)
    lower=c*(1-(.6/h)**2)
    f=lambda x:np.mean((z-x)*np.exp(-.5*((z-x)/h)**2))
    target=root(lambda x:-f(x),-.3,.3)
    B=.6
    check("1.3.finite_bound",width==0 and abs(target)<=abs(f0)/lower and
          v<=B**2/(m*lower**2) and
          abs(a)<=lam**15*abs(trace[0])+abs(f0)/(c*(1-lam))+B/(math.sqrt(m)*lower))
    same("1.3.skew_native",a,lib.mode(m,z,np.ones(m)),category="compiled_c99")
    same("1.3.skew_root",f(target),0.)
    same("1.3.floor_guard",lib.mode(5,np.full(5,1e-16),np.ones(5))/1e-16,.01,category="compiled_c99")
    # The derivative bounds for the Gaussian one-sided truncation follow by integration.
    for i,z0 in enumerate([-2.,0.,1.,3.]):
        nodes,w=np.polynomial.legendre.leggauss(64)
        x=(12+z0)/2+(12-z0)*nodes/2
        p=w*phi(x)*(12-z0)/2
        same(f"2.truncation_{i}",[p.sum(),p@x,p@(x*x)],[cdf(-z0),phi(z0),cdf(-z0)+z0*phi(z0)])
    # A sample-dependent Huber weight can invalidate the EIV moment.
    e=np.array([-2.,0.,0.,2.])
    wt=np.minimum(1,1.345*math.sqrt(2)/np.maximum(abs(e),1e-15))/2
    same("3.3.weighted_failure",np.mean(wt*(e*e-2)),(1.345/math.sqrt(2)-1)/2)
    # Heterogeneous patient blocks and residual variance, outside the native common-Sigma API.
    A=np.eye(5)*4
    A[:2,:2]+=.4
    A[2:,2:]+=1.2
    P=np.eye(2)[[0,1,1,0,1]]
    def power(C):
        s,U=np.linalg.eigh(C)
        return (U/np.sqrt(s))@U.T
    B=power(A)
    W=power(np.eye(5)+.5*B@P@P.T@B)@B
    same("3.2.heterogeneous",W@(A+.5*P@P.T)@W.T,np.eye(5))
    # Exact non-scalar contrast matrix example of conditional vs realised information.
    X=np.c_[np.ones(6),[-1.,1,-1,1,-1,1]]
    u=np.zeros(4)
    lib.moment(3.,1.,1.,.8,u)
    F=X.T@(u[1]*X)
    O=X.T@(np.array([1.,1,u[2],1,1,u[2]])[:,None]*X)
    same("4.matrix",O,(4+2*u[2])*np.eye(2),category="compiled_c99")
    check("4.matrix_order",np.linalg.eigvalsh(F-O).min()>0 and np.linalg.eigvalsh(np.linalg.inv(O)-np.linalg.inv(F)).min()>0,category="compiled_c99")
    for p in [.1,.2,.4]:
        med=root(lambda t:(1-p)*cdf(t)+p*cdf(t-50)-.5,0,50)
        same("1.1.large_mu_"+str(p),cdf(med),.5/(1-p))
    c=.2
    check("1.3.skew_shape",c*3**1.5*math.exp(-1.5)<1 and
          c*(3*math.exp(-.5)+2*3**1.5*math.exp(-1.5))<1)
    for n in [10,100,1000]:
        z=np.r_[np.zeros(8*n//10),np.ones(2*n//10)]
        score0=.2*math.exp(-.5/1.35**2)
        check(f"1.3.drift_{n}",lib.mode(n,z,np.ones(n))>score0-.12*10/n,category="compiled_c99")
    q=1.35
    a=np.linspace(q,8,1000)
    check("1.3.separation",np.all(np.diff(a*np.exp(-.5*(a/q)**2))<=0))
    grid=np.linspace(-12,12,6001)
    same("1.3.fourth_moment",.004*phi(grid)@(grid**4),3.)
    # Schur complement defining the anchor, with a general change of nuisance basis.
    H=np.array([[2.,.4,.2],[.4,1.,.1],[.2,.1,3.]])
    L=np.array([[1.,2.,0],[1.,-1.,0],[0,0,1.]])
    same("5.2.anchor",10/(28*np.linalg.inv(H)[-1,-1]),10/(28*np.linalg.inv(L.T@H@L)[-1,-1]))
    support=np.array([[1.,0],[0.,1.],[1.,1.],[2.,1.]])
    check("3.3.rank_condition",all(np.linalg.matrix_rank(support[list(ix)])==2
          for ix in itertools.combinations(range(4),2)))
    # Negative estimated deficits must clamp to one.
    same("4.MCAR",lib.thin(2,10,np.zeros((2,10))),1.,category="compiled_c99")
    # Numerical envelopes on the real line entering the Gaussian tail bound.
    z=np.linspace(-10,10,401)
    check("5.3.envelopes",phi(z).max()<=1/math.sqrt(2*math.pi) and
          np.exp(z-np.exp(z)).max()<=1/math.e)
    # A measured-only variance floor can be too small for a negative observed Hessian contribution.
    info=witnesses["information"]
    check("4.floor_below_observed",max(1/info["expected"],1/info["measured"])<1/info["observed"],category="compiled_c99")
    # The interval mean and midpoint can differ.
    check("1.1.mean_vs_midpoint",witnesses["interval_0.35"]["centre"]>
          witnesses["interval_0.35"]["mean"]>0)
    # Actual native selection update with estimated means changing the two run thresholds.
    group=np.array([0.,0,1,1])
    eta=np.array([-1.,0,1,2])
    alpha=np.array([.3,1.,.1,-.4])
    beta=np.array([.3,.7,.8,.5])
    s2=np.array([.8])
    z=-(alpha+beta*np.array([-.5,-.5,1.5,1.5]))/np.sqrt(1+.8*beta**2)
    lam=phi(z)/np.array([cdf(-x) for x in z])
    ratio=1-(.8*beta**2/(1+.8*beta**2))*lam*(lam-z)
    rc=lib.ortho_disp(1,4,group,np.ones(4,np.int32),eta,alpha,beta,s2)
    same("2.arm_plugin",[rc,s2[0]],[0,.8/np.maximum(.55,ratio).mean()],category="compiled_c99")
    # Early intercept-2 fixture orders the three information values differently.
    moment2=np.empty(4)
    lib.moment(2.,1.,1.,.8,moment2)
    check("4.first_intercept",0<4+2*moment2[2]<6*moment2[1]<4,category="compiled_c99")

    for j,n in enumerate([61,121]):
        rho=2.
        M=math.exp(4.5)/math.sqrt(2*math.pi)
        bound=32*M*rho**(1-2*n)/(rho-1)
        x,w=np.empty(n),np.empty(n)
        lib.table(n,x,w)
        val=4*w@(phi(4*x)/(1+np.exp(.4*4*x)))
        check(f"5.3.exact_vs_rounding_{n}",bound<EPS and abs(val-cdf(4)+.5)<=128*EPS,
              category="compiled_c99",exact_rule_bound=bound,binary64_residual=abs(val-cdf(4)+.5))


W18 = BASE / "wave18_v41"
AFT = W18 / "lane_aft_expected_fisher"
KIN = W18 / "lane_2b_v2_aeb_kinase"


def absolute(name, actual, reference, limit, category="numerical_lemma"):
    """Maximum absolute discrepancy, without a relative allowance."""
    a, b = np.asarray(actual), np.asarray(reference)
    if a.shape != b.shape or not a.size:
        raise ValueError(name)
    error = float(np.max(np.abs(a-b)))
    check(name, error <= limit, category=category, max_abs=error, limit=limit, entries=a.size)


def sharpness():
    # Homogeneous Gaussian mixture. Bound the nearby root using the exact
    # null derivative and the maximum of the contaminant's smoothed score.
    B, D, p, radius = 1+1.35**2, 1+1.35**2+.25, .12, .5
    def moment(a, mu, v):
        return (mu-a)*math.exp(-.5*(mu-a)**2/v)/v**1.5
    bound = p/(1-p)*B**1.5/(D*math.sqrt(math.e))
    bound /= (1-radius**2/B)*math.exp(-radius**2/(2*B))
    bias = root(lambda a: -(1-p)*moment(a, 0, B)-p*moment(a, 1, D), 0, radius)
    check("1.bandwidth", 0 < bias <= bound < radius, bias=bias, bound=bound)
    for v in (.0625, 1., 16.):
        a = np.linspace(-8, 8, 1025)*math.sqrt(v)
        error = abs(a*np.maximum(0, a*a-v)/(a*a+v)-a)
        absolute(f"1.sharp_{v}", max(error), math.sqrt(v), 0)
    z0, z1 = (root(lambda z: cdf(z)-p, -5, 5) for p in (.2, .6))
    drift = 2/math.sqrt(5)*(phi(z1)/.4-phi(z0)/.8)
    check("1.CE1.2", .5 < drift < .6, observed_arm_difference=drift)
    for tag, k, intervals, rounded in (
            ("slope", math.sqrt(8/math.pi), [(1, 3)], .017671),
            ("variance", math.pi/math.sqrt(3), [(0, 1), (1, 5)], .022663)):
        def h(z):
            return math.log(4*phi(z)/k)+2*math.log(math.cosh(k*z/2))
        roots = [root(lambda z: math.copysign(1, h(b))*h(z), a, b)
                 for a, b in intervals]
        err = max(abs(cdf(z)-1/(1+math.exp(-k*z))) for z in roots)
        check("2.KS_"+tag, abs(err-rounded) < 5e-7, roots=roots, distance=err)
    z = 6/math.sqrt(10)
    lam = phi(z)/cdf(-z)
    mean, obs = -2+3*lam/math.sqrt(10), 1-.9*lam*(lam-z)
    s = np.array([obs])
    rc = lib.ortho_disp(1, 2, np.arange(2.), np.ones(2, np.int32),
                        np.full(2, mean), np.zeros(2), np.full(2, 3.), s)
    check("2.CE2.1", rc == 0 and obs <= s[0] <= obs/.55 < 1,
          category="compiled_c99",
          probability=cdf(-z), mean=mean, observed=obs, corrected=s[0])
    nodes, weights = np.polynomial.hermite_e.hermegauss(64)
    w = weights/(1+np.exp(32-nodes))
    w /= w.sum()
    z = 20.
    lam = phi(z)/cdf(-z)
    prob = 1-.5*lam*(lam-z)
    logit = w@((nodes-w@nodes)**2)
    check("2.tail", abs(logit-1)<1e-11 and .5 < prob < .502,
          logistic=logit, probit=prob)
    # Missing score for the two MCAR arms under a wrong symmetric logistic fit.
    w = weights/math.sqrt(2*math.pi)
    score = -2*(w@(nodes/(1+np.exp(-4*nodes))))
    check("4.CE4.1", .8*score < .1*score < 0, arm_scores=[.8*score,.1*score])


def compile_local(folder, source, name, shared=False):
    path = folder/(name+".c")
    path.write_text(source)
    target = folder/(name+(".so" if shared else ""))
    flags = ["cc", "-std=c99", "-O0", "-ffp-contract=off", "-fopenmp",
             "-I"+str(folder/"native"), "-I"+str(REPO/"native")]
    if ARCHIVE:
        flags.append("-I"+str(KIN))
    if shared:
        flags.extend(["-shared", "-fPIC"])
    subprocess.run(flags+[path, "-lm", "-o", target], check=True,
                   env=dict(os.environ, TMPDIR=str(folder)))
    if shared:
        return ct.CDLL(str(target))
    return subprocess.check_output([target], text=True)


def integration_checks(tmp):
    folder = tmp
    source = r"""#include "iceman_aft_v4.h"
#include <stdio.h>
#include <assert.h>
int main(void) {
 puts("family,events,sign,spread,Iobs,status,beta,p,deff,public_rc,direct_status,direct_beta,raw");
 for(int f=1;f<=2;f++)for(int d=20;d<=20;d++)for(int sign=-1;sign<=1;sign+=2)for(int s=0;s<=1;s++){
 int n=d+30; af_row row[80]; double y[80],x[160],t[80],X[80],e[80];
 for(int i=0;i<n;i++){
 double l=i<d?.25*sin(i*1.7):2+.2*cos(i);
 row[i]=(af_row){.i=i,.e=i<d,.t=l};
 t[i]=exp(l); e[i]=i<d; X[i]=x[2*i]=x[2*i+1]=1;
 y[i]=sign*((i<d?-1.:1.)+s*.10*sin(i));
 }
 af_data a={.n=n,.p=1,.family=f,.x=x,.row=row,.y=y};
 af_eval l; double b[3]={0},v[2],w[2]={0,1};
 assert(af_start(&a,b,1)&&af_newton(&a,b,AF_TIME,&l)&&af_solve(2,l.h,w,v,0));
 a.centre=b[1]; a.anchor=1/v[1]; af_result z=af_fit(a,b,0),u={0}; af_info info;
 int rc=ice_aft_v4(1,n,1,f,y,t,e,X,NULL,&u,&info);
 a.anchor*=10./d;
 af_objective(&a,b,AF_COMPLETE,&l);
 double H[]={l.h[0],0,l.h[3],l.h[4]};
 assert(af_solve(2,H,l.h+6,v,0));
 double I=l.h[8]-af_dot(2,l.h+6,v);
 af_result r={0}; int status=af_direct(&a,AF_COMPLETE,b,&r,NULL);
 printf("%d,%d,%d,%d,%.14g,%.0f,%.14g,%.14g,%.14g,%d,%d,%.14g,%.14g\n",f,d,sign,s,I,z.status,z.beta,z.p,z.d_eff,rc,status,r.beta,r.p_raw);
 }
}
"""
    after = list(csv.DictReader(compile_local(folder, source, "stress").splitlines()))
    check("5.separation", len(after)==8 and all(
        float(b["Iobs"]) < 0 and b["direct_status"]=="0"
        and 0 < float(b["direct_beta"])*int(b["sign"]) < math.inf
        and b["public_rc"]=="-3" for b in after),
        category="compiled_c99",
        cases=len(after), direct_after=[int(b["direct_status"]) for b in after],
        observed=[float(b["Iobs"]) for b in after])
    if ARCHIVE:
        before = [a for a in rows(AFT/"before.csv", ",") if a["events"]=="20"]
        keys = ("family", "events", "sign", "spread", "Iobs", "public_rc")
        check("5.separation_paired", len(before)==len(after)==8 and all(
            all(a[k]==b[k] for k in keys) and a["direct_status"]=="6"
            for a,b in zip(before,after)), category="archived_recount")
    bridge = compile_local(folder, r"""
#include "iceman_unified_v4.h"
#include "iceman_aft_v4.h"
void dets(int f, double z, double r, double *out){
    af_pair p = af_time(z,r,-log(r),1,f);
    double v[6]={0};
    af_block(v,1,1,z,r,1,f);
    out[0]=p.A*p.C-p.B*p.B;
    out[1]=v[0]*v[2]-v[1]*v[1];
}
int guard(int j, double *out){
    ice_cs_row rows[12]={0};
    c1_alignment m;
    double influence[12];
    for(int i=0;i<12;i++){
        rows[i].delta=i<7?-3:(j?8:9);
        rows[i].gamma[0]=rows[i].se=1;
        rows[i].cov[0]=j?.96:.6;
    }
    int rc=c1_irls(12,1,rows,1,&m,influence);
    out[0]=m.alpha[0]; out[1]=m.step; out[2]=m.fallback; out[3]=m.converged;
    return rc;
}
""", "guard", True)
    bridge.guard.argtypes = [I,P]
    bridge.dets.argtypes, bridge.dets.restype = [I,D,D,P], None
    for j in range(2):
        z = np.zeros(4)
        rc = bridge.guard(j, z)
        check(f"3.damped_{j}", rc==0 and z[1]<1e-12 and z[2]==1-j and z[3]==1
              and (j or abs(z[0]+3-5*1.345/7)<1e-11),
              category="compiled_c99",
              alpha=z[0], residual=z[1], fallback=bool(z[2]))
    for fam in (1,2):
        values = []
        for r,z in itertools.product((.125,1,8), (-6,-1,0,1,6)):
            out = np.empty(2)
            bridge.dets(fam,z,r,out)
            values.append(out/r**2)
        obs, expected = np.array(values).T
        if fam==1:
            absolute("5.normal_indefinite", obs, np.tile([-72,-2,0,-2,-72],3), 0, category="compiled_c99")
        constant = 2 if fam==1 else math.pi**2/6
        check(f"5.fisher_{fam}", np.min(expected)>0 and np.max(abs(expected-constant))<1e-14,
              category="compiled_c99",
              min_scaled_det=min(expected), entries=len(expected))

    # Event exposure -1, survivor exposure +1. Recentre the exposure
    # column on the events to avoid subtracting two large near-equal numbers.
    for family in ("normal","weibull"):
        path = []
        for slope in (0.,1.,2.,3.,4.):
            z = -2*slope
            if family=="normal":
                u = phi(z)/cdf(-z)
                k, c, scale = u*(u-z), 0., 2.
            else:
                k, c = math.exp(z), 1-np.euler_gamma
                scale = math.pi**2/6+c*c
            row = np.array([1,z,2])
            F = np.array([[1.,c,0.],[c,scale+1,0.],[0.,0.,0.]])+k*np.outer(row,row)
            path.append(F[2,2]-F[2,:2]@np.linalg.solve(F[:2,:2],F[:2,2]))
        check("5.Schur_"+family, all(x>0 for x in path)
              and path[-1]<.002*path[0], information=path)

    ctrl = tmp/"controls"
    native = ctrl/"native"
    native.mkdir(parents=True)
    for header in (REPO/"native").glob("*.h"):
        (native/header.name).write_bytes(header.read_bytes())
    test = (REPO/"tests/test_2c_san.c").read_text().replace("../native/", "native/")
    result = compile_local(ctrl, test, "controls")
    check("8.native_anchor", "empty mask passed" in result, category="compiled_c99")
    # Add a single incomplete non-control target to the same supplied design.
    probe = test.split("  double f[N];")[0].replace("  ice_cs_input in =",
            "  y[80*N]=NAN;\n  ice_cs_input in =")+"""
    printf("%.17g %.17g %.17g %.17g\\n", rows[80].nu, rows[80].measured[0],
           rows[81].measured[0], out[161]);
    free(rows);
    return 0;
}
"""
    before = list(map(float,compile_local(ctrl,probe,"selective").split()))
    path = ctrl/"native/iceman_csva_v3.h"
    gate = "double *bound = retention && retention[g] < 1 ? rows[g].measured : NULL;"
    body = path.read_text()
    if body.count(gate)!=1:
        raise RuntimeError("Check the measured-cell gate")
    path.write_text(body.replace(gate, "double *bound = rows[g].measured;"))
    after = list(map(float,compile_local(ctrl,probe,"unconditional").split()))
    check("4.selective_floor", before[0]==after[0]>0 and before[1]==before[2]==after[2]==0
          and after[1]>0 and after[3]>before[3]>0, category="compiled_c99", before=before, after=after,
          fields=["target_df","target_measured_variance","complete_measured_variance","target_se"])


def observed():
    # Intercept and contrast; leverage includes a separate missing block.
    X = np.array([[1.,-1.],[1.,1.]])
    index = np.repeat([0,1], [8,12])
    offset = 2.**30
    y = offset + np.array([-4,-3,-1,0,1,2,3,4, -5,-4,-3,-2,-1,0,1,2,3,4,5,6])/8
    mu = offset+np.array([.125,-.25])
    v = 1.25
    x = X[index]
    bread = np.linalg.inv(x.T@x/v+np.diag([3.,1.]))
    def hc2(h):
        return np.maximum(1e-8,1-np.maximum(0,h))
    residual = y-mu[index]
    scores = x*residual[:,None]/v
    constant = -.5*len(y)*math.log(2*math.pi*v)
    direct = [constant-residual@residual/(2*v), scores.sum(0), x.T@x/v,
              scores.T@scores, ((scores@bread[-1])**2/hc2(((x@bread)*x).sum(1)/v)).sum()]
    n = np.bincount(index)
    mean = np.array([y[index==i].mean() for i in range(2)])
    centred = np.array([sum((y[index==i]-mean[i])**2) for i in range(2)])
    ss = centred+n*(mean-mu)**2
    collapsed = [constant-ss.sum()/(2*v), X.T@(n*(mean-mu))/v,
                 X.T@(n[:,None]*X)/v, X.T@(ss[:,None]*X)/v**2,
                 ((X@bread[-1]/v)**2*ss/hc2(((X@bread)*X).sum(1)/v)).sum()]
    for label,a,b in zip(("logL","score","H","meat","HC2"),collapsed,direct,strict=True):
        absolute("7.observed_"+label,a,b,1e-14)
    raw = y@y-2*y@mu[index]+mu[index]@mu[index]
    check("7.cancellation",abs(raw-ss.sum())>1, raw=raw, centred=ss.sum())


LD = np.longdouble


def interpolate(fn, n):
    angle = np.arccos(LD(-1))*(np.arange(n,dtype=LD)+.5)/n
    transform = np.cos(np.outer(np.arange(n),angle))*2/n
    transform[0] *= .5
    return transform@fn(np.cos(angle))


def collapse():
    observed()
    slope, tau, cell, floor = .7, .35, .01, .08
    cdf_vec = np.vectorize(cdf, otypes=[float])
    def jet(a, mu, exact):
        if exact:
            den = math.sqrt(1+slope**2*(cell**2+tau**2))
            y,w = np.array([mu]),np.ones(1)
        else:
            den = math.sqrt(1+slope**2*cell**2)
            z,w = np.polynomial.hermite_e.hermegauss(16)
            y,w = mu+tau*z,w/math.sqrt(2*math.pi)
        z = (a[:,None]+slope*y)/den
        F = floor+(1-floor)*(cdf_vec(-z)@w)
        g = -(1-floor)*(slope/den)*(phi(z)@w)/F
        H = g*g-(1-floor)*(slope/den)**2*((z*phi(z))@w)/F
        return np.column_stack((np.log(F),g,H))
    grid = np.linspace(-3,3,101)
    absolute("7.Owen_GH16",jet(grid,.2,True),jet(grid,.2,False),1e-13)
    N,M,R = 50000,16,31
    t = np.random.default_rng(7118).uniform(-1,1,N)
    index = np.arange(N)
    arms = (index%2)
    missing = (index%5<3)
    x = np.array([[1.,-1.],[1.,1.]])
    H = x.T@np.diag(np.bincount(arms[~missing])/tau**2)@x
    pieces = []
    for j,mu in enumerate((-.2,.25)):
        u = t[(arms==j)&missing].astype(LD)
        def f(t, mu=mu):
            return jet(-1.3+.2*t,mu,True)
        direct = f(u)
        coef = interpolate(f,M)
        moments = np.polynomial.chebyshev.chebvander(u,R-1).sum(axis=0,dtype=LD)
        H += float(direct[:,2].sum())*np.outer(x[j],x[j])
        pieces.append((direct,coef,moments,f))
    bread = np.linalg.inv(H)
    full = np.zeros(3,dtype=LD)
    reduced = np.zeros_like(full)
    for j,(direct,coef,moments,f) in enumerate(pieces):
        sums = moments[:M]@coef
        absolute(f"7.arm{j}_logL_score_H",sums,direct.sum(0,dtype=LD),1e-12)
        i = np.arange(M)
        gram = (moments[i[:,None]+i]+moments[abs(i[:,None]-i)])/2
        meat = coef[:,1]@gram@coef[:,1]
        absolute(f"7.arm{j}_squared_score",meat,np.sum(direct[:,1]**2),1e-12)
        w, k = bread[-1]@x[j], x[j]@bread@x[j]
        def psi(values):
            return (w*values[:,1])**2/np.maximum(1e-8,1-np.maximum(0,k*values[:,2]))
        value = moments@interpolate(lambda t:psi(f(t)),R)
        absolute(f"7.arm{j}_HC2",value,psi(direct).sum(),1e-12)
        # Also check leverage weighting without the small squared contrast multiplier.
        unscaled = moments@interpolate(lambda t:psi(f(t))/w**2,R)
        absolute(f"7.arm{j}_HC2_unscaled",unscaled,(psi(direct)/w**2).sum(),1e-12)
        full += [direct[:,0].sum(), psi(direct).sum(), (psi(direct)/w**2).sum()]
        reduced += [sums[0], value, unscaled]
    absolute("7.total_logL", reduced[0], full[0], 1e-12)
    absolute("7.total_HC2", reduced[1:], full[1:], 1e-12)
    witnesses["collapse"] = dict(runs=N,missing=int(missing.sum()),M=M,R=R,
                                 alpha=[-1.5,-1.1],long_double_bits=np.finfo(LD).nmant+1)
    # Negative log non-detection at unit ceiling. On E_2 the imaginary
    # argument is at most 1.5, hence |Log(1+exp(2t))| <= 3 + pi/2.
    mesh = np.linspace(-1,1,4001,dtype=LD)
    fn = lambda t: -np.log1p(np.exp(2*t))
    orders = np.arange(4,17,2)
    errors = np.array([float(max(abs(fn(mesh)-np.polynomial.chebyshev.chebval(
                       mesh, interpolate(fn,int(n)))))) for n in orders])
    rate = -np.polyfit(orders,np.log(errors),1)[0]
    check("7.Bernstein_rate",rate>math.log(2) and np.all(np.diff(errors)<0)
          and np.all(errors<=4*(3+math.pi/2)*2.**(-orders)),
          orders=orders.tolist(),max_errors=errors.tolist(),log_rate=rate)
    # M roots annihilate T_M. A degree-index bound cannot use M unchanged
    # for arbitrarily large ellipse parameters.
    rho = 5.
    bad = 4*((rho**M+rho**(-M))/2)*rho**(-M)/(rho-1)
    T = np.eye(M+1)[-1]
    approx = interpolate(lambda t:np.polynomial.chebyshev.chebval(t,T),M)
    actual = float(abs(1-np.polynomial.chebyshev.chebval(1.,approx)))
    check("7.alias_index",bad<actual and abs(actual-1)<1e-12,
          claimed_upper=bad,endpoint_error=actual)


def alignment():
    local = np.random.default_rng(8118)
    X = np.array([[1.,-1.],[1.,-1.],[1.,1.],[1.,1.]])
    u = np.array([-1.,1.,-1.,1.])
    U,B = u+.5*X[:,1],u-.25*X[:,1]
    beta,gamma,delta,shift = np.arange(16).reshape(4,4)/8
    mean = lambda b,g,d: np.outer(X[:,1],b)+np.outer(U,g)+np.outer(B,d)
    first = mean(beta,gamma,delta)
    second = mean(beta-.75*shift,gamma+shift,delta-shift)
    bio_before = beta-.25*delta
    bio_after = beta-.75*shift-.25*(delta-shift)
    check("8.equivalence", np.array_equal(first,second)
          and np.array_equal(1/(1+np.exp(first)),1/(1+np.exp(second)))
          and np.array_equal(bio_after-bio_before,-.5*shift)
          and not np.array_equal(bio_before,bio_after),
          max_target_shift=max(abs(bio_after-bio_before)))
    for rows in (1,10,90,99):
        load = (np.arange(100)<rows).astype(float)
        d = 2*load
        fitted = (load@d)/(load@load)
        check(f"8.zero_leverage_{rows}", sum(load[rows:]**2)==0 and fitted==2
              and np.all(d-load*fitted==0) and np.any(d!=0))
    # Repeated independent control panels. Correct the loading measurement variance.
    errors = []
    for m in (64,256,1024,4096):
        g = np.where(np.arange(m)%2,1.,-1.)
        batch = []
        for _ in range(16):
            x = g+local.normal(scale=.2,size=(32,m))
            d = .6*g+local.normal(scale=.5,size=x.shape)
            batch.extend((x*d).sum(1)/((x*x).sum(1)-m*.04)-.6)
        errors.append(math.sqrt(m*np.mean(np.square(batch))))
    check("8.root_G0",all(.4<x<.65 for x in errors), panels_per_size=512,
          sizes=[64,256,1024,4096],scaled_rmse=errors)
    # A random inverse Gram can bias alignment even with an unbiased score.
    x = np.array([.75,1.25])
    ratios = [np.sum(a)/np.sum(np.square(a)-.0625)
              for a in itertools.product(x,repeat=3)]
    check("8.random_gram",abs(np.mean(ratios)-221/210)<1e-14,
          mean=float(np.mean(ratios)),truth=1)
    # Finite product distribution with correlated contrast and loading errors.
    # Alignment from four independent controls with exact unit loadings.
    signs = np.array(list(itertools.product((-1.,1.),repeat=6)))
    a = .5+.25*signs[:,:4].mean(1)
    d = 2+.5*signs[:,4]
    g = 1+.25*signs[:,4]+.5*signs[:,5]
    C = np.array([[.25,.125],[.125,.3125]])
    V = .25**2/4
    var = lambda t:C[0,0]-2*t*C[0,1]+t*t*C[1,1]
    truth = var(.5)+V*(1+C[1,1])
    plug = var(a)+V*(g*g+C[1,1])
    absolute("8.total_variance",[(d-a*g).mean(),(d-a*g).var(),plug.mean()],
             [1.5,truth,truth+2*V*C[1,1]],0)
    ix = local.integers(len(signs),size=100000)
    mc = (d-a*g)[ix].var()
    check("8.Monte_Carlo",abs(mc-truth)<.005,draws=len(ix),analytic=truth,
          variance=mc,expected_plugin=plug.mean(),trace_excess=2*V*C[1,1])
    leakage = []
    for m in (256,4096,65536):
        S = np.array([[m,.5*math.sqrt(m)],[.5*math.sqrt(m),2*math.sqrt(m)]])
        e,U = np.linalg.eigh(S)
        leakage.append(abs(U[1,-1]))
        check(f"8.cutoff_{m}",e[-1]/math.sqrt(m)<e[0]<e[-1]/m**.25<e[-1],
              noise=e[0],old=e[-1]/math.sqrt(m),new=e[-1]/m**.25,signal=e[-1])
    check("8.tilt",0<leakage[-1]<leakage[1]<leakage[0],leakage=leakage)
    Z = local.normal(size=(137,3))
    d = Z@np.array([.3,-.4,.8])+local.normal(size=len(Z))
    w = local.uniform(.5,1.5,len(Z))/len(Z)
    C = np.eye(4)*.08+.01
    s = Z.T@(w*d)-sum(w)*C[1:,0]
    S = Z.T@(w[:,None]*Z)-sum(w)*C[1:,1:]
    pre = w@(d*d-C[0,0])
    alpha = np.linalg.solve(S,s)
    e,U = np.linalg.eigh(S)
    for omega in (.6,1.):
        b = alpha*omega
        a = np.r_[1.,-b]
        post = w@((d-Z@b)**2-a@C@a)
        modes = (2*(b@U)*(s@U)-e*(b@U)**2)/pre
        absolute(f"8.energy_{omega}",pre-post,2*b@s-b@S@b,1e-14)
        absolute(f"8.modes_{omega}",sum(modes),1-post/pre,1e-14)
    absolute("8.Pythagoras",pre,post+alpha@S@alpha,1e-14)


def kinase(tmp):
    # Independently construct the equal-leverage CR2 scores. Check the
    # sharp case and the upper bound when responder effects vary.
    for responders in (1, 3, 8, 15):
        z = np.zeros(16)
        z[:responders] = 1
        for prior in (6, 12):
            bound = math.sqrt(responders*(15+prior)/(16-responders))
            def statistic(x):
                influence = (x-x.mean())/(16*math.sqrt(15/16))
                return x.mean()/math.sqrt(15*(influence@influence)/(15+prior))
            same(f"9.sharp_{responders}_{prior}", statistic(z), bound)
            check(f"9.unequal_{responders}_{prior}",
                  abs(statistic(z*np.arange(1,17))) <= bound+8*EPS)
    if not ARCHIVE:
        return
    for suffix,d0 in (("4",6.),("41",12.)):
        header = record(KIN/f"iceman_kinase_v{suffix}.h")
        code = '#include "'+header.name+'"\n'+r"""
double test(int r, double delta, double prior){
    enum {M=16};
    int st[M+1];
    double x[M],one[M],y[M],bg[M]={0};
    ik4_meta m={.hosts=M,.scale=1};
    PRIOR
    ik4_score s={0};
    for(int i=0;i<M;i++){
        st[i]=i; x[i]=1; one[i]=1+(i%2);
        y[i]=i<r?delta:0;
    }
    st[M]=M;
    ik4_contrast(M,st,&m,y,one,x,bg,&s);
    return s.ok?s.t:NAN;
}
"""
        so = compile_local(tmp,code.replace("PRIOR","m.d0=prior;" if suffix=="41" else ""),
                           "kinase"+suffix,True)
        so.test.argtypes,so.test.restype = [I,D,D],D
        M = 16
        for r in (1,3,8,15):
            bound = math.sqrt(r*(M-1+d0)/(M-r))
            ts = [so.test(r,delta,d0) for delta in (1,100,10000)]
            check(f"9.v{suffix}_r{r}",0<ts[0]<ts[1]<ts[2]<=bound
                  and 1-ts[2]/bound<1e-7 and so.test(r,-10000,d0)==-ts[2],
                  category="archived_recount",
                  hosts=M,responders=r,prior_df=d0,ceiling=bound,statistics=ts)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        build(Path(tmp))
        symbolic()
        calibration()
        dispersion()
        confounding()
        information()
        survival()
        quadrature()
        interference()
        supplements()
        if ARCHIVE:
            archived()
        sharpness()
        integration_checks(Path(tmp))
        collapse()
        alignment()
        kinase(Path(tmp))
    check("1.no_scipy",sys.modules.get("scipy") is None and
          not any(name.startswith("scipy.") for name in sys.modules),
          category="package_runtime")
    failed=[k for k,v in checks.items() if not v["pass_test"]]
    by_category=dict(sorted(Counter(v["category"] for v in checks.values()).items()))
    passed_by_category=dict(sorted(Counter(v["category"] for v in checks.values() if v["pass_test"]).items()))
    summary=dict(total=len(checks),passed=len(checks)-len(failed),failed=failed,
                 percent=100*(len(checks)-len(failed))/len(checks),
                 by_category=by_category,passed_by_category=passed_by_category)
    report=dict(summary=summary,version=iceman.__version__,
                source_sha256={str(f.relative_to(REPO)):hashlib.sha256(f.read_bytes()).hexdigest()
                    for subdir in ("native","iceman","tests")
                    for f in sorted((REPO/subdir).glob("*")) if f.suffix in (".h",".c",".py")},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source=str(REPO),archive_base=ARCHIVE,archive_sha256=files,
                python=sys.version.split()[0],numpy=np.__version__,environment=ENV,seed=180041,
                additional_seeds=dict(collapse=7118,alignment=8118),
                cflags="-std=c99 -O0 -fPIC -shared -fopenmp -ffp-contract=off",
                compiler=subprocess.check_output(["cc","--version"],text=True).splitlines()[0],
                scope="Finite witnesses, symbolic identities and archival recounts. Counterexamples pass when reproduced.",
                tolerance="Equality tests specify a scaled eps budget or absolute limit. Inequalities, stopping tests and bounds use their own conditions.",
                witnesses=witnesses,checks=checks)
    serial=json.dumps(report,allow_nan=False,indent=2,default=lambda x:x.item())+"\n"
    print(serial,end="")
    return int(bool(failed))


if __name__=="__main__":
    sys.exit(main())
