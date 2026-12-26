/* Reuse independent slots for the life of one parallel region. Reserving
   a larger slot cannot invalidate a pointer returned for another slot. */
typedef struct { void *ptr; size_t cap; } ice_slot;
static void *ice_reserve(ice_slot *p,size_t bytes,int clear) {
    if(p->cap<bytes){
        void *v=realloc(p->ptr,bytes);
        if(!v) return NULL;
        p->ptr=v; p->cap=bytes;
    }
    if(clear) memset(p->ptr,0,bytes);
    return p->ptr;
}

/* Profile a run exactly. Its score is sum d_i clip(z_i-eta,-h_i,h_i).
   Newton is usually one step from the previous solution. A bracket
   handles intervals where every ion is clipped, including flat minima. */
static double ice_location(int m,const double *z,const double *d,const double *h,double x) {
    if(m==1) return z[0];
    double lo=-INFINITY,hi=INFINITY;
    for(int it=0;it<80;it++){
        double g=0,dd=0,left=INFINITY,right=-INFINITY;
        for(int i=0;i<m;i++){
            double r=z[i]-x;
            if(r>h[i]){
                g+=d[i]*h[i];
                if(z[i]-h[i]<left) left=z[i]-h[i];
            } else if(r < -h[i]){
                g-=d[i]*h[i];
                if(z[i]+h[i]>right) right=z[i]+h[i];
            } else {g+=d[i]*r;dd+=d[i];}
        }
        if(g==0) break;
        if(g>0) lo=x; else hi=x;
        double next=dd>0 ? x+g/dd : (g>0 ? left : right);
        if(fabs(next-x)<=2*DBL_EPSILON*(1+fabs(x))) {
            if(dd>0) return next;
            next=nextafter(x,g>0?INFINITY:-INFINITY);
        }
        if(!(next>lo && next<hi)) next=.5*(lo+hi);
        if(next==x) break;
        x=next;
    }
    return x;
}
typedef struct {
    double A[256],g[16],scale;
    long double loss;
} ice_system;

/* In the profile, the run score vanishes. The Schur complement is
   accumulated as pairwise differences, avoiding diagonal cancellation.
   The clipped tails contribute to the gradient, never to Newton curvature. */
static int ice_profile(int k,int n,const double *y,const double *base,const double *inv,
        const double *p,double shift,double lam,double cutoff,const double *a,
        const double *start,double *eta,double *weights,int irls,ice_system *sys) {
    *sys=(ice_system){0};
    long double score[16]={0};
    for(int j=0;j<n;j++){
        double z[16],d[16],h[16];
        int id[16],m=0;
        for(int i=0;i<k;i++){
            size_t t=(size_t)i*n+j;
            if(base[t]<=0) continue;
            id[m]=i;
            z[m]=(y[t]-a[i]-(1-p[i])*shift)/p[i];
            d[m]=base[t]*p[i]*p[i];
            h[m]=cutoff/(inv[t]*p[i]);
            m++;
        }
        if(!m) return 0;
        double x=ice_location(m,z,d,h,start[j]);
        if(!isfinite(x)) return 0;
        eta[j]=x;
        double den=0;
        for(int l=0;l<m;l++){
            int i=id[l];
            size_t t=(size_t)i*n+j;
            double r=z[l]-x, v=fabs(r);
            double frac=v<=h[l]?1.:h[l]/v;
            weights[t]=base[t]*frac;
            sys->scale+=d[l]*frac;
            score[i]+=d[l]*frac*r/p[i];
            sys->loss+=v<=h[l]? .5*d[l]*r*r : d[l]*h[l]*(v-.5*h[l]);
            d[l]*=irls ? frac : (v<=h[l]);
            den+=d[l];
        }
        if(den<=0) continue;
        for(int l=0;l<m;l++) for(int r=0;r<l;r++){
            int i=id[l],b=id[r];
            double u=d[l]*d[r]/den;
            sys->A[i*k+i]+=u/(p[i]*p[i]);
            sys->A[b*k+b]+=u/(p[b]*p[b]);
            sys->A[i*k+b]-=u/(p[i]*p[b]);
            sys->A[b*k+i]=sys->A[i*k+b];
        }
    }
    sys->scale=fmax(1,sys->scale/n);
    for(int i=0;i<k;i++){
        sys->loss+=.5*lam*a[i]*a[i];
        sys->g[i]=(double)score[i]-lam*a[i];
        sys->A[i*k+i]+=lam;
        if(lam==0) for(int j=0;j<k;j++) sys->A[i*k+j]+=sys->scale;
    }
    return isfinite(sys->loss);
}
static int ice_newton(int k,int n,const double *y,const double *base,const double *inv,
        const double *p,double shift,double lam,double cutoff,double *a,double *eta,
        double *weights,double *next) {
    if(k>16 || k<1 || !(cutoff>0)) return 0;
    double ps=0,as=0,upper[16]={0};
    for(int i=0;i<k;i++){ps+=p[i];as+=a[i];}
    if(!lam){
        for(int i=0;i<k;i++) a[i]-=p[i]*(as/ps);
        for(int j=0;j<n;j++) eta[j]+=as/ps;
    }
    for(int i=0;i<k;i++){
        upper[i]=lam;
        for(int j=0;j<n;j++) upper[i]+=base[(size_t)i*n+j];
    }
    ice_system cur,trial;
    if(!ice_profile(k,n,y,base,inv,p,shift,lam,cutoff,a,eta,eta,weights,0,&cur)) return 0;
    for(int it=0;it<40;it++){
        double err=0;
        for(int i=0;i<k;i++) err=fmax(err,fabs(cur.g[i])/cur.scale);
        if(err<=1e-11) return it+1;
        int accepted=0;
        for(int mm=0;mm<2 && !accepted;mm++){
            if(mm && !ice_profile(k,n,y,base,inv,p,shift,lam,cutoff,a,eta,eta,weights,1,&cur)) break;
            double step[16],b[16], dot=0;
            if(solve_small_sym(k,cur.A,cur.g,step)) continue;
            for(int i=0;i<k;i++) dot+=step[i]*cur.g[i];
            if(!(dot>0)) continue;
            for(double t=1;t>=.0009765625;t*=.5){
                for(int i=0;i<k;i++) b[i]=a[i]+t*step[i];
                if(!ice_profile(k,n,y,base,inv,p,shift,lam,cutoff,b,eta,next,weights,0,&trial)) continue;
                /* The convex profile is bounded above by holding eta
                   fixed. Along the trial direction its initial slope is
                   -dot and the fixed-eta curvature is at most bound.
                   Descent to u pays for any increase from u to t, which
                   is at most (t-u) times the final directional derivative.
                   Avoid subtracting nearly equal total losses. */
                double end=0,bound=0;
                for(int i=0;i<k;i++){
                    end+=step[i]*trial.g[i];
                    bound+=upper[i]*step[i]*step[i];
                }
                double u=fmin(t,dot/bound);
                int descent=u*(dot-.5*u*bound)>(t-u)*fmax(0,-end);
                if(trial.loss<cur.loss || (descent &&
                   fabsl(trial.loss-cur.loss)<=64*DBL_EPSILON*(1+cur.loss))){
                    memcpy(a,b,(size_t)k*sizeof(double));
                    memcpy(eta,next,(size_t)n*sizeof(double));
                    cur=trial; accepted=1; break;
                }
                if(!mm) break;
            }
        }
        if(!accepted) break;
    }
    /* Unresolved or singular system. Restore consistent MM weights. */
    ice_profile(k,n,y,base,inv,p,shift,lam,cutoff,a,eta,eta,weights,1,&cur);
    return 0;
}
