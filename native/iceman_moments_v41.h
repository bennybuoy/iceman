/* Private to iceman_ice.c. First-kind Chebyshev interpolation.
   Contract D^T c once per arm so subsequent node sums are linear. */
enum { ICE_M=16, ICE_R=31, ICE_ARMS=16 };
typedef struct {
    double *basis, mid, half, beta, floor;
    int *arm, na, count[ICE_ARMS];
    double row[ICE_ARMS], total[ICE_ARMS][ICE_R], all[ICE_ARMS][ICE_M];
    double x[ICE_M], z[ICE_R], d[ICE_M*ICE_M], e[ICE_R*ICE_R];
} ice_panel;

static void ice_dct(int m,double mid,double half,double *x,double *d) {
    for(int i=0;i<m;i++){
        long double t=3.141592653589793238462643383279502884L*(i+.5L)/m;
        x[i]=mid+half*(double)cosl(t);
        for(int j=0;j<m;j++) d[i*m+j]=(double)((j?2:1)*cosl(t*j)/m);
    }
}
static void ice_contract(int m,const double *d,const double *c,double *w) {
    for(int i=0;i<m;i++) w[i]=ice_wb_dot(m,d+i*m,c);
}
static void ice_panel_free(ice_panel *t) {
    free(t->basis); free(t->arm);
    t->basis=NULL; t->arm=NULL;
}
static int ice_panel_init(ice_panel *t,int n,const double *a,const double *b,
                          const double *pi,const double *contrast) {
    *t=(ice_panel){0};
    if(n<129 || (size_t)n>SIZE_MAX/sizeof(double)/ICE_R ||
       !(b[0]>0 && isfinite(b[0]) && pi[0]>=1e-4 && pi[0]<=.35)) return 0;
    double lo=a[0],hi=a[0];
    for(int s=0;s<n;s++){
        if(!isfinite(a[s]) || b[s]!=b[0] || pi[s]!=pi[0]) return 0;
        if(a[s]<lo) lo=a[s];
        if(a[s]>hi) hi=a[s];
    }
    /* Wider panels or non-repeated designs retain the direct evaluator. */
    if(hi-lo>.6) return 0;
    t->arm=malloc((size_t)n*sizeof(int));
    t->basis=malloc((size_t)n*ICE_R*sizeof(double));
    if(!t->basis || !t->arm){ice_panel_free(t);return 0;}
    t->mid=lo+(hi-lo)*.5; t->half=(hi-lo)*.5;
    t->beta=b[0]; t->floor=pi[0];
    ice_dct(ICE_M,t->mid,t->half,t->x,t->d);
    ice_dct(ICE_R,t->mid,t->half,t->z,t->e);
    for(int s=0;s<n;s++){
        double v=contrast ? contrast[s] : 0;
        int j=0;
        while(j<t->na && v!=t->row[j]) j++;
        if(j==ICE_ARMS){ice_panel_free(t);return 0;}
        if(j==t->na) t->row[t->na++]=v;
        t->arm[s]=j; t->count[j]++;
        double *p=t->basis+(size_t)s*ICE_R;
        p[0]=1; p[1]=t->half ? fmin(1.,fmax(-1.,(a[s]-t->mid)/t->half)) : 0;
        for(int r=2;r<ICE_R;r++) p[r]=2*p[1]*p[r-1]-p[r-2];
        for(int r=0;r<ICE_R;r++) t->total[j][r]+=p[r];
    }
    for(int j=0;j<t->na;j++) ice_contract(ICE_M,t->d,t->total[j],t->all[j]);
    return 1;
}

typedef struct {
    int n;
    double mean,ss,c[ICE_R],w[ICE_M],hc[ICE_R];
} ice_arm;
typedef struct {
    const ice_panel *t;
    ice_arm arm[ICE_ARMS];
    int single, ordered, direct, npart, *partial;
    double *cache;
    double origin, q, xy[2], xx[4], *res, *affine;
} ice_summary;

/* y is centred at the starting intercept before the Woodbury products.
   Store the residual score and affine conditional means in unused fit
   scratch. No inverse applications are needed at trial coefficients. */
static int ice_summarise(ice_summary *f,const ice_panel *t,ice_wb_Dual *dual,
        int n,int k,int no,const int *idx,const int *pos,const double *y,
        const double *ions,const double *sig,const double *px,double tau,
        double origin,double *tmp,double *res,double *affine,int *partial) {
    if(!t->basis || k<1 || k>8 || !(tau>0) || (k>1 && t->half>.25)) return 0;
    for(int i=0;i<k;i++){
        const double *r=sig+(size_t)i*n;
        for(int s=1;s<n;s++) if(r[s]!=r[0]) return 0;
    }
    *f=(ice_summary){.t=t,.single=k==1 && !dual->r && !dual->blocks,
        .origin=origin,.partial=partial,.res=res,.affine=affine};
    long double sums[ICE_ARMS]={0}, ss[ICE_ARMS]={0};
    for(int j=0;j<no;j++){
        int s=idx[j], a=t->arm[s], complete=1;
        for(int i=0;i<k;i++) complete &= isfinite(ions[(size_t)i*n+s])!=0;
        if(!complete) partial[f->npart++]=j;
        if(dual->d[j]!=1/tau || !complete) f->single=0;
        f->arm[a].n++; sums[a]+=y[s];
    }
    for(int a=0;a<t->na;a++) if(f->arm[a].n)
        f->arm[a].mean=(double)(sums[a]/f->arm[a].n);
    int nm=0;
    for(int s=0;s<n;s++){
        int a=t->arm[s], observed=pos[s]>=0;
        ice_arm *u=f->arm+a;
        if(f->single && !observed) partial[nm++]=s;
        if(f->single && observed){
            double diff=y[s]-u->mean;
            ss[a]+=diff*diff;
        }
        if(observed==(u->n<t->count[a]-u->n)){
            const double *row=t->basis+(size_t)s*ICE_R;
            for(int r=0;r<ICE_R;r++) u->c[r]+=row[r];
        }
    }
    for(int a=0;a<t->na;a++){
        ice_arm *u=f->arm+a;
        u->ss=(double)ss[a];
        if(u->n<t->count[a]-u->n)
            for(int r=0;r<ICE_R;r++) u->c[r]=t->total[a][r]-u->c[r];
        ice_contract(ICE_M,t->d,u->c,u->w);
        ice_contract(ICE_R,t->e,u->c,u->hc);
    }
    if(f->single) return 1;
    for(int j=0;j<no;j++) tmp[j]=y[idx[j]]-origin;
    ice_wb_apply(dual,tmp,res);
    f->q=ice_wb_dot(no,tmp,res);
    long double xy[2]={0},xx[4]={0};
    for(int j=0;j<no;j++){
        double v=t->row[t->arm[idx[j]]];
        xy[0]+=res[j]; xy[1]+=v*res[j];
        xx[0]+=px[j]; xx[1]+=px[no+j];
        xx[2]+=v*px[j]; xx[3]+=v*px[no+j];
        affine[3*j]=origin+tau*res[j];
        affine[3*j+1]=1-tau*px[j]; affine[3*j+2]=v-tau*px[no+j];
    }
    for(int j=0;j<2;j++) f->xy[j]=(double)xy[j];
    for(int j=0;j<4;j++) f->xx[j]=(double)xx[j];
    return 1;
}

/* With long serial sums, even a correctly rounded integral can give
   a different likelihood ratio after subtraction. Reproduce run order
   for the final likelihoods and sensitive likelihood ratios. */
static double ice_ordered(const ice_summary *f,const ice_quad *rule,
        const double *b,int no,const int *idx,int n,const double *y,double tau,
        double constant,const double *a,double alpha,double sig,double ridge,
        double *g,double *H,const double *nodes,const double *lw) {
    const ice_panel *t=f->t;
    double mu[ICE_ARMS],beta=t->beta,pi=t->floor;
    double precision=1/tau,q=0,err=0,g0=0,g1=0,h0=0,h1=0,h2=0;
    for(int j=0;j<t->na;j++) mu[j]=b[0]+t->row[j]*b[1];
    for(int j=0;j<no;j++){
        int s=idx[j], arm=t->arm[s];
        double d=y[s]-mu[arm],v=d*precision;
        double u=d*v-err, z=q+u;
        err=(z-q)-u; q=z;
        if(g){
            double x=t->row[arm];
            g0+=v; g1+=x*v;
            h0+=precision; h1+=x*precision; h2+=x*(x*precision);
        }
    }
    double ll=constant-.5*q;
    if(!(sig>1e-12 && isfinite(sig))) sig=1e-4;
    double den=sqrt(1+beta*beta*sig),tb=beta/den,sd=sqrt(tau),scale=sqrt(1+tb*tb*tau);
    double slope=tb/scale;
    int use_analytic = (rule && rule->normal_rule && fabs(tb)*sd <= 0.45);
    for(int j=0;j<n-no;j++){
        int s=f->partial[j],arm=t->arm[s];
        double term, gc, hc;
        if (use_analytic) {
            double z=(a[s]/den+tb*(alpha+mu[arm]))/scale,pdf;
            double prob=pi+(1-pi)*ice_survival(rule,z,&pdf);
            double r=(1-pi)*pdf/prob;
            term=log(prob); gc=-slope*r; hc=slope*slope*r*(r-z);
        } else {
            double missing=NAN;
            eval_term2_pooled_c(NULL,0,mu[arm],tau,0,&missing,NULL,&alpha,NULL,
                &sig,1,0,1,0,a[s],beta,pi,0,1,nodes,lw,16,1,&term,&gc,&hc);
        }
        ll+=term;
        if(g){
            double x=t->row[arm];
            g0+=gc;g1+=x*gc;h0+=hc;h1+=x*hc;h2+=hc*x*x;
        }
    }
    if(g){
        g[0]=g0; g[1]=g1-ridge*b[1];
        H[0]=h0; H[1]=H[2]=h1; H[3]=h2+ridge;
    }
    return ll-.5*ridge*b[1]*b[1];
}

/* Return NaN to request the direct evaluator before writing run scores.
   Fully missing nodes have the same pooled parameters for every run. */
static double ice_moment_fit(const ice_summary *f,const ice_quad *rule,
        const double *b,int no,const int *idx,const double *px,const double *y,double tau,
        double constant,const double *vp,const double *ions,const double *alpha,
        const double *sig,int k,int n,int asc,double rho,const double *a,
        const double *nodes,const double *lw,double ridge,double *g,double *h,
        ortho_info *extra) {
    const ice_panel *t=f->t;
    double beta=t->beta, pi=t->floor, mu[ICE_ARMS], tb[8], scale[8];
    int use[8];
    for(int j=0;j<t->na;j++) mu[j]=b[0]+t->row[j]*b[1];
    for(int i=0;i<k;i++){
        double v=sig[(size_t)i*n];
        if(!(v>1e-12 && isfinite(v))) v=1e-4;
        scale[i]=1/sqrt(1+beta*beta*v); tb[i]=beta*scale[i]; use[i]=i;
        if(!asc) continue;
        double logp=0, d=1/sqrt(1+beta*beta*(v+tau));
        for(int j=0;j<t->na;j++){
            double offset=beta*(alpha[i]+mu[j]);
            for(int r=0;r<ICE_M;r++){
                double pdf,z=(t->x[r]+offset)*d;
                logp+=t->all[j][r]*log(pi+(1-pi)*ice_survival(rule,z,&pdf));
            }
        }
        if(!(logp < -60.00000001)) return NAN;
    }
    if(f->ordered && !extra && g && h)
        return ice_ordered(f,rule,b,no,idx,n,y,tau,constant,a,alpha[0],sig[0],ridge,g,h,nodes,lw);
    double ll=constant-.5*ridge*b[1]*b[1], sand=0;
    double grad[2]={0,-ridge*b[1]}, H[4]={0,0,0,ridge};
    double db=b[0]-f->origin;
    if(!f->single){
        double q=f->q;
        for(int l=0;l<2;l++){
            double m=f->xx[2*l]*db+f->xx[2*l+1]*b[1];
            grad[l]+=f->xy[l]-m;
            q+=(l?b[1]:db)*(m-2*f->xy[l]);
        }
        if(!(q>=0)) return NAN;
        ll-=.5*q;
        for(int l=0;l<4;l++) H[l]+=f->xx[l];
    }
    for(int j=0;j<t->na;j++){
        const ice_arm *u=f->arm+j;
        double x=t->row[j], w=0, leverage=0, score=0, info=0;
        if(extra){
            const double *v=extra->inv;
            w=v[2]+v[3]*x;
            leverage=v[0]+v[1]*x+x*w;
        }
        if(f->single){
            double d=u->mean-mu[j], q=u->ss+u->n*d*d;
            ll-=.5*q/tau; score=u->n*d/tau; info=u->n/tau;
            if(extra) sand+=w*w*q/(tau*tau*fmax(1e-8,1-fmax(0,leverage/tau)));
        }
        if(u->c[0]>0){
            double mn=INFINITY,mx=-INFINITY, sm=0;
            int m=extra?ICE_R:ICE_M;
            for(int r=0;r<m;r++){
                double aa=extra?t->z[r]:t->x[r], ta[8], l,gc,hc;
                for(int i=0;i<k;i++) ta[i]=aa*scale[i];
                if(!ice_product16(rule,mu[j],tau,alpha,use,k,ta,tb,pi,nodes,&l,&gc,&hc,rho))
                    return NAN;
                double wt=extra?u->hc[r]:u->w[r];
                ll+=wt*l; score+=wt*gc; info+=wt*hc;
                if(extra){
                    mn=fmin(mn,hc); mx=fmax(mx,hc);
                    sm+=wt*w*w*gc*gc/fmax(1e-8,1-fmax(0,leverage*hc));
                }
            }
            if(extra && ((mn<=0 && mx>0) || leverage*mx>=1-1e-8 || !(sm>=0))) return NAN;
            sand+=sm;
        }
        grad[0]+=score; grad[1]+=score*x;
        H[0]+=info; H[1]+=info*x; H[2]+=info*x; H[3]+=info*x*x;
    }
    if(extra && !f->single) for(int j=0;j<no;j++){
        double x[2]={1,t->row[t->arm[idx[j]]]}, hx[2]={px[j],px[no+j]};
        ortho_meat(extra,idx[j],x,hx,f->res[j]-db*hx[0]-b[1]*hx[1]);
    }
    for(int l=0;l<f->npart;l++){
        int j=f->partial[l],s=idx[j];
        const double *row=f->affine+3*j;
        double c=row[0]+row[1]*db+row[2]*b[1],v,gc,hc;
        double *slot=f->cache ? f->cache+4u*(size_t)s : NULL;
        if(slot && slot[0]==c){
            v=slot[1];gc=slot[2];hc=slot[3];
        } else {
            int m=0;
            double ta[8];
            for(int i=0;i<k;i++) if(!isfinite(ions[(size_t)i*n+s])){
                use[m++]=i;
                ta[i]=a[s]*scale[i];
            }
            if(!ice_product16(rule,c,vp[j],alpha,use,m,ta,tb,pi,nodes,&v,&gc,&hc,rho))
                eval_term2_pooled_c(NULL,0,c,vp[j],1,ions,NULL,alpha,NULL,sig,k,s,n,
                               rho,a[s],beta,pi,0,1,nodes,lw,16,1,&v,&gc,&hc);
            if(slot){slot[0]=c;slot[1]=v;slot[2]=gc;slot[3]=hc;}
        }
        ll+=v;
        if(extra){
            double hx[2]={row[1]*hc,row[2]*hc};
            ortho_meat(extra,s,row+1,hx,gc);
        }
        grad[0]+=gc*row[1]; grad[1]+=gc*row[2];
        H[0]+=hc*row[1]*row[1]; H[1]+=hc*row[1]*row[2];
        H[2]+=hc*row[2]*row[1]; H[3]+=hc*row[2]*row[2];
    }
    if(extra){extra->sand=sand;extra->collapsed=f->single;}
    if(g) memcpy(g,grad,sizeof grad);
    if(h) memcpy(h,H,sizeof H);
    return ll;
}
