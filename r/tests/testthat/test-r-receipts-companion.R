companion_cases <- function() {
    set.seed(701)
    n <- 24L
    ids <- rep(1:6,each=4)
    x <- cbind(1,rep(c(-.75,-.25,.25,.75),6))
    contrast <- c(0,1)
    noise <- function(k,n,sd=1) matrix(rnorm(k*n,sd=sd),k,n)
    Y <- 1+noise(40,6,.55)[,ids]+noise(40,n,.45)+rep(.4*x[,2],each=40)
    Y[Y<=0 | matrix(runif(length(Y)),40)<.11] <- NA
    P <- Y[rep(1:40,each=3),]+noise(120,n,.23)+rnorm(120,sd=.3)
    P[2,2] <- NA
    host <- 14+noise(60,n,.6)
    site <- 14+.4*host+noise(60,n,.5)
    site[1,3] <- host[1,5] <- NA
    T <- 2^(9+noise(100,6,.1)+outer(rnorm(100,sd=.25),c(1,-1,1,-1,1,-1)))
    T[1,3] <- NA
    bridge <- 10+noise(30,n,.6)+noise(30,4)[,rep(1:4,each=6)]
    bridge[1,c(1:6,9)] <- NA
    jobs <- list(
        lmm=list(Y[1:5,],cbind(1,ids%%2,x[,2]),ids),
        glmm=list(Y,x,contrast,ids,dpc=c(-.2,1,.94)),
        glmm_precursor=list(P,rep(1:40,each=3),x,contrast,ids),
        omnibus=list(Y,seq_len(n),spline_df=3,dpc=c(-.2,1,.04)),
        ptm=list(site,1:60,(1:n)%%2,Y_global=host,global_protein_ids=1:60,host_protein_ids=1:60),
        tmt=list(T,rep(1:20,each=5),rep(1:50,each=2),rep(c(.1,.25,.6,.99,.1),20),kappa=.95),
        bridge_tmt=list(bridge,cbind(1,0:(n-1)%%2),contrast,rep(1:4,each=6),1:n%%6==0))
    jobs
}

test_that("all companion receipts replay offline and reject independent edits", {
    jobs <- companion_cases()
    for (name in names(jobs)) {
        script <- do.call(render_companion_r_receipt,c(list(engine=name),jobs[[name]]))
        directory <- Sys.getenv("ICEMAN_RECEIPT_DIR")
        if (nzchar(directory)) writeLines(script,file.path(directory,paste0("r_",name,".R")))
        expect_false(grepl(".Call(",script,fixed=TRUE))
        output <- verify_companion_r_receipt(script)
        expect_match(output,paste("PASS",name))
        raw <- switch(name,lmm="y",glmm="y",ptm="S","Y")
        edits <- c(sprintf("%s[which(is.finite(%s))[1]] <- 99",raw,raw),
                   "claim[1] <- claim[1]+.25")
        if (name!="tmt") edits <- c(edits,"p_all[length(p_all)] <- p_all[length(p_all)]/2+.123")
        for (edit in edits) {
            changed <- sub("ledger <-",paste0(edit,"\nledger <-"),script,fixed=TRUE)
            expect_error(verify_companion_r_receipt(changed),"Error")
        }
    }
})
