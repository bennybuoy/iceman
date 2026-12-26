library(iceman)
tmp <- tempfile(fileext=".tsv")
tab <- function(...) {
    writeLines(c(...),tmp)
    tmp
}
z <- iceman_read_diann(tab("Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity\tQ.Value\tRT",
    "B\tX\tb\t4\t.001\t4","B\tX\tb\t8\t.002\t2","A\tY\ta\t16\t.03\t1"))
stopifnot(z$Y[1]==3,z$rt==3,z$ion_qc==.001)
z <- iceman_read_diann(tab("Protein.Ids\tPrecursor.Id\tx\ty","Z\tz\t4\t0"))
stopifnot(z$Y[1]==2,is.na(z$Y[2]))
z <- iceman_read_maxquant(tab("Protein IDs\tIntensity x\tIntensity y\tReverse","X\t2\t4\t","Y\t3\t6\t+"))
stopifnot(nrow(z$Y)==1,z$Y[2]==2)
z <- iceman_read_fragpipe(tab("Protein\tx Intensity\tx MaxLFQ Intensity\tx Spectral Count",
    "X\t32\t64\t3","rev_Y\t8\t2\t1"),prefer_maxlfq=TRUE)
stopifnot(z$Y[1]==6,z$cell_spec_features$spectral_count==3)
z <- iceman_read_spectronaut(tab("R.FileName\tPG.ProteinGroups\tEG.PrecursorId\tEG.TotalQuantity\tF.FrgIon",
    "a\tx\tP\t4\tb","a\tx\tP\t16\ty"))
stopifnot(length(z$Y)==1,z$Y[1]==3)
z <- iceman_read_pd_tmt(tab("Proteins\tSequence\tPlex\tIsolation Interference [%]\tAbundance 126\tAbundance 127",
    "X\tA\tB\t12\t4\t8","X\tA\tC\t5\t4\t4"))
stopifnot(identical(z$plex_codes,c(0L,0L,1L,1L)),z$reporters[1,1]==4,is.na(z$Y[2,1]),
          z$isolation_interference[1]==.12)
unlink(tmp)
x <- seq(-2,3,length.out=41)
for (j in 1:10) {
    b <- iceman_ns_basis(x,j)
    a <- splines::ns(x,j)
    stopifnot(max(abs(qr.resid(qr(b),a)))<1e-13,max(abs(qr.resid(qr(a),b)))<1e-13)
}
set.seed(312)
y <- matrix(rnorm(1440,14,.4),120,12)
id <- rep(sprintf("p%02d",1:40),each=3)
colnames(y) <- paste0("s",1:12)
group <- rep(0:1,each=6)
x <- iceman_ns_basis(1:12)
z <- iceman_omnibus(y,x,protein_ids=id)
w <- iceman_omnibus(y,x,protein_ids=id,calibration_contrast=1:4)
stopifnot(identical(z,w),all(attr(z,"diagnostics")$df_rep==8))
if (requireNamespace("SummarizedExperiment",quietly=TRUE)) {
    se <- SummarizedExperiment::SummarizedExperiment(assays=list(log2=y),
        rowData=data.frame(protein_id=id,iota=rep(0,120)),
        colData=data.frame(group=group,plex=rep("one",12),row.names=colnames(y)))
    a <- iceman_from_se(se,"log2")
    stopifnot(identical(a$Y,y),identical(a$protein_ids,id),identical(a$colData$group,group),
              all(a$iota==0),all(a$plex_codes==0L))
    ref <- iceman_de(y,id,group=group)
    stopifnot(isTRUE(all.equal(ref,iceman_de_se(se,group=group))))
    message("Live SummarizedExperiment round trip passed")
    if (requireNamespace("QFeatures",quietly=TRUE)) {
        qf <- QFeatures::QFeatures(list(ions=se))
        a2 <- iceman_from_qfeatures(qf,"ions")
        stopifnot(identical(a2$Y,y),identical(a2$protein_ids,id),
                  identical(a2$iota,a$iota),identical(a2$plex_codes,a$plex_codes),
                  isTRUE(all.equal(ref,iceman_de_qfeatures(qf,group=group))))
        message("Live QFeatures round trip passed")
    }
}
csv <- tempfile(fileext=".csv")
writeLines(c("Protein.Group,Precursor.Id,Precursor.Quantity,Run,Q.Value",
             "P,002,16,b,0.01","P,002,32,a,0.01"),csv)
z <- iceman_read_diann(csv)
stopifnot(identical(z$precursor_ids,"002"),identical(as.double(z$Y),c(5,4)))
unlink(csv)
ab <- tempfile(pattern="abundance_",fileext=".tsv")
writeLines(c("Protein ID\tGene\tcase\tcontrol","P\tG\t16\t8"),ab)
z <- iceman_read_fragpipe(ab)
stopifnot(identical(z$samples,c("case","control")),identical(as.double(z$Y),c(4,3)))
unlink(ab)

# OrthoMulti keeps the directional ranking but counts the unweighted p tail.
# This panel gives different budgets even after applying the common cap.
set.seed(162)
id <- rep(1:240,each=3)
x <- diag(3)[rep(1:3,each=4),]
mu <- matrix(rnorm(240*12,18,.15),240)
mu[1:36,5:8] <- mu[1:36,5:8]+1
mu[1:64,9:12] <- mu[1:64,9:12]+.5
y <- mu[id,]+matrix(rnorm(720*12,0,.08),720)
for (mode in c("on","off")) {
    fit <- iceman_de(y,id,design_matrix=x,contrast=c(-1,1,0),ortho_multi=mode)
    p <- fit$p_bh
    w <- fit$w_dcov
    cap <- fit$null_budget_cap[1]
    budget <- function(mass) min(cap,max(1,length(p)/max(2*mass,.6*length(p))))
    unweighted <- budget(1+sum(p>.5))
    weighted <- budget(max(w)+sum(w[p>.5]))
    expected <- if (mode=="on") unweighted else weighted
    stopifnot(attr(fit,"diag")$ortho_multi == (mode=="on"),
              ("unweighted_storey" %in% names(fit)) == (mode=="on"),
              abs(unweighted-weighted)>1e-3,
              max(abs(stats::p.adjust(fit$p_dcov,"BH")/expected-fit$q_dcov))<1e-13)
}

# Identifiers, reporter units and repeated channels survive text import.
tmp <- tempfile(fileext=".tsv")
reject <- function(expr, pattern) {
    msg <- tryCatch({ force(expr); "" }, error=conditionMessage)
    stopifnot(grepl(pattern,msg))
}
z <- iceman_read_diann(tab("Run\tProtein.Group\tPrecursor.Id\tPrecursor.Quantity",
    "a\t001\t01\t8","a\t001\t1\t16","a\t1\t1\t32"))
stopifnot(identical(z$protein_ids,c("001","001","1")),identical(z$precursor_ids,c("01","1","1")))
reject(iceman_read_diann(tab("Protein.Group\tPrecursor.Id\tb1/run.raw\tb2/run.raw",
    "P\tp\t8\t16")), "distinct")
head_pd <- "Proteins\tPlex\tAbundance 126\tAbundance 127"
rows_pd <- c("001\tA\t4\t8","1\tB\t16\t32")
z <- iceman_read_pd_tmt(tab(head_pd,rows_pd))
stopifnot(identical(z$plex_codes,c(0L,0L,1L,1L)),identical(dim(z$Y),c(2L,4L)),
          identical(as.double(z$Y),c(2,NA,3,NA,NA,4,NA,5)))
for (blank in c("NA","  ",""))
    reject(iceman_read_pd_tmt(tab(head_pd,rows_pd,paste0("Q\t",blank,"\t4\t4"))),"Plex")
reject(iceman_read_pd_tmt(tab(head_pd,rows_pd),c("x"," ")), "non-missing")
reject(iceman_read_pd_tmt(tab(head_pd,"P\tA\t4\t8","P\tA:B\t4\t8"),c("B:x","x")), "distinct")
for (percent in c(TRUE,FALSE)) {
    values <- if (percent) c("0.5%","0.8%") else c("0.5","0.8")
    z <- iceman_read_pd_tmt(tab("Proteins\tIsolation.Interference\tAbundance 126",
        paste("P",c(values,"Inf","-Inf"),"8",sep="\t")))
    stopifnot(identical(z$isolation_interference,c(if (percent) c(.005,.008) else c(.5,.8),0,0)))
}
unlink(tmp)
tmp <- tempfile(pattern="abundance_",fileext=".tsv")
z <- iceman_read_fragpipe(tab("Protein ID\tPlex\trT\tMass\tProbability\tUnique Spectral Count\tcase\tcontrol",
    "P\t1\t10\t42\t1\t3\t8\t4"))
stopifnot(identical(z$samples,c("case","control")))
reject(iceman_read_fragpipe(tmp,c("case","case")), "distinct")
reject(iceman_read_fragpipe(tab("Protein ID\tannotation\tcase","P\ttext\t8")), "sample_cols")
stopifnot(iceman_read_fragpipe(tmp,"case")$Y[1]==3)
unlink(tmp)

# Scalar transforms at the Evosep rounding boundaries, including P40069.
vt <- c(0,0.002912035166648296,0.0911593604627239,0.0035609824670595393)
energy <- c(0,59.89729611082751,0.28397605913019014,0.5167606478104081)
stopifnot(identical(.Call("ice_log_covariate_c",vt,FALSE,PACKAGE="iceman"),log(pmax(vt,1e-5))),
          identical(.Call("ice_log_covariate_c",energy,TRUE,PACKAGE="iceman"),log1p(energy)))
anchors <- sin(seq_len(64))
stopifnot(identical(iceman:::.quant(anchors,c(.02,.98)),
                    quantile(anchors,c(.02,.98),type=7,names=FALSE)))
