cat("Feature ",rawToChar(as.raw(feature_utf8)),"  |  cohort row ",protein_idx,
    " of ",length(p_all),"\n",sep="")
cat(sprintf("%-22s %22s %22s %11s\n","Quantity","ICEMAN","Base R","Abs. error"))
eligible <- is.finite(p_all)
stopifnot(eligible[protein_idx],all(p_all[eligible]>=0 & p_all[eligible]<=1))
bh <- function(x) p.adjust(x[eligible],"BH")[sum(eligible[seq_len(protein_idx)])]
