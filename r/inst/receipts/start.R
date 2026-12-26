args <- commandArgs(FALSE)
file <- sub("^--file=", "", args[startsWith(args,"--file=")])
stopifnot(length(file)==1)
# Some Rscript builds escape spaces in --file before R sees the path.
if (!file.exists(file)) file <- gsub("~+~"," ",file,fixed=TRUE)
bytes <- readBin(file, "raw", file.size(file))
# Reject simple transcription errors before the full, slower digest.
if (length(bytes)<=102 || !identical(rawToChar(bytes[75:102]),
        sprintf("# Byte sum %016.0f\n",sum(as.numeric(bytes[-seq_len(102)]))))) {
    message("FAIL: byte sum mismatch")
    quit(status=1)
}
digest <- sha256(bytes[-seq_len(74)])
if (!identical(rawToChar(bytes[1:74]),paste0("# SHA256 ",digest,"\n"))) {
    message("FAIL: SHA256 mismatch")
    quit(status=1)
}
cat("SHA256 verified ",digest,"\n")
# Only the standard stats package is needed for distribution functions.
rowmat <- function(x,n) matrix(x,nrow=n,byrow=TRUE)
jacobi <- function(off) {
    n <- length(off)+1
    J <- matrix(0,n,n)
    J[cbind(1:(n-1),2:n)] <- off
    E <- eigen(J+t(J),symmetric=TRUE)
    list(x=E$values,w=E$vectors[1,]^2)
}
errors <- limits <- numeric()
check <- function(label,got,claimed,tol=1e-10) {
    stopifnot(length(got)==length(claimed), length(got)>0)
    for (j in seq_along(got)) {
        nm <- if (length(got)==1) label else sprintf("%s[%d]",label,j)
        err <- abs(got[j]-claimed[j])
        if (!is.finite(err)) err <- Inf
        cat(sprintf("%-22s %22.15g %22.15g %11.3g %s\n",nm,claimed[j],got[j],err,
                    if (err<=tol) "PASS" else "FAIL"))
        errors <<- c(errors,err)
        limits <<- c(limits,tol)
    }
}
