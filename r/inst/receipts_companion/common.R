# Numeric ledger check also covers non-selected BH entries and missing cells.
# This detects edits. It does not authenticate an untrusted script.
checksum <- function(values) {
    x <- as.double(unlist(values, use.names=FALSE))
    tag <- ifelse(is.na(x),1,ifelse(is.infinite(x),2+as.numeric(x<0),0))
    x[!is.finite(x) | x==0] <- 0
    a <- c(as.integer(writeBin(x,raw(),endian="little")),tag)
    c(length(x),sum(a),sum(a*(seq_along(a) %% 65521)))
}
check <- function(actual, expected, label) {
    stopifnot(length(actual)>0, length(actual)==length(expected),
              identical(dim(actual),dim(expected)))
    a <- as.numeric(actual)
    b <- as.numeric(expected)
    ok <- is.finite(a)
    if (!identical(ok,is.finite(b)) || !identical(is.na(a),is.na(b)) ||
        any(a[is.infinite(a)]!=b[is.infinite(a)])) stop(label," invalid missing values")
    err <- max(0,abs(a[ok]-b[ok]))
    if (err > tolerance) stop(sprintf("%s absolute error %.17g",label,err))
    errors[label] <<- err
}
errors <- numeric()
# Orthonormal Hermite rule for the standard normal measure.
gh <- function(k) {
    J <- matrix(0,k,k)
    J[row(J)==col(J)+1] <- sqrt(seq_len(k-1))
    e <- eigen(J+t(J),symmetric=TRUE)
    j <- order(e$values)
    list(x=e$values[j], w=e$vectors[1,j]^2)
}
student <- function(delta,se,df) {
    stat <- delta/se
    c(delta=delta,se=se,df=df,stat=stat,p=2*pt(-abs(stat),df))
}
