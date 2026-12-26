suppressPackageStartupMessages(library(iceman))
args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(98765)

# 1) iceman_de G=2000, M=6000, N=16
G <- 2000L; N <- 16L; k <- 3L; M <- G * k
pids <- rep(sprintf("P%04d", 1:G), each=k)
grp <- rep(0:1, each=8L)
Y <- matrix(rnorm(M * N, 21, 2), M, N) + rep(c(rep(0, 8), rep(0.8, 8)), each=M) * rep(c(rep(1, 300*k), rep(0, M-300*k)), N)
Y[runif(length(Y)) < 1/(1+exp(1.2*(Y-18.0)))] <- NaN
d1 <- iceman_de(Y, pids, grp=grp)

# 2) iceman_csva G=2000, N=32
Gc <- 2000L; Nc <- 32L
Xc <- cbind(1, rep(0:1, each=16L))
Zc <- matrix(rnorm(Nc*2, 0, 1.1), Nc, 2)
Yc <- matrix(rnorm(Gc*Nc, 21, 1.8), Gc, Nc) + matrix(rnorm(Gc*2), Gc, 2) %*% t(Zc)
Yc[runif(length(Yc)) < 0.12] <- NaN
d2 <- iceman_csva(Yc, Xc, c(0,1), mode="auto")$df

# 3) iceman_survival G=2000, N=100
Gs <- 2000L; Ns <- 100L
Ys <- matrix(rnorm(Gs*Ns, 20, 1.3), Gs, Ns)
ts <- rexp(Ns, 0.2) + 0.1
ss <- as.numeric(runif(Ns) < 0.65)
Xs <- cbind(1, rnorm(Ns))
d3 <- iceman_survival(Ys, ts, ss, X=Xs)

saveRDS(list(de=d1, csva=d2, surv=d3), file.path(out_dir, "res.rds"))
