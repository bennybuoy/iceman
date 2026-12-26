# SHA-256 over the exact bytes after the first LF. Unsigned words are
# doubles. Split the bitwise operations to avoid R's NA integer sentinel.
sha256 <- function(bytes) {
    xor <- function(a,b) bitwXor(a %% 65536,b %% 65536) +
        65536*bitwXor(floor(a/65536),floor(b/65536))
    and <- function(a,b) bitwAnd(a %% 65536,b %% 65536) +
        65536*bitwAnd(floor(a/65536),floor(b/65536))
    rot <- function(x,n) floor(x/2^n) + (x %% 2^n)*2^(32-n)
    H <- c(0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19)
    K <- c(0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
           0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
           0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
           0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
           0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
           0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
           0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
           0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2)
    n <- length(bytes)
    msg <- c(as.numeric(bytes),128,numeric((55-n) %% 64),floor(8*n/256^(7:0)) %% 256)
    words <- drop(256^(3:0) %*% matrix(msg,4))
    W <- numeric(64)
    for (off in seq(0,length(words)-1,16)) {
        W[1:16] <- words[off+1:16]
        for (i in 17:64) {
            a <- W[i-15]
            b <- W[i-2]
            s <- xor(xor(rot(a,7),rot(a,18)),floor(a/8))
            t <- xor(xor(rot(b,17),rot(b,19)),floor(b/1024))
            W[i] <- (W[i-16]+s+W[i-7]+t) %% 2^32
        }
        x <- H
        for (i in 1:64) {
            a <- x[1]
            e <- x[5]
            choice <- xor(x[7],and(e,xor(x[6],x[7])))
            majority <- xor(and(a,x[2]),and(x[3],xor(a,x[2])))
            t1 <- x[8]+xor(xor(rot(e,6),rot(e,11)),rot(e,25))+choice+K[i]+W[i]
            t2 <- xor(xor(rot(a,2),rot(a,13)),rot(a,22))+majority
            x <- c((t1+t2) %% 2^32,x[1:3],(x[4]+t1) %% 2^32,x[5:7])
        }
        H <- (H+x) %% 2^32
    }
    paste(sprintf("%04x%04x",as.integer(floor(H/65536)),as.integer(H %% 65536)),collapse="")
}
