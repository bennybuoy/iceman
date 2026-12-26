if (exists("p_all",inherits=FALSE)) {
    stopifnot(all(is.finite(p_all)), all(p_all>=0 & p_all<=1),
              is.finite(answer["p"]), idx %in% seq_along(p_all))
    check(unname(answer["p"]),p_all[idx],"selected p")
    answer <- c(answer,q_bh=p.adjust(p_all,"BH")[idx])
}
stopifnot(length(answer)==length(claim),any(is.finite(answer)))
check(answer,claim,"output")
print(answer,digits=16)
stopifnot(all(checksum(c(ledger, list(as.numeric(charToRaw(engine)), tolerance)))==seal))
cat(sprintf("PASS %s max_abs_diff=%.17g\n",engine,max(errors)))
