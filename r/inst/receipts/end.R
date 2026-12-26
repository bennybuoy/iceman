check("p",p,exp_p,tolerance)
stopifnot(identical(exp_p,p_all[protein_idx]))
p_all[protein_idx] <- p
check("q_bh",bh(p_all),exp_q_bh,tolerance)
ok <- all(errors<=limits)
cat(sprintf("ICEMAN_REPLAY status=%s max_abs=%.17g checks=%d\n",
            if (ok) "PASS" else "FAIL",max(errors),length(errors)))
quit(status=if (ok) 0 else 1)
