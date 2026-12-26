tech <- numeric(length(y))
ions <- lapply(y,function(a) if (is.na(a)) matrix(c(0,0,1),1))
