data <- read.csv("plots.csv")
full <- read.csv("full_reference.csv")
method_ids <- c("paper_original", "new")
method_names <- c("EP", "IF")
method_colors <- c(paper_original="#276593", new="#B24C36")
design_names <- c("Normal, mean 0", "Normal, mean 1", "Student t, df = 3", "Student t, df = 5")
modes <- c("unconditional", "conditional")
type_by_M <- c("20"="42", "50"="solid")
point_by_method <- list(paper_original=c("20"=2, "50"=17),
                        new=c("20"=1, "50"=16))
ink <- "#242424"
W <- 6.25

open_canvas <- function(path, height) {
    cairo_pdf(path, width=W, height=height, family="Times New Roman", pointsize=9)
    par(mar=rep(0,4), xaxs="i", yaxs="i", family="Times New Roman", col=ink,
        col.axis=ink, fg=ink)
    plot.new()
    plot.window(xlim=c(0,W), ylim=c(0,height))
}

curve_legend <- function(height) {
    xpos <- 5.46
    ypos <- height/2 + .48
    for (j in seq_along(method_ids)) {
        met <- method_ids[j]
        text(xpos-.01,ypos,method_names[j],adj=c(0,.5),cex=1.02)
        for (M in c("20","50")) {
            ypos <- ypos-.15
            segments(xpos,ypos,xpos+.19,ypos,col=method_colors[met],lty=type_by_M[M],lwd=.86)
            points(xpos+.095,ypos,pch=point_by_method[[met]][M],cex=.61,
                   lwd=.80,col=method_colors[met])
            text(xpos+.23,ypos,paste("M =",M),adj=c(0,.5),cex=.95)
        }
        ypos <- ypos-.23
    }
    segments(xpos,ypos,xpos+.19,ypos,col="#555555",lty="52",lwd=.85)
    text(xpos+.23,ypos,"Full data",adj=c(0,.5),cex=.95)
}

mse_plot <- function(model, dist) {
    z <- data[data$model==model & data$dist==dist,]
    by_mode <- lapply(modes, function(mode) sort(unique(z$case[z$mode==mode])))
    nrows <- sum(vapply(by_mode, function(ids) ceiling(length(ids)/2), numeric(1)))
    height <- if (nrows==4) 6.62 else 5.2
    open_canvas(paste0(model,"_",dist,".pdf"), height)
    curve_legend(height)
    top <- height-.02
    row_height <- (height-.24)/nrows
    used <- 0
    for (k in seq_along(modes)) {
        mode_data <- z[z$mode==modes[k],]
        refs <- full[full$mode==modes[k] & full$model==model & full$case %in% by_mode[[k]],]
        common_mse <- data$mse[data$model==model & data$mode==modes[k]]
        limits <- range(log10(c(common_mse,refs$full_mse[refs$full_mse>0])))
        pad <- diff(limits)*.075
        limits <- limits+c(-pad,pad)
        ticks <- pretty(limits,n=4)
        ticks <- ticks[ticks >= limits[1] & ticks <= limits[2]]
        ndigits <- ifelse(min(diff(ticks)) < .095, 2L, 1L)
        ids <- by_mode[[k]]
        for (i in seq_along(ids)) {
            ci <- ids[i]; di <- 1+(ci-1)%%4
            a <- mode_data[mode_data$case==ci,]
            row <- used+(i-1)%/%2; column <- (i-1)%%2
            yl <- top-(row+1)*row_height - ifelse(row==nrows-1,.20,0); yh <- top-row*row_height
            xl <- .025+column*2.67; xh <- xl+2.64
            par(fig=c(xl/W,xh/W,yl/height,yh/height), new=TRUE,
                mai=c(ifelse(row==nrows-1,.455,.255),.512,.19,.075),tcl=-.19,mgp=c(1.45,.31,0))
            plot.new()
            plot.window(xlim=c(810,5190),ylim=limits,xaxs="i",yaxs="i")
            axis(1,at=seq(1000,5000,1000),labels=format(seq(1000,5000,1000),big.mark=",",trim=TRUE),
                 lwd=0,lwd.ticks=.55,cex.axis=.91,las=1)
            axis(2,at=ticks,labels=formatC(ticks,format="f",digits=ndigits),
                 lwd=0,lwd.ticks=.55,cex.axis=.91,las=1)
            box(lwd=.65,col="#414141")
            if(row==nrows-1) mtext(expression(paste("Subsample size ",italic(r))),1,line=1.56,cex=1.0)
            ylabel <- if(k==1) expression(log[10]*"(unconditional MSE)") else expression(log[10]*"(conditional MSE)")
            mtext(ylabel,2,line=2.44,cex=.92)
            mtext(paste0("(",c("A","B")[k],di,") ", design_names[di]),3,adj=0,line=.23,cex=1.00)
            if (k==1) {
                reference <- refs$full_mse[refs$case==ci]
                stopifnot(length(reference)==1, is.finite(reference),reference>0)
                abline(h=log10(reference),col="#555555",lty="52",lwd=.85)
            }
            for (M in c("20","50")) {
                for (met in method_ids) {
                    d <- a[a$method==met & a$M==as.integer(M),]
                    d <- d[order(d$r),]
                    stopifnot(nrow(d)==5, all(d$r==seq(1000,5000,1000)))
                    lines(d$r,log10(d$mse),col=method_colors[met],lty=type_by_M[M],lwd=.95)
                    points(d$r,log10(d$mse),col=method_colors[met],
                           pch=point_by_method[[met]][M],cex=.64,lwd=.8)
                }
            }
        }
        used <- used+ceiling(length(ids)/2)
    }
    dev.off()
}

for (model in c("linear","logit","probit")) {
    for (dist in c("gamma","beta","geom")) mse_plot(model,dist)
}

timing_plot <- function() {
    d <- data[data$case %in% c(1,5,9) & data$dist=="gamma" & data$M==50,]
    tt <- merge(d[d$method=="new",],d[d$method=="paper_original",],
                by=c("mode","model","r"))
    tt$ratio <- tt$point_seconds_mean.x / tt$point_seconds_mean.y
    models <- c("linear","logit","probit")
    colors <- c("#276593","#B24C36","#39725F")
    H <- 2.0
    open_canvas("timing.pdf", H)
    for(j in seq_along(models)){
        y <- 1.17 - (j-1)*.18
        segments(5.42,y,5.61,y,col=colors[j],lty=c("solid","43","13")[j],lwd=.95)
        points(5.515,y,pch=c(16,2,0)[j],cex=.68,col=colors[j])
        text(5.66,y,c("Linear","Logistic","Probit")[j],adj=c(0,.5),cex=.95)
    }
    ticks <- pretty(range(tt$ratio),n=4)
    for(k in seq_along(modes)){
        x0 <- .025+(k-1)*2.67
        par(fig=c(x0/W,(x0+2.64)/W,0,1),new=TRUE,mai=c(.37,.485,.23,.08),
            mgp=c(1.5,.31,0),tcl=-.22)
        plot.new()
        plot.window(xlim=c(810,5190),ylim=range(ticks),xaxs="i",yaxs="i")
        axis(1,at=seq(1000,5000,1000),labels=format(seq(1000,5000,1000),big.mark=",",trim=TRUE),
             lwd=0,lwd.ticks=.55,cex.axis=.87)
        axis(2,at=ticks,labels=formatC(ticks,digits=2,format="f"),las=1,
             lwd=0,lwd.ticks=.55,cex.axis=.87)
        abline(h=1,col="#B8B8B8",lwd=.73)
        box(lwd=.65,col="#414141")
        mtext(expression(paste("Subsample size ",italic(r))),1,line=1.36,cex=.95)
        mtext("Mean computing time ratio",2,line=2.12,cex=.90)
        mtext(c("(A) Unconditional","(B) Conditional")[k],3,line=.28,adj=0,cex=1)
        for(j in seq_along(models)){
            u <- tt[tt$model==models[j] & tt$mode==modes[k],]
            u <- u[order(u$r),]
            lines(u$r,u$ratio,col=colors[j],lwd=1.0,lty=c("solid","43","13")[j])
            points(u$r,u$ratio,col=colors[j],pch=c(16,2,0)[j],cex=.69)
        }
    }
    dev.off()
}
timing_plot()

