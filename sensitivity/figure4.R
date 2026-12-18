args=commandArgs(trailingOnly=TRUE)
design=read.csv(file.path(args[1],"certainty_design.csv"))
mse=read.csv(file.path(args[1],"paired_accuracy.csv"))
mse=subset(mse,mode=="conditional" & dist=="gamma" & M==50)
design=subset(design,mode=="conditional")
pdf(file.path(args[2],"certainty_precision.pdf"),width=7.1,height=6.8,useDingbats=FALSE)
layout(rbind(c(1,2),c(3,4),c(5,6),c(7,7)),heights=c(1,1,1,.22))
par(mar=c(2.65,3.45,1.55,.75),mgp=c(1.7,.45,0),tcl=-.23,cex=.83,family="Helvetica")
cols=c("#1D4E89","#BF4D1F","#18766C","#674596")
for (j in 1:3){
 for(k in 1:2){
  yl=if(k==1)c(0,.53) else c(.25,1.04)
  plot(NA,xlim=c(9,51),ylim=yl,axes=FALSE,xlab=if(j==3)"Sampling fraction (%)" else "",ylab=if(k==1)"Certainty share" else "Paired MSE ratio")
  at=if(k==1)seq(0,.5,.1) else c(.3,.5,.7,.9,1)
  abline(h=at,col="#E2E5E8",lwd=.7)
  abline(h=if(k==1).5 else 1,col="#777777",lty=3)
  axis(1,at=seq(10,50,10));axis(2,at=at,las=1);box(bty="l")
  title(paste(c("Linear","Logistic","Probit")[j],if(k==1)"|  Selected budget share" else "|  Conditional MSE"),adj=0,line=.45,cex.main=1)
  for(i in 1:4){
   dat=if(k==1)design else mse
   dat=dat[dat$case==(j-1)*4+i,];dat=dat[order(dat$r),]
   y=if(k==1)dat$median_share else dat$paired_MSE_ratio
   lines(dat$r/100,y,type="o",col=cols[i],pch=c(1,2,3,4)[i],lty=i,lwd=1.35,cex=.9)
  }
 }
}
par(mar=rep(0,4));plot.new();legend("center",c("Mean-zero normal","Nonzero-mean normal","Student t (3 df)","Student t (5 df)"),col=cols,pch=1:4,lty=1:4,horiz=TRUE,bty="n",cex=.93,x.intersp=.55)
dev.off()
