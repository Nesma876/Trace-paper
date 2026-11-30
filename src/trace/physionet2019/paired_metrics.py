import numpy as np

HORIZONS = (1, 4, 12, 24, 48)
NATIVE = ("HR","MAP","Resp","O2Sat","Temp","Lactate","Creatinine")
FIELDS = ("n","abs","dn","da","dtruth","dtruth2","dpred","dpred2")


def sufficient(x,y,m,t,h):
    d=y.shape[-1]
    predict=np.where(x[t,2*d:]>=0,x[t,:d],0)
    observed=m[t+h]
    err=np.abs(predict-y[t+h])
    indices=t[:,None]+np.arange(1,h)
    pairs=m[indices] & m[indices+1]
    delta=(y[indices+1]-y[indices]).astype(np.float64)
    return np.stack((observed.sum(0),(err*observed).sum(0,dtype=np.float64),
                     pairs.sum((0,1)),(np.abs(delta)*pairs).sum((0,1)),
                     (delta*pairs).sum((0,1)),(delta**2*pairs).sum((0,1))))


def chunk(statistics,flow,i,x,y,m):
    for h_i,h in enumerate(HORIZONS):
        for s,need in enumerate((max(h,4),48)):
            t=np.arange(3,max(3,len(y)-need))
            flow[s,h_i,i]=len(t)
            statistics[s,h_i,i,:,:6]=sufficient(x,y,m,t,h).T


def add_stats(result,p,y,m,owner):
    p=np.asarray(p,dtype=np.float64)
    pair=m[:,1:] & m[:,:-1]
    dy=np.diff(y,axis=1).astype(np.float64)
    dp=np.diff(p,axis=1).astype(np.float64)
    running=[np.cumsum(np.where(pair,v,0),axis=1,dtype=np.float64)
             for v in (pair,np.abs(dp-dy),dy,dy*dy,dp,dp*dp)]
    for k,h in enumerate(HORIZONS):
        active=m[:,h-1]
        values=[active,np.where(active,np.abs(p[:,h-1]-y[:,h-1]),0)]
        if h>1:
            values.extend(a[:,h-2] for a in running)
        for field,v in enumerate(values):
            np.add.at(result[k,:,:,field],owner,v)


def div(x,y):
    return np.divide(x,y,out=np.full(np.broadcast_shapes(np.shape(x),np.shape(y)),np.nan),where=np.asarray(y)>0)

def indicators(values,support,minimum):
    n,a,dn,da,dy,dy2,dp,dp2=np.moveaxis(values,-1,0)
    chosen=support & (n>=minimum)
    dynamic=chosen & (dn>=minimum)
    ref=div(dy2,dn)-div(dy,dn)**2
    pred=np.maximum(div(dp2,dn)-div(dp,dn)**2,0)
    ratio=dynamic & (ref>1e-12)
    mean=lambda a,keep: float(a[keep].mean()) if keep.any() else np.nan
    return dict(macro_mae=mean(div(a,n),chosen),dynamic_mae=mean(div(da,dn),dynamic),
                change_variance_ratio=mean(div(pred,ref),ratio),variables=int(chosen.sum()),
                dynamic_variables=int(dynamic.sum()),defined_ratios=int(ratio.sum()))

def bootstrap_deltas(learned,base,patient_draws,seed_draws,scope,h,support,native,labels,scales):
    rows=[]
    for label,c,e in (("state_mae",0,1),("dynamic_mae",2,3)):
        counts=base[:, :, c]
        active=counts.sum(1)>0
        totals=counts.sum(0)
        use=support & (totals>=100)
        if label=="dynamic_mae":
            use &= base[:,:,0].sum(0)>=100
        native_mask=np.isin(labels,NATIVE)&(totals>=2) if label=="state_mae" else np.zeros(len(labels),dtype=bool)
        columns=use|native_mask
        if not columns.any():
            continue
        weights=patient_draws[:,active].astype(np.float32)
        b=base[active][:,columns,e]
        d=learned[:,active][:,:,columns,e]-b
        denom=weights @ counts[active][:,columns].astype(np.float32)
        bs=weights @ b.astype(np.float32)
        forecast=np.stack([weights @ z.astype(np.float32) for z in d],axis=1)
        ds=np.take_along_axis(forecast,seed_draws[:,:,None],axis=1).mean(axis=1)
        point=div(d.sum(1).mean(0),totals[columns])
        baseline=div(b.sum(0),totals[columns])
        select=use[columns]
        valid=(denom[:,select]>0).all(1)
        if select.any():
            ci=np.quantile(div(ds[valid][:,select],denom[valid][:,select]).mean(1),[.025,.975]) if valid.any() else [np.nan]*2
            rows.append(dict(metric=label,scope=scope,horizon=h,difference=point[select].mean(),
                             persistence=baseline[select].mean(),relative_difference=(point[select].mean()/baseline[select].mean()
                             if baseline[select].mean()>0 else ""),ci_low=ci[0],ci_high=ci[1],
                             observations=int(totals[use].sum()),patients=int((counts[:,use].sum(1)>0).sum()),
                             variables=int(use.sum()),attempted=len(valid),finite=int(valid.sum()),
                             undefined=int((~valid).sum()),undefined_reason="fixed-support denominator zero" if not valid.all() else ""))
        if native and label=="state_mae":
            for j,var in enumerate(np.asarray(labels)[columns]):
                if var not in NATIVE:
                    continue
                valid=denom[:,j]>0
                if not valid.any():
                    continue
                full_j=labels.index(var)
                sd=scales[full_j]
                ci=np.quantile(ds[valid,j]/denom[valid,j]*sd,[.025,.975])
                native.append(dict(variable=var,horizon=h,scope=scope,patients=int((counts[:,full_j]>0).sum()),
                                   observations=int(totals[full_j]),persistence_mae=baseline[j]*sd,
                                   model_mae=(baseline[j]+point[j])*sd,difference=point[j]*sd,
                                   ci_low=ci[0],ci_high=ci[1],attempted=len(valid),finite=int(valid.sum()),
                                   undefined=int((~valid).sum())))
    return rows
