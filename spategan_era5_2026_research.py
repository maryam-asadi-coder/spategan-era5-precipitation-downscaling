#!/usr/bin/env python3
"""SpateGAN-ERA5 Research Edition: spatiotemporal precipitation downscaling.

Inputs: ERA5 NetCDF + high-resolution reference NetCDF (e.g. GPM IMERG).
The first ERA5 variable must be precipitation. ERA5 is kept on its native
coarse grid; the Generator upsamples learned spatiotemporal features.

This is a research baseline, not a guarantee of skill. Verify units, temporal
accumulation windows, grid coverage, satellite biases and all assumptions.
It assumes regular rectilinear lat/lon grids covering the same domain.
"""
import argparse, json, math, random, time
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def seed_all(seed=42, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def normalize_ds(ds):
    rename = {}
    for old in ('latitude','Latitude','LATITUDE','y'):
        if old in ds.coords and 'lat' not in ds.coords: rename[old] = 'lat'; break
    for old in ('longitude','Longitude','LONGITUDE','x'):
        if old in ds.coords and 'lon' not in ds.coords: rename[old] = 'lon'; break
    if rename: ds = ds.rename(rename)
    for c in ('time','lat','lon'):
        if c not in ds.coords: raise ValueError(f'Missing coordinate: {c}')
    if float(ds.lon.max()) > 180: ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180)
    ds = ds.sortby('time').sortby('lat').sortby('lon')
    for c in ('time','lat','lon'):
        if ds.indexes[c].has_duplicates: raise ValueError(f'Duplicate {c} coordinates')
    return ds


def check_regular(a, name):
    d = np.diff(np.asarray(a, dtype=float))
    if len(d) < 1 or np.any(d <= 0) or not np.allclose(d, np.median(d), rtol=1e-3, atol=1e-5):
        raise ValueError(f'{name} must be a strictly increasing regular grid')


def load_pairs(args):
    era = normalize_ds(xr.open_dataset(args.era5))
    ref = normalize_ds(xr.open_dataset(args.reference))
    for v in args.era5_vars:
        if v not in era: raise KeyError(f'ERA5 variable {v!r} not found; available={list(era.data_vars)}')
    if args.reference_var not in ref: raise KeyError(f'Reference variable {args.reference_var!r} not found')
    era = era.where(era.time.dt.year == args.year, drop=True)
    ref = ref.where(ref.time.dt.year == args.year, drop=True)
    if era.sizes.get('time',0)==0 or ref.sizes.get('time',0)==0: raise ValueError(f'No records for year {args.year}')
    # Crop ERA5 to reference extent without interpolating away the coarse-grid information.
    if float(ref.lat.min()) < float(era.lat.min()) or float(ref.lat.max()) > float(era.lat.max()):
        raise ValueError('Reference latitude extent is outside ERA5 coverage')
    if float(ref.lon.min()) < float(era.lon.min()) or float(ref.lon.max()) > float(era.lon.max()):
        raise ValueError('Reference longitude extent is outside ERA5 coverage')
    era = era.sel(lat=slice(float(ref.lat.min()),float(ref.lat.max())), lon=slice(float(ref.lon.min()),float(ref.lon.max())))
    tol = np.timedelta64(int(args.time_tolerance_hours*60),'m')
    era = era.reindex(time=ref.time.values, method='nearest', tolerance=tol)
    # Keep only timestamps with at least one valid value in every requested predictor.
    valid_time = np.ones(era.sizes['time'], dtype=bool)
    for v in args.era5_vars:
        a = era[v].values
        valid_time &= np.isfinite(a).reshape(len(a),-1).any(axis=1)
    era = era.isel(time=np.where(valid_time)[0]); ref = ref.sel(time=era.time)
    if era.sizes['time'] < 10: raise ValueError('Fewer than 10 matched timestamps; check temporal frequency/tolerance')
    for a,n in ((era.lat.values,'ERA5 latitude'),(era.lon.values,'ERA5 longitude'),(ref.lat.values,'Reference latitude'),(ref.lon.values,'Reference longitude')): check_regular(a,n)
    xs=[]; xms=[]
    for i,v in enumerate(args.era5_vars):
        a=era[v].transpose('time','lat','lon').values.astype('float32')
        if i==0: a *= args.era5_precip_factor
        xs.append(a); xms.append(np.isfinite(a).astype('float32'))
    x=np.stack(xs,axis=1); xm=np.stack(xms,axis=1)
    y=ref[args.reference_var].transpose('time','lat','lon').values.astype('float32')[:,None] * args.reference_precip_factor
    ym=np.isfinite(y).astype('float32')
    coords={'time':ref.time.values,'era_lat':era.lat.values,'era_lon':era.lon.values,'lat':ref.lat.values,'lon':ref.lon.values}
    print(f'Data: T={len(x)}, ERA5={x.shape}, reference={y.shape}, target-valid={ym.mean():.3f}')
    print('IMPORTANT: confirm precipitation units and accumulation intervals manually.')
    return x,xm,y,ym,coords


class Normalizer:
    def __init__(self, n): self.n=n; self.stats=[]; self.target_scale=None
    def fit(self,x,xm,y,ym,end):
        for c in range(self.n):
            a=x[:end,c]; m=(xm[:end,c]>0)&np.isfinite(a); v=a[m]
            if not v.size: raise ValueError(f'No training values for input channel {c}')
            if c==0: self.stats.append({'kind':'log','scale':max(float(np.percentile(np.maximum(v,0),99.5)),1e-6)})
            else: self.stats.append({'kind':'zscore','mean':float(v.mean()),'std':max(float(v.std()),1e-6)})
        v=y[:end,0][(ym[:end,0]>0)&np.isfinite(y[:end,0])]
        if not v.size: raise ValueError('No valid training reference precipitation')
        self.target_scale=max(float(np.percentile(np.maximum(v,0),99.5)),1e-6)
        return self
    def tx(self,x,xm):
        out=np.zeros_like(x,dtype='float32')
        for c,s in enumerate(self.stats):
            a=x[:,c]; m=(xm[:,c]>0)&np.isfinite(a)
            if s['kind']=='log': z=np.log1p(np.maximum(np.where(m,a,0),0))/np.log1p(s['scale'])
            else: z=(np.where(m,a,s['mean'])-s['mean'])/s['std']
            out[:,c]=np.where(m,z,0)
        return out
    def ty(self,y,ym):
        m=(ym>0)&np.isfinite(y)
        z=np.log1p(np.maximum(np.where(m,y,0),0))/np.log1p(self.target_scale)
        return np.where(m,z,0).astype('float32')
    def inverse(self,z): return np.expm1(np.maximum(z,0)*np.log1p(self.target_scale))
    def inverse_input_precip(self,z): return np.expm1(np.maximum(z,0)*np.log1p(self.stats[0]['scale']))
    def state(self): return {'input_stats':self.stats,'target_scale_mm':self.target_scale}


class PatchDataset(Dataset):
    def __init__(self,x,xm,y,ym,ids,seq=5,patch=64,samples=8):
        if seq<1 or seq%2==0: raise ValueError('sequence length must be a positive odd number')
        self.x=x; self.xm=xm; self.y=y; self.ym=ym; self.ids=np.asarray(ids); self.seq=seq; self.r=seq//2; self.p=patch; self.samples=samples
        _,_,self.h,self.w=x.shape; _,_,self.H,self.W=y.shape
        if self.H<patch or self.W<patch: raise ValueError('Patch larger than reference grid')
    def __len__(self): return len(self.ids)*self.samples
    def __getitem__(self,k):
        t=int(self.ids[k//self.samples]); p=self.p
        top=random.randint(0,self.H-p); left=random.randint(0,self.W-p)
        sy=self.h/self.H; sx=self.w/self.W
        it=max(0,int(math.floor(top*sy))); il=max(0,int(math.floor(left*sx)))
        ib=min(self.h,max(it+1,int(math.ceil((top+p)*sy)))); ir=min(self.w,max(il+1,int(math.ceil((left+p)*sx))))
        tids=np.clip(np.arange(t-self.r,t+self.r+1),0,len(self.x)-1)
        xx=self.x[tids,:,it:ib,il:ir]; mm=self.xm[tids,:,it:ib,il:ir]
        xx=np.concatenate([xx,mm],axis=1)
        yy=self.y[t,:,top:top+p,left:left+p]; ym=self.ym[t,:,top:top+p,left:left+p]
        return torch.from_numpy(xx.astype('float32')),torch.from_numpy(yy.astype('float32')),torch.from_numpy(ym.astype('float32'))


class Conv3DBlock(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.net=nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.BatchNorm3d(b),nn.LeakyReLU(.2,True))
    def forward(self,x): return self.net(x)

class ResBlock(nn.Module):
    def __init__(self,c):
        super().__init__(); self.a=nn.Conv2d(c,c,3,padding=1); self.na=nn.BatchNorm2d(c); self.b=nn.Conv2d(c,c,3,padding=1); self.nb=nn.BatchNorm2d(c)
    def forward(self,x): return F.leaky_relu(x+self.nb(self.b(F.leaky_relu(self.na(self.a(x)),.2))),.2)

class ChannelAttention(nn.Module):
    def __init__(self,c):
        super().__init__(); h=max(c//8,4); self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,h,1),nn.ReLU(True),nn.Conv2d(h,c,1),nn.Sigmoid())
    def forward(self,x): return x*self.net(x)

class Generator(nn.Module):
    def __init__(self,in_ch,width=64,blocks=6):
        super().__init__(); self.temporal=nn.Sequential(Conv3DBlock(in_ch,width),Conv3DBlock(width,width),Conv3DBlock(width,width))
        self.head=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.LeakyReLU(.2,True))
        self.res=nn.Sequential(*[ResBlock(width) for _ in range(blocks)]); self.att=ChannelAttention(width)
        self.out=nn.Sequential(nn.Conv2d(width,width//2,3,padding=1),nn.LeakyReLU(.2,True),nn.Conv2d(width//2,1,3,padding=1),nn.Softplus())
    def forward(self,x,size):
        z=self.temporal(x.permute(0,2,1,3,4).contiguous()).mean(dim=2)
        z=F.interpolate(z,size=size,mode='bilinear',align_corners=False); z=self.head(z)
        return self.out(self.att(self.res(z)))

class Discriminator(nn.Module):
    def __init__(self,w=64):
        super().__init__()
        def block(a,b,s,n=True):
            q=[nn.Conv2d(a,b,4,stride=s,padding=1)]
            if n:q.append(nn.BatchNorm2d(b))
            q.append(nn.LeakyReLU(.2,True)); return q
        self.net=nn.Sequential(*block(2,w,2,False),*block(w,2*w,2),*block(2*w,4*w,2),*block(4*w,8*w,1),nn.Conv2d(8*w,1,3,padding=1))
    def forward(self,c,y): return self.net(torch.cat([c,y],dim=1))


def masked_mean(v,m): return (v*m).sum()/(m.sum()+1e-8)
def masked_bce(logits, labels, pixel_mask):
    m=F.interpolate(pixel_mask,size=logits.shape[-2:],mode='nearest')
    loss=F.binary_cross_entropy_with_logits(logits,labels,reduction='none')
    return masked_mean(loss,m)
def grad_loss(p,y,m):
    dxp=p[...,1:]-p[...,:-1]; dxy=y[...,1:]-y[...,:-1]; mx=m[...,1:]*m[...,:-1]
    dyp=p[...,1:,:]-p[...,:-1,:]; dyy=y[...,1:,:]-y[...,:-1,:]; my=m[...,1:,:]*m[...,:-1,:]
    return masked_mean((dxp-dxy).abs(),mx)+masked_mean((dyp-dyy).abs(),my)


def metrics(pred,obs,mask,thresholds=(1,5,10,20)):
    ok=mask.astype(bool)&np.isfinite(pred)&np.isfinite(obs); p=pred[ok].astype(float); o=obs[ok].astype(float)
    if not p.size:return {'valid_pixels':0}
    e=p-o; r={'valid_pixels':int(p.size),'RMSE_mm':float(np.sqrt(np.mean(e**2))),'MAE_mm':float(np.mean(abs(e))),'Bias_mm':float(e.mean()),'Correlation':float(np.corrcoef(p,o)[0,1]) if p.std()>0 and o.std()>0 else None}
    for th in thresholds:
        pe=p>=th; oe=o>=th; h=int((pe&oe).sum()); miss=int((~pe&oe).sum()); fa=int((pe&~oe).sum())
        r[f'POD_{th}mm']=h/(h+miss) if h+miss else None; r[f'FAR_{th}mm']=fa/(h+fa) if h+fa else None; r[f'CSI_{th}mm']=h/(h+miss+fa) if h+miss+fa else None
    for q in (90,95,99): r[f'pred_q{q}_mm']=float(np.percentile(p,q)); r[f'obs_q{q}_mm']=float(np.percentile(o,q))
    return r


def fss_one(p,o,m,threshold=10,window=5):
    from scipy.signal import convolve2d
    k=np.ones((window,window),dtype='float32'); mm=m.astype('float32')
    count=convolve2d(mm,k,mode='same',boundary='symm')
    pf=convolve2d(((p>=threshold)&m).astype('float32'),k,mode='same',boundary='symm')/np.maximum(count,1)
    of=convolve2d(((o>=threshold)&m).astype('float32'),k,mode='same',boundary='symm')/np.maximum(count,1)
    use=m&(count>0)
    if not use.any(): return None
    den=np.mean(pf[use]**2+of[use]**2)
    return float(1-np.mean((pf[use]-of[use])**2)/den) if den>0 else None


@torch.no_grad()
def evaluate(model,x,xm,y,ym,ids,norm,coords,args,outdir,name,device):
    model.eval(); pp=[]; bb=[]; oo=[]; masks=[]
    r=args.sequence_length//2
    for t in ids:
        ti=np.clip(np.arange(t-r,t+r+1),0,len(x)-1); seq=np.concatenate([x[ti],xm[ti]],axis=1)
        inp=torch.from_numpy(seq[None].astype('float32')).to(device)
        out=model(inp,(y.shape[-2],y.shape[-1]))[0,0].cpu().numpy()
        # Baseline: bilinear interpolation of normalized ERA5 precipitation.
        base=torch.from_numpy(x[t:t+1,0:1]).to(device)
        base=F.interpolate(base,size=(y.shape[-2],y.shape[-1]),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
        pp.append(out); bb.append(base); oo.append(y[t,0]); masks.append(ym[t,0]>0)
    pp=norm.inverse(np.asarray(pp)); bb=norm.inverse(np.asarray(bb)); oo=norm.inverse(np.asarray(oo)); masks=np.asarray(masks)
    mp=metrics(pp,oo,masks); mb=metrics(bb,oo,masks)
    vals=[fss_one(pp[i],oo[i],masks[i]) for i in range(len(pp))]; valid_fss=[v for v in vals if v is not None and np.isfinite(v)]; mp['FSS_5x5_10mm_mean']=float(np.mean(valid_fss)) if valid_fss else None
    vals=[fss_one(bb[i],oo[i],masks[i]) for i in range(len(bb))]; valid_fss=[v for v in vals if v is not None and np.isfinite(v)]; mb['FSS_5x5_10mm_mean']=float(np.mean(valid_fss)) if valid_fss else None
    ds=xr.Dataset({'downscaled_mm':(('time','lat','lon'),pp.astype('float32')),'bilinear_mm':(('time','lat','lon'),bb.astype('float32')),'reference_mm':(('time','lat','lon'),oo.astype('float32')),'valid_mask':(('time','lat','lon'),masks.astype('int8'))},coords={'time':coords['time'][ids],'lat':coords['lat'],'lon':coords['lon']})
    ds.attrs.update({'model':'SpateGAN-ERA5 Research Edition','split':name,'year':args.year,'warning':'Verify data units and accumulation periods; reference is not error-free ground truth.'})
    ds.to_netcdf(outdir/f'{name}_predictions.nc')
    for i in range(min(3,len(pp))):
        fig,axs=plt.subplots(1,4,figsize=(16,4),constrained_layout=True)
        for ax,z,title in zip(axs,[oo[i],bb[i],pp[i],pp[i]-oo[i]],['Reference','Bilinear','SpateGAN','Prediction - Reference']):
            im=ax.pcolormesh(coords['lon'],coords['lat'],np.where(masks[i],z,np.nan),shading='auto'); ax.set_title(title); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude'); fig.colorbar(im,ax=ax,shrink=.75)
        fig.savefig(outdir/f'{name}_map_{i+1}.png',dpi=150); plt.close(fig)
    return mp,mb


def run(args):
    seed_all(args.seed,not args.allow_nondeterministic); outdir=Path(args.output); outdir.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print('Device:',device)
    xr0,xm0,yr0,ym0,coords=load_pairs(args); n=len(xr0)
    a=int(n*args.train_fraction); b=int(n*(args.train_fraction+args.val_fraction))
    if a<args.sequence_length+2 or b<=a or b>=n: raise ValueError('Not enough timestamps for chronological train/validation/test splits')
    # Purge sequence-radius timestamps around split boundaries so no training
    # sample borrows predictor frames from the next split.
    radius=args.sequence_length//2
    train_ids=np.arange(0, max(0,a-radius))
    val_ids=np.arange(a+radius, max(a+radius,b-radius))
    test_ids=np.arange(b+radius, n)
    if min(len(train_ids),len(val_ids),len(test_ids))==0:
        raise ValueError('Not enough timestamps after purging sequence windows at split boundaries. Provide more data or shorten sequence_length.')
    norm=Normalizer(xr0.shape[1]).fit(xr0,xm0,yr0,ym0,a)
    x=norm.tx(xr0,xm0); y=norm.ty(yr0,ym0)
    train_ids=np.array([i for i in train_ids if ym0[i].sum()>0]); val_ids=np.array([i for i in val_ids if ym0[i].sum()>0]); test_ids=np.array([i for i in test_ids if ym0[i].sum()>0])
    if min(len(train_ids),len(val_ids),len(test_ids))==0: raise ValueError('A split has no valid reference timestamps')
    ds=PatchDataset(x,xm0,y,ym0,train_ids,args.sequence_length,args.patch_size,args.samples_per_time)
    loader=DataLoader(ds,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,pin_memory=device.type=='cuda',drop_last=True)
    G=Generator(x.shape[1]*2,args.width,args.residual_blocks).to(device); D=Discriminator(args.width).to(device)
    og=torch.optim.Adam(G.parameters(),lr=args.lr,betas=(.5,.999)); od=torch.optim.Adam(D.parameters(),lr=args.lr,betas=(.5,.999))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(og,mode='min',factor=.5,patience=args.lr_patience)
    if len(loader)==0: raise ValueError('Training loader is empty; reduce batch_size or provide more training data.')
    bce=nn.BCEWithLogitsLoss(); best=float('inf'); patience=0; history=[]
    print(f'Splits T train/val/test: {len(train_ids)}/{len(val_ids)}/{len(test_ids)}; target scale={norm.target_scale:.3f} mm')
    for epoch in range(1,args.epochs+1):
        G.train(); D.train(); sg=sd=sl=0.; start=time.time()
        for xb,yb,mb in loader:
            xb=xb.to(device); yb=yb.to(device); mb=mb.to(device); size=yb.shape[-2:]
            cond=F.interpolate(xb[:,args.sequence_length//2,0:1],size=size,mode='bilinear',align_corners=False)
            with torch.no_grad(): fake=G(xb,size)
            dr=D(cond,yb); df=D(cond,fake.detach()); ld=.5*(masked_bce(dr,torch.ones_like(dr),mb)+masked_bce(df,torch.zeros_like(df),mb))
            od.zero_grad(set_to_none=True); ld.backward(); nn.utils.clip_grad_norm_(D.parameters(),args.grad_clip); od.step()
            fake=G(xb,size); fake_logits=D(cond,fake); adv=masked_bce(fake_logits,torch.ones_like(fake_logits),mb)
            l1=masked_mean((fake-yb).abs(),mb); gl=grad_loss(fake,yb,mb)
            thr=math.log1p(args.extreme_threshold_mm)/math.log1p(norm.target_scale)
            ew=1+args.extreme_weight*(yb>=thr).float(); ex=masked_mean((fake-yb).abs()*ew,mb)
            lg=args.lambda_adv*adv+args.lambda_l1*l1+args.lambda_grad*gl+args.lambda_extreme*ex
            og.zero_grad(set_to_none=True); lg.backward(); nn.utils.clip_grad_norm_(G.parameters(),args.grad_clip); og.step()
            sg+=float(lg.detach()); sd+=float(ld.detach()); sl+=float(l1.detach())
        # Validation masked L1 on complete fields, with no gradient updates.
        G.eval(); vl=[]
        with torch.no_grad():
            for t in val_ids:
                ti=np.clip(np.arange(t-args.sequence_length//2,t+args.sequence_length//2+1),0,n-1); seq=np.concatenate([x[ti],xm0[ti]],axis=1)
                inp=torch.from_numpy(seq[None].astype('float32')).to(device); pred=G(inp,(y.shape[-2],y.shape[-1]))
                yt=torch.from_numpy(y[t:t+1]).to(device); mt=torch.from_numpy(ym0[t:t+1]).to(device); vl.append(float(masked_mean((pred-yt).abs(),mt)))
        vloss=float(np.mean(vl)); scheduler.step(vloss); den=max(len(loader),1)
        row={'epoch':epoch,'generator_loss':sg/den,'discriminator_loss':sd/den,'train_masked_l1':sl/den,'validation_masked_l1':vloss,'seconds':time.time()-start,'lr':og.param_groups[0]['lr']}; history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} G={row['generator_loss']:.5f} D={row['discriminator_loss']:.5f} ValL1={vloss:.5f}")
        if vloss<best-args.min_delta:
            best=vloss; patience=0
            torch.save({'epoch':epoch,'generator':G.state_dict(),'discriminator':D.state_dict(),'normalizer':norm.state(),'args':vars(args),'best_val_l1':best},outdir/'best_checkpoint.pt')
        else:
            patience+=1
            if patience>=args.early_stopping_patience: print('Early stopping'); break
    ck=torch.load(outdir/'best_checkpoint.pt',map_location=device); G.load_state_dict(ck['generator'])
    (outdir/'training_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    (outdir/'run_config.json').write_text(json.dumps(vars(args),indent=2),encoding='utf-8')
    (outdir/'normalization_statistics.json').write_text(json.dumps(norm.state(),indent=2),encoding='utf-8')
    vm,vb=evaluate(G,x,xm0,y,ym0,val_ids,norm,coords,args,outdir,'validation',device)
    tm,tb=evaluate(G,x,xm0,y,ym0,test_ids,norm,coords,args,outdir,'test',device)
    report={'best_epoch':ck['epoch'],'validation_spategan':vm,'validation_bilinear':vb,'test_spategan':tm,'test_bilinear':tb,'caution':'Claim improvement only if independent test results outperform the baseline and external validation supports it.'}
    (outdir/'evaluation_report.json').write_text(json.dumps(report,indent=2,allow_nan=True),encoding='utf-8')
    print('\nTEST REPORT\n',json.dumps(report,indent=2,allow_nan=True)); print('Outputs:',outdir.resolve())


def parser():
    p=argparse.ArgumentParser(description='SpateGAN-ERA5 Research Edition')
    p.add_argument('--era5',required=True); p.add_argument('--reference',required=True)
    p.add_argument('--era5_vars',nargs='+',default=['tp'],help='First variable must be precipitation')
    p.add_argument('--reference_var',default='precipitation'); p.add_argument('--era5_precip_factor',type=float,default=1000.); p.add_argument('--reference_precip_factor',type=float,default=1.)
    p.add_argument('--year',type=int,default=2026); p.add_argument('--time_tolerance_hours',type=float,default=1.)
    p.add_argument('--sequence_length',type=int,default=5); p.add_argument('--patch_size',type=int,default=64); p.add_argument('--samples_per_time',type=int,default=8)
    p.add_argument('--width',type=int,default=64); p.add_argument('--residual_blocks',type=int,default=6)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch_size',type=int,default=4); p.add_argument('--num_workers',type=int,default=0)
    p.add_argument('--lr',type=float,default=2e-4); p.add_argument('--lr_patience',type=int,default=5); p.add_argument('--early_stopping_patience',type=int,default=15); p.add_argument('--min_delta',type=float,default=1e-5); p.add_argument('--grad_clip',type=float,default=1.)
    p.add_argument('--lambda_adv',type=float,default=.01); p.add_argument('--lambda_l1',type=float,default=50.); p.add_argument('--lambda_grad',type=float,default=5.); p.add_argument('--lambda_extreme',type=float,default=5.); p.add_argument('--extreme_threshold_mm',type=float,default=10.); p.add_argument('--extreme_weight',type=float,default=3.)
    p.add_argument('--train_fraction',type=float,default=.70); p.add_argument('--val_fraction',type=float,default=.15); p.add_argument('--seed',type=int,default=42); p.add_argument('--allow_nondeterministic',action='store_true'); p.add_argument('--output',default='outputs/spategan_era5_2026')
    return p

if __name__=='__main__':
    a=parser().parse_args()
    if a.sequence_length<1 or a.sequence_length%2==0: raise SystemExit('--sequence_length must be positive and odd')
    if not (0<a.train_fraction<1 and 0<a.val_fraction<1 and a.train_fraction+a.val_fraction<1): raise SystemExit('Invalid train/validation fractions')
    if a.patch_size<16: raise SystemExit('--patch_size should be at least 16')
    run(a)
