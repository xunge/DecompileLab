"""Exact FP32 AdamW for a single GPU, staging a subset of moments from host RAM."""
import fcntl
import os
import torch
from torch.optim.adamw import adamw


class StagedAdam:
    def __init__(self, working, budget_gib=69, block=16*1024**2, pin=True):
        self.working=list(working)
        assert all(p.requires_grad and p.dtype==torch.bfloat16 for p in self.working)
        self.device=self.working[0].device
        self.block=block
        self.masters=[p.detach().float() for p in self.working]
        # BF16 parameters and gradients, FP32 master weights, then resident moments.
        room=int(budget_gib*2**30)-8*sum(p.numel() for p in self.working)
        self.states=[]
        self.staged=[]
        for p in self.working:
            size=8*p.numel()
            host=size>room
            self.staged.append(host)
            options=dict(device='cpu',pin_memory=pin) if host else dict(device=self.device)
            self.states.append(torch.zeros((2,p.numel()),dtype=torch.float32,**options))
            if not host:
                room-=size
        self.scratch=torch.empty((2,block),device=self.device,dtype=torch.float32)
        self.number=0
        print('host GiB',sum(s.numel()*4 for s,h in zip(self.states,self.staged) if h)/2**30,flush=True)

    @torch.no_grad()
    def step(self,lr):
        # The norm and clipping coefficient cover every parameter before the first update.
        norms=torch.stack([torch.linalg.vector_norm(p.grad,dtype=torch.float32) for p in self.working])
        norm=torch.linalg.vector_norm(norms)
        if not torch.isfinite(norm):
            raise FloatingPointError('gradient norm')
        coeff=(1./(norm+1.e-6)).clamp(max=1.)
        counter=torch.empty((),device=self.device,dtype=torch.float32)
        for p,m,state,host in zip(self.working,self.masters,self.states,self.staged,strict=True):
            for start in range(0,p.numel(),self.block):
                sl=slice(start,start+self.block)
                grad=p.grad.view(-1)[sl].float().mul_(coeff)
                weights=m.view(-1)[sl]
                storage=state[:,sl]
                if host:
                    buf=self.scratch[:,:weights.numel()]
                    for j in (0,1):
                        buf[j].copy_(storage[j],non_blocking=True)
                else:
                    buf=storage
                counter.fill_(self.number)
                adamw([weights],[grad],[buf[0]],[buf[1]],[],[counter],fused=True,
                      amsgrad=False,beta1=.9,beta2=.95,lr=lr,weight_decay=.1,eps=1.e-8,maximize=False)
                if host:
                    for j in (0,1):
                        storage[j].copy_(buf[j],non_blocking=True)
            p.copy_(m)
            p.grad=None
        self.number+=1

    def save(self,path,identity,progress):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
        # Only one checkpoint writer at a time, limiting transient disk usage.
        with (path.parent.parent/'snapshot.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            tmp=path.with_suffix('.tmp')
            torch.save(dict(identity=identity,number=self.number,masters=self.masters,
                            states=self.states,progress=progress),tmp)
            os.replace(tmp,path)

    @torch.no_grad()
    def restore(self,path,identity):
        data=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        if data['identity']!=identity:
            raise RuntimeError('resume configuration mismatch')
        for p,m,s,old,st in zip(self.working,self.masters,self.states,data['masters'],data['states'],strict=True):
            m.copy_(old)
            p.copy_(m)
            s.copy_(st)
        self.number=data['number']
        return data['progress']
