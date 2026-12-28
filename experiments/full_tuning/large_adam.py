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
        # Reuse fixed 256 MiB pinned arenas. Individual allocations can round
        # to powers of two and would otherwise exceed physical RAM on two jobs.
        arena=None
        for p in self.working:
            size=8*p.numel()
            host=size>room
            self.staged.append(host)
            if host:
                parts=[]
                for start in range(0,p.numel(),block):
                    n=min(block,p.numel()-start)
                    if arena is None or arena.numel()<2*n:
                        arena=torch.empty(max(block*4,2*n),dtype=torch.float32,pin_memory=pin)
                    parts.append(arena[:2*n].view(2,n).zero_())
                    arena=arena[2*n:]
                self.states.append(parts)
            else:
                self.states.append(torch.zeros((2,p.numel()),device=self.device))
            if not host:
                room-=size
        self.scratch=torch.empty((2,block),device=self.device,dtype=torch.float32)
        self.number=0
        print('host GiB',sum(p.numel()*8 for p,h in zip(self.working,self.staged) if h)/2**30,flush=True)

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
                storage=state[start//self.block] if host else state[:,sl]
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
            # Resume even if the new memory budget moves moments between CPU and GPU.
            if isinstance(s,list) and isinstance(st,list):
                for dst,src in zip(s,st,strict=True):
                    dst.copy_(src)
            elif isinstance(s,list):
                for i,dst in enumerate(s):
                    dst.copy_(st[:,i*self.block:i*self.block+dst.size(1)])
            elif isinstance(st,list):
                start=0
                for src in st:
                    s[:,start:start+src.size(1)].copy_(src)
                    start+=src.size(1)
            else:
                s.copy_(st)
        self.number=data['number']
        return data['progress']


def verify_cuda_update():
    """Small live check of asynchronous host staging, counters and clipping."""
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(42)
        work=[torch.nn.Parameter(torch.randn((257,39),device='cuda',dtype=torch.bfloat16))]
        ref=[torch.nn.Parameter(p.detach().float()) for p in work]
        opt=torch.optim.AdamW(ref,lr=2e-5,betas=(.9,.95),weight_decay=.1,fused=True)
        staged=StagedAdam(work,budget_gib=0,block=4096)
        for _ in range(3):
            work[0].grad=torch.randn_like(work[0])
            ref[0].grad=work[0].grad.float()
            torch.nn.utils.clip_grad_norm_(ref,1.)
            opt.step()
            staged.step(2e-5)
            torch.testing.assert_close(ref[0],staged.masters[0],rtol=1e-6,atol=1e-7)
        print('CUDA staged AdamW verified',flush=True)
