"""Initial microbatch ceilings. Every optimizer update still covers 32 examples."""
JOBS={
    'ds13': ('deepseek-coder-1.3b-instruct','full',8,16384,False),
    'q05': ('Qwen2.5-Coder-0.5B-Instruct','full',8,16384,False),
    'q15': ('Qwen2.5-Coder-1.5B-Instruct','full',8,16384,False),
    'q3': ('Qwen2.5-Coder-3B-Instruct','full',4,8192,False),
    'ds67': ('deepseek-coder-6.7b-base','lora',8,8192,False),
    'q7': ('Qwen2.5-Coder-7B-Instruct','lora',8,8192,False),
    'q14': ('Qwen2.5-Coder-14B','lora',4,4096,False),
    'q32': ('Qwen2.5-Coder-32B','lora',4,4096,True),
}


# Full-only comparisons are separate from the original eight-model queue.
FULL_MODELS = {
    'ds67': JOBS['ds67'][0],
    'q7': JOBS['q7'][0],
    'ds67i': 'deepseek-coder-6.7b-instruct',
}
FULL_KEYS = tuple(key+'-full' for key in FULL_MODELS)


def settings(key):
    _,mode,micro,cap,gc=JOBS[key]
    result=[(mode,micro,cap,gc)]
    for lower in (4,2,1):
        if lower<micro:
            cap=max(4096,cap//2)
            result.append((mode,lower,cap,gc))
    if not gc:
        result.append((mode,1,4096,True))
    if mode=='full':
        result.append(('lora',1,4096,True))
    result.append(('qlora',1,4096,True))
    return result
