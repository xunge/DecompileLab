"""Keep the latest model-only snapshot per run within the available storage."""
import fcntl
import shutil


def save_weights(model,tok,out,step):
    with (out.parent/'snapshot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if shutil.disk_usage(out).free<19*2**30:
            print('Skipping intermediate weights due to disk space',flush=True)
            return
        tmp=out/'weights.tmp'
        model.save_pretrained(tmp,max_shard_size='4GB')
        tok.save_pretrained(tmp)
        (tmp/'step').write_text(str(step))
        previous=out/'weights'
        if previous.is_dir() and (previous/'step').exists():
            shutil.rmtree(previous)
        tmp.replace(previous)
