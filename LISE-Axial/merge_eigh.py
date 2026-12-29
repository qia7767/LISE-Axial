"""Optional two-worker rendezvous for identical small HFB block sizes."""
from threading import Lock,Event
class Merge:
    def __init__(self,cp):
        self.cp=cp
        self.lock=Lock()
        self.pending={}
        self.count=0
    def __call__(self,h):
        cp=self.cp
        key=(h.shape[-1],h.dtype)
        with self.lock:
            job=self.pending.pop(key,None)
            leader=job is None
            if leader:
                job=self.pending[key]=dict(h=h,ready=cp.cuda.get_current_stream().record(),done=Event())
        if leader:
            if not job["done"].wait(.0005):
                with self.lock:
                    if self.pending.get(key) is job:
                        del self.pending[key]
                        return cp.linalg.eigh(h)
                job["done"].wait()
            if "error" in job:raise job["error"]
            cp.cuda.get_current_stream().wait_event(job["event"])
            return job["result"]
        try:
            cp.cuda.get_current_stream().wait_event(job["ready"])
            n=len(job["h"])
            e,v=cp.linalg.eigh(cp.concatenate([job["h"],h]))
            job.update(result=(e[:n],v[:n]),event=cp.cuda.get_current_stream().record())
            self.count+=1
            return e[n:],v[n:]
        except BaseException as err:
            job["error"]=err
            raise
        finally:job["done"].set()
