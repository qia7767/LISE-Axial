"""Local cuBLAS handle for FP64 CUDA graph capture on a fixed stream."""
from contextvars import ContextVar
import ctypes as ct
import cupy as cp

active=ContextVar('graph_gemm',default=None)
P=ct.c_void_p


def check(status):
    if status:raise RuntimeError('cuBLAS error %d'%status)


class GraphBLAS:
    def __init__(self,stream):
        version=cp.cuda.runtime.runtimeGetVersion()//1000
        lib=ct.CDLL('libcublas.so.%d'%version)
        self.lib=lib
        self.handle=P()
        check(lib.cublasCreate_v2(ct.byref(self.handle)))
        check(lib.cublasSetStream_v2(self.handle,P(stream.ptr)))
        self.scratch=cp.empty(32*1024*1024,dtype=cp.uint8)
        check(lib.cublasSetWorkspace_v2(self.handle,P(self.scratch.data.ptr),ct.c_size_t(self.scratch.nbytes)))
        self.one=(ct.c_double*2)(1.,0.)
        self.zero=(ct.c_double*2)(0.,0.)

    def __call__(self,a,b):
        if a.ndim==3:
            return self.batched(a,b)
        m,k=a.shape
        if b.ndim!=2 or b.shape[0]!=k:raise ValueError('GEMM shape')
        n=b.shape[1]
        complex_type=a.dtype.kind=='c' or b.dtype.kind=='c'
        dtype=cp.complex128 if complex_type else cp.float64
        if min(m,n,k)==0:return cp.zeros((m,n),dtype=dtype)
        def operand(x):
            if x.flags.f_contiguous and not x.flags.c_contiguous:
                return cp.ascontiguousarray(x.T,dtype=dtype),1
            return cp.ascontiguousarray(x,dtype=dtype),0
        a,ta=operand(a)
        b,tb=operand(b)
        c=cp.empty((m,n),dtype=dtype)
        func=self.lib.cublasZgemm_v2 if complex_type else self.lib.cublasDgemm_v2
        # cuBLAS columns hold the transpose of our row-major result.
        check(func(self.handle,tb,ta,n,m,k,self.one,P(b.data.ptr),b.shape[1],
                   P(a.data.ptr),a.shape[1],self.zero,P(c.data.ptr),n))
        return c

    def batched(self,a,b):
        count,m,k=a.shape
        if b.ndim!=3 or b.shape[:2]!=(count,k):raise ValueError('batch shape')
        n=b.shape[-1]
        complex_type=a.dtype.kind=='c' or b.dtype.kind=='c'
        dtype=cp.complex128 if complex_type else cp.float64
        a=cp.ascontiguousarray(a,dtype=dtype)
        b=cp.ascontiguousarray(b,dtype=dtype)
        c=cp.empty((count,m,n),dtype=dtype)
        fn=self.lib.cublasZgemmStridedBatched if complex_type else self.lib.cublasDgemmStridedBatched
        check(fn(self.handle,0,0,n,m,k,self.one,P(b.data.ptr),n,ct.c_longlong(k*n),
                 P(a.data.ptr),k,ct.c_longlong(m*k),self.zero,P(c.data.ptr),n,
                 ct.c_longlong(m*n),count))
        return c

    def __del__(self):
        if getattr(self,'handle',None):self.lib.cublasDestroy_v2(self.handle)
