import torch
import triton
import triton.language as tl


@triton.jit
def max_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Write code here
    pid = tl.program_id(axis=0)
    offest =  pid*BLOCK_SIZE + tl.arange(0,BLOCK_SIZE)
    mask = offest<n
    x = tl.load(x_ptr+offest,mask=mask,other=-float("inf") )    
    acc  =  tl.max(x,axis=0)
    tl.store(out_ptr, acc)
    tl.atomic_max(out_ptr,acc)
   
    
    
    pass




def solve(x: torch.Tensor, out: torch.Tensor) -> None:
    """Launch max_kernel on the provided tensor with a single-program reduction."""
    n = x.numel()
    BLOCK_SIZE = triton.next_power_of_2(n)
    grid = (1,)
    max_kernel[grid](x, out, n, BLOCK_SIZE=BLOCK_SIZE)