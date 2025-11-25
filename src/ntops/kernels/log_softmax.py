import functools

import ninetoothed.language as ntl
from ninetoothed import Tensor

from ntops.kernels.reduction import arrangement


def _exp(x, dtype):
    exp_dtype = dtype if dtype != ntl.float16 else ntl.float32
    return ntl.cast(ntl.exp(ntl.cast(x, exp_dtype)), dtype)


def application(input, output):
    dtype = output.dtype.dtype
    
    # Compute max using float32
    max_val = ntl.cast(float("-inf"), ntl.float32)
    for i in range(input.shape[0]):
        input_i = ntl.cast(input[i], ntl.float32)
        max_val = ntl.maximum(max_val, ntl.max(input_i))
    
    # Compute sum(exp(x - max)) using float32
    sum_exp = ntl.cast(0.0, ntl.float32)
    for i in range(input.shape[0]):
        input_i = ntl.cast(input[i], ntl.float32)
        sum_exp += ntl.sum(ntl.exp(input_i - max_val))
    
    log_sum_exp = ntl.log(sum_exp)
    
    # Write output with proper dtype
    for i in range(input.shape[0]):
        input_i = ntl.cast(input[i], ntl.float32)
        output[i] = ntl.cast(input_i - max_val - log_sum_exp, dtype)

def premake(ndim, dim, dtype=None, block_size=None):
    arrangement_ = functools.partial(arrangement, dim=dim, block_size=block_size)

    tensors = (
        Tensor(
            ndim, dtype=dtype, other=float("-inf"), shape_options={"constexpr": True}
        ),
        Tensor(ndim, dtype=dtype),
    )

    return arrangement_, application, tensors