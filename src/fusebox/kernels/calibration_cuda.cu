#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>
#include <cmath>

namespace {

template <typename T>
__device__ __forceinline__ float to_float(T val);

template <>
__device__ __forceinline__ float to_float<float>(float val) {
    return val;
}

template <>
__device__ __forceinline__ float to_float<double>(double val) {
    return static_cast<float>(val);
}

template <>
__device__ __forceinline__ float to_float<at::Half>(at::Half val) {
    return __half2float(*reinterpret_cast<const __half*>(&val));
}

template <>
__device__ __forceinline__ float to_float<at::BFloat16>(at::BFloat16 val) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&val));
}

template <typename T>
__device__ __forceinline__ T from_float(float val);

template <>
__device__ __forceinline__ float from_float<float>(float val) {
    return val;
}

template <>
__device__ __forceinline__ double from_float<double>(float val) {
    return static_cast<double>(val);
}

template <>
__device__ __forceinline__ at::Half from_float<at::Half>(float val) {
    __half h = __float2half(val);
    return *reinterpret_cast<at::Half*>(&h);
}

template <>
__device__ __forceinline__ at::BFloat16 from_float<at::BFloat16>(float val) {
    __nv_bfloat16 b = __float2bfloat16(val);
    return *reinterpret_cast<at::BFloat16*>(&b);
}

template <typename T>
__global__ void row_softmax_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t cols) {
    extern __shared__ float smem[];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const T* row_in = x + row * cols;
    T* row_out = y + row * cols;

    float local_max = -INFINITY;
    for (int64_t c = tid; c < cols; c += nthreads) {
        float v = to_float<T>(row_in[c]);
        if (isnan(v)) {
            local_max = NAN;
            break;
        }
        local_max = fmaxf(local_max, v);
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float a = smem[tid];
            float b = smem[tid + stride];
            smem[tid] = (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
        }
        __syncthreads();
    }
    const float row_max = smem[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int64_t c = tid; c < cols; c += nthreads) {
        float v = to_float<T>(row_in[c]);
        local_sum += expf(v - row_max);
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = nthreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    const float denom = smem[0];

    for (int64_t c = tid; c < cols; c += nthreads) {
        float v = to_float<T>(row_in[c]);
        row_out[c] = from_float<T>(expf(v - row_max) / denom);
    }
}

}  // namespace

torch::Tensor softmax_cuda_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "softmax_cuda_forward requires a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "softmax_cuda_forward requires a 2D tensor");
    auto x_contig = x.contiguous();
    auto y = torch::empty_like(x_contig);
    const int64_t rows = x_contig.size(0);
    const int64_t cols = x_contig.size(1);
    if (rows == 0 || cols == 0) {
        return y;
    }

    int threads = 256;
    if (cols <= 64) {
        threads = 64;
    } else if (cols <= 128) {
        threads = 128;
    }
    const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(float);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        x_contig.scalar_type(),
        "row_softmax_kernel",
        [&] {
            row_softmax_kernel<scalar_t><<<rows, threads, smem_bytes>>>(
                x_contig.data_ptr<scalar_t>(),
                y.data_ptr<scalar_t>(),
                cols
            );
        }
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
