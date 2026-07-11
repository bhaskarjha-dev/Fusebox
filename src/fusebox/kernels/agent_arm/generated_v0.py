import torch
import triton
import triton.language as tl

@triton.jit
def rmsnorm_kernel(
    x_ptr,  # Pointer to input tensor X (N, C)
    weight_ptr, # Pointer to weight tensor (C)
    output_ptr, # Pointer to output tensor Y (N, C)
    N,      # Number of rows (batch size)
    C,      # Number of columns (features)
    BLOCK_SIZE: tl.constexpr, # Block size for rows
):
    """
    RMSNorm kernel implementation.
    Calculates: y_i = x_i / sqrt(mean(x_i^2) + eps) * weight
    """
    # Get the program ID for the current row block
    pid_row = tl.program_id(axis=0)

    # Calculate the starting row index for this block
    start_row = pid_row * BLOCK_SIZE
    
    # Create a mask for the rows within this block
    mask = tl.arange(0, BLOCK_SIZE) < N - start_row
    
    # --- 1. Load data for the current block of rows ---
    # Load the relevant rows of X. Shape: (BLOCK_SIZE, C)
    x_block = tl.load(x_ptr + start_row * C + tl.arange(0, BLOCK_SIZE)[:, None], mask=mask[:, None])
    
    # --- 2. Calculate Mean Square (Sum of Squares) for each row ---
    # Square the loaded values
    x_sq = tl.pow(x_block, 2)
    
    # Sum along the feature dimension (C) to get the sum of squares per row
    # tl.sum(..., axis=1) sums across the feature dimension (C)
    sum_sq = tl.sum(x_sq, axis=1)
    
    # --- 3. Calculate RMS and Normalization Factor ---
    # The RMS is sqrt(sum_sq / C). We need the denominator: sqrt(sum_sq + eps)
    # We must perform this calculation in float32 for precision, as required.
    
    # Cast sum_sq (which is in x.dtype) to float32 for stable accumulation/sqrt
    sum_sq_f32 = tl.cast(sum_sq, tl.float32)
    
    # Calculate the denominator: sqrt(sum_sq + eps)
    # Note: We use the full C dimension for the mean calculation, even if the block is smaller.
    # Since we are calculating the RMS *per row*, we divide by C.
    rms_denom_f32 = tl.sqrt(sum_sq_f32 + tl.full(tl.arange(0, BLOCK_SIZE), 1.0, dtype=tl.float32) * 1e-6)
    
    # Divide by C (the feature dimension size) to get the mean square, then sqrt.
    # RMS = sqrt(mean(x^2)) = sqrt(sum(x^2) / C)
    # Denominator = sqrt(sum(x^2) / C + eps)
    
    # Re-calculating the denominator precisely:
    # Mean Square = sum_sq / C
    mean_sq = sum_sq_f32 / C
    
    # Denominator = sqrt(Mean Square + eps)
    denom_f32 = tl.sqrt(mean_sq + 1e-6)
    
    # Cast the denominator back to the original dtype for multiplication
    denom = tl.cast(denom_f32, x_block.dtype)
    
    # --- 4. Apply Normalization and Weighting ---
    # Normalized_X = X / Denom
    normalized_x = x_block / denom[:, None]
    
    # Load the weight vector (C)
    # Weight is broadcastable across N rows.
    weight_block = tl.load(weight_ptr + tl.arange(0, C))
    
    # Final output: Y = Normalized_X * Weight
    output_block = normalized_x * weight_block[None, :]
    
    # --- 5. Store Result ---
    # Store the result back to the output tensor
    tl.store(output_ptr + start_row * C + tl.arange(0, BLOCK_SIZE)[:, None], output_block, mask=mask[:, None])


def kernel_entry(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    High-performance RMSNorm kernel entry point.
    """
    assert x.dim() == 2, "Input tensor X must be 2D (N, C)."
    assert weight.dim() == 1, "Weight tensor must be 1D (C)."
    assert x.shape[1] == weight.shape[0], "Feature dimensions (C) must match."

    N, C = x.shape
    dtype = x.dtype
    
    # Determine the appropriate block size. 
    # For row-wise operations, BLOCK_SIZE controls the number of rows processed per kernel launch.
    # A good starting point is often related to register pressure, e.g., 128 or 256.
    BLOCK_SIZE = 128 

    # Allocate output tensor
    y = torch.empty_like(x)

    # Launch the kernel
    # Grid size: We need enough blocks to cover all N rows.
    grid = (triton.cdiv(N, BLOCK_SIZE),)
    
    rmsnorm_kernel[grid](
        x, 
        weight, 
        y, 
        N, 
        C, 
        BLOCK_SIZE=BLOCK_SIZE
    )
    
    return y

if __name__ == '__main__':
    # --- Verification and Testing ---
    print("Running RMSNorm Kernel Verification...")
    
    # Test Case 1: Standard shape (Power of 2)
    N1, C1 = 64, 128
    x1 = torch.randn(N1, C1, dtype=torch.float32) * 10.0
    w1 = torch.randn(C1, dtype=torch.float32)
    
    # Reference implementation (PyTorch)
    def reference_rmsnorm(x, w, eps):
        # Calculate variance per row
        variance = torch.mean(x**2, dim=1, keepdim=True)
        # RMS = sqrt(variance + eps)
        rms = torch.sqrt(variance + eps)
        # Normalize and scale
        return (x / rms) * w

    y_ref1 = reference_rmsnorm(x1, w1, eps=1e-6)
    y_triton1 = kernel_entry(x1, w1, eps=1e-6)
    
    # Check accuracy
    diff1 = torch.abs(y_ref1 - y_triton1).max().item()
    print(f"Test 1 (Standard): Max absolute difference = {diff1:.2e}")
    assert diff1 < 1e-5, "Test 1 failed accuracy check."

    # Test Case 2: Odd column count (Requirement check)
    N2, C2 = 32, 769
    x2 = torch.randn(N2, C2, dtype=torch.float16) * 5.0
    w2 = torch.randn(C2, dtype=torch.float16)
    
    y_ref2 = reference_rmsnorm(x2, w2, eps=1e-6)
    y_triton2 = kernel_entry(x2, w2, eps=1e-6)
    
    diff2 = torch.abs(y_ref2 - y_triton2).max().item()
    print(f"Test 2 (Odd C): Max absolute difference = {diff2:.2e}")
    assert diff2 < 1e-4, "Test 2 failed accuracy check (float16)."

    # Test Case 3: Large magnitudes (Requirement check)
    N3, C3 = 16, 64
    x3 = torch.randn(N3, C3, dtype=torch.bfloat16) * 1e3
    w3 = torch.randn(C3, dtype=torch.bfloat16)
    
    y_ref3 = reference_rmsnorm(x3, w3, eps=1e-6)
    y_triton3 = kernel_entry(x3, w3, eps=1e-6)
    
    diff3 = torch.abs(y_ref3 - y_triton3).max().item()
    print(f"Test 3 (Large Magnitudes): Max absolute difference = {diff3:.2
