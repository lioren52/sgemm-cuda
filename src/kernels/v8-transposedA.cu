#include "benchmark.h"
#include "utils.h"

// v8: v7 (128x128 tile, BK=16, 8x8 thread tile) with the A tile stored transposed
//     as [k][row] in shared memory. This eliminates the 4-way bank conflict on A reads
//     and makes each thread's TM=8 reads contiguous (enabling vectorized LDS.128).
//     The pair = idx / 2 load mapping spreads transposed stores across 16 rows so
//     store bank conflicts drop from 4-way to 2-way.

#define BM 128
#define BN 128
#define BK 16
#define WM 32
#define WN 64
#define TM 8
#define TN 8
#define THREADS 256

static_assert(BM == 4 * WM && BN == 2 * WN, "8 warps (4x2) must cover the block tile");
static_assert(WM == 4 * TM && WN == 8 * TN, "32 lanes (4x8) must cover the warp tile");
static_assert((BM * BK) % (THREADS * 4) == 0 && (BK * BN) % (THREADS * 4) == 0,
              "load loops would skip data");

__global__ void matrixMulTransposedA(float* A, float* B, float* C, int M, int K, int N) {
    __shared__ __align__(16) float As[BK * BM];
    __shared__ __align__(16) float Bs[BK][BN];

    int tid     = threadIdx.y * blockDim.x + threadIdx.x;
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    int warp_row = warp_id / 2;
    int warp_col = warp_id % 2;

    int lane_row = lane_id / 8;
    int lane_col = lane_id % 8;

    // this thread's offset inside the block tile
    int r0 = warp_row * WM + lane_row * TM;
    int c0 = warp_col * WN + lane_col * TN;

    float reg_C[TM][TN] = {0.0f};
    float reg_A[TM];
    float reg_B[TN];

    for (int ph = 0; ph < K / BK; ph++) {

        // load A tile and store transposed as [k][row]
        for (int i = 0; i < (BM * BK) / (THREADS * 4); i++) {
            int idx  = tid + i * THREADS;
            // a warp covers 16 rows x 2 chunks, so the transposed
            // stores are only 2-way conflicted
            int pair = idx / 2;
            int row  = pair % BM;
            int col4 = (pair / BM) * 2 + idx % 2;

            float4 tmp = reinterpret_cast<float4*>(
                &A[(blockIdx.y * BM + row) * K + ph * BK + col4 * 4]
            )[0];

            As[(col4 * 4 + 0) * BM + row] = tmp.x;
            As[(col4 * 4 + 1) * BM + row] = tmp.y;
            As[(col4 * 4 + 2) * BM + row] = tmp.z;
            As[(col4 * 4 + 3) * BM + row] = tmp.w;
        }

        // load B tile
        for (int i = 0; i < (BK * BN) / (THREADS * 4); i++) {
            int idx  = tid + i * THREADS;
            int row  = idx / (BN / 4);
            int col4 = idx % (BN / 4);

            float4 tmp = reinterpret_cast<float4*>(
                &B[(ph * BK + row) * N + blockIdx.x * BN + col4 * 4]
            )[0];

            Bs[row][col4 * 4 + 0] = tmp.x;
            Bs[row][col4 * 4 + 1] = tmp.y;
            Bs[row][col4 * 4 + 2] = tmp.z;
            Bs[row][col4 * 4 + 3] = tmp.w;
        }

        __syncthreads();

        for (int k = 0; k < BK; k++) {
            for (int m = 0; m < TM; m++)
                reg_A[m] = As[k * BM + r0 + m];

            for (int n = 0; n < TN; n++)
                reg_B[n] = Bs[k][c0 + n];

            for (int m = 0; m < TM; m++)
                for (int n = 0; n < TN; n++)
                    reg_C[m][n] += reg_A[m] * reg_B[n];
        }

        __syncthreads();
    }

    int out_row = blockIdx.y * BM + r0;
    int out_col = blockIdx.x * BN + c0;

    for (int m = 0; m < TM; m++)
        for (int n = 0; n < TN; n++)
            if (out_row + m < M && out_col + n < N)
                C[(out_row + m) * N + out_col + n] = reg_C[m][n];
}


void benchMatrixMulTransposedA(float *A_d, float *B_d, float *C_d, int& row_A, int& N, int& col_B, float& cublasPer) {

    // the loads are not bounds-checked, so only exact tile multiples are safe
    if (row_A % BM != 0 || col_B % BN != 0 || N % BK != 0) {
        printf("v8 skipped: needs M %% %d, N %% %d and K %% %d to be 0\n", BM, BN, BK);
        return;
    }

    dim3 threads(16, 16);
    dim3 blocks(col_B / BN, row_A / BM);

    printf("Warming up GPU......\n");
    matrixMulTransposedA<<<blocks, threads>>>(A_d, B_d, C_d, row_A, N, col_B);
    cudaDeviceSynchronize();

    printf("BenchMarking.....v8 Transposed A (128x128)\n");
    std::vector<float> timings(100);

    for (int i = 0; i < 100; i++) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        matrixMulTransposedA<<<blocks, threads>>>(A_d, B_d, C_d, row_A, N, col_B);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        cudaEventElapsedTime(&timings[i], start, stop);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    std::sort(timings.begin(), timings.end());
    printf("Timings\n");
    printf("Median kernel time: %f ms\n", timings[50]);
    printf("Min kernel time: %f ms\n", timings[0]);
    printf("Max kernel time: %f ms\n", timings[99]);
    printf("\n");
    printf("GFLOPs\n");
    double medianG = time2GFLOPs(timings[50], row_A, col_B, N);
    double minG = time2GFLOPs(timings[99], row_A, col_B, N);
    double maxG = time2GFLOPs(timings[0], row_A, col_B, N);
    printf("Median GFLOPs: %f\n", medianG);
    printf("Min GFLOPs: %f\n", minG);
    printf("Max GFLOPs: %f\n", maxG);

    float relPerformance = (medianG / cublasPer) * 100;
    std::cout << "Relative to cuBLAS: " << relPerformance << std::endl;
}
