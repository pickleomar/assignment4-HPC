#include <stdio.h>
#include <cuda_runtime.h>
#define TILE_SIZE 2
#define N 8
__global__ void matrixMulTiled(float *A, float *B,float *C, int width) {

    __shared__ float sharedA[TILE_SIZE][TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    for (int tile = 0; tile < width / TILE_SIZE; tile++) {
        sharedA[threadIdx.y][threadIdx.x] = A[row * width + tile * TILE_SIZE + threadIdx.x];
        sharedB[threadIdx.y][threadIdx.x] = B[(tile * TILE_SIZE + threadIdx.y) * width + col];
        __syncthreads();
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += sharedA[threadIdx.y][k] * sharedB[k][threadIdx.x];
        }
        __syncthreads();
    }
    C[row * width + col] = sum;
}

int main() {
    float A[N * N], B[N * N], C[N * N];
    float *d_A, *d_B, *d_C;
    size_t size = N * N * sizeof(float);
    for (int i = 0; i < N * N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(N / TILE_SIZE, N / TILE_SIZE);

    matrixMulTiled<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    printf("Matrix C:\n");

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            printf("%.1f\t", C[i * N + j]);
        }
        printf("\n");
    }
    printf("Shared memory per block: %zu bytes\n",2*TILE_SIZE*TILE_SIZE*sizeof(float));
    printf("Threads per block: %d\n",TILE_SIZE*TILE_SIZE);
    printf("Synchronizations per block: %d\n",2*N/TILE_SIZE);
    printf("Global reads per element of A: %d\n",N/TILE_SIZE);
    printf("\nGrid dimensions: %d x %d\n", grid.x, grid.y);
    printf("Block dimensions: %d x %d\n", block.x, block.y);
    printf("Total blocks: %d\n", grid.x * grid.y);
    printf("Total threads: %d\n", grid.x * grid.y * block.x * block.y);
    printf("Phases per block: %d\n", N / TILE_SIZE);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    return 0;
}
