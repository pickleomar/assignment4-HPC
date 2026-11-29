#include <stdio.h>
#include <cuda_runtime.h>
#ifndef N
#define N 4
#endif
#ifndef TILE_SIZE
#define TILE_SIZE 2
#endif

__global__ void matrixMulTiled(float *A,float *B,float *C,int width){
    __shared__ float sharedA[TILE_SIZE][TILE_SIZE];
    __shared__ float sharedB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y*TILE_SIZE + threadIdx.y;
    int col = blockIdx.x*TILE_SIZE + threadIdx.x;
    float sum=0.0f;

    for(int tile=0; tile<width/TILE_SIZE; tile++){
        sharedA[threadIdx.y][threadIdx.x] = A[row*width+tile*TILE_SIZE+threadIdx.x];
        sharedB[threadIdx.y][threadIdx.x] = B[(tile*TILE_SIZE+threadIdx.y)*width+col];
        __syncthreads();

        for(int k=0;k<TILE_SIZE;k++)
            sum += sharedA[threadIdx.y][k]*sharedB[k][threadIdx.x];
        __syncthreads();
    }
    C[row*width+col]=sum;
}

__global__ void matrixMulGlobal(float *A,float *B,float *C,int width){
    int row=blockIdx.y*blockDim.y + threadIdx.y;
    int col=blockIdx.x*blockDim.x + threadIdx.x;
    float sum = 0.0f;
    for(int k=0;k<width;k++){
        sum += A[row*width+k]*B[k*width+col];
    }
    C[row*width+col]=sum;
}
int main(){
    float A[N*N],B[N*N],C1[N*N],C2[N*N];
    float *d_A,*d_B,*d_C;
    int size=N*N*sizeof(float);

    for(int i=0;i<N*N;i++){
        A[i]=1.0f;
        B[i]=1.0f;
    }
    cudaMalloc(&d_A,size);
    cudaMalloc(&d_B,size);
    cudaMalloc(&d_C,size);

    cudaMemcpy(d_A,A,size,cudaMemcpyHostToDevice);
    cudaMemcpy(d_B,B,size,cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE,TILE_SIZE);
    dim3 grid(N/TILE_SIZE,N/TILE_SIZE);

    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float timeGlobal,timeTiled;

    // warm up
    matrixMulGlobal<<<grid,block>>>(d_A,d_B,d_C,N);
    matrixMulTiled<<<grid,block>>>(d_A,d_B,d_C,N);
    cudaDeviceSynchronize();

    // global memory
    cudaEventRecord(start);

    for(int i=0;i<1000;i++)
        matrixMulGlobal<<<grid,block>>>(d_A,d_B,d_C,N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeGlobal,start,stop);

    cudaMemcpy(C1,d_C,size,cudaMemcpyDeviceToHost);

    // shared memory
    cudaEventRecord(start);

    for(int i=0;i<1000;i++)
        matrixMulTiled<<<grid,block>>>(d_A,d_B,d_C,N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&timeTiled,start,stop);

    cudaMemcpy(C2,d_C,size,cudaMemcpyDeviceToHost);

    printf("N = %d, TILE_SIZE = %d\n",N,TILE_SIZE);

    if(N<=8){
        printf("\nGlobal memory result:\n");
        for(int i=0;i<N;i++){
            for(int j=0;j<N;j++)
                printf("%.1f\t",C1[i*N+j]);
            printf("\n");
        }

        printf("\nShared memory result:\n");
        for(int i=0;i<N;i++){
            for(int j=0;j<N;j++)
                printf("%.1f\t",C2[i*N+j]);
            printf("\n");
        }
    }

    bool same=true;
    for(int i=0;i<N*N;i++){
        if(C1[i]!=C2[i] || C1[i]!=N)
            same=false;
    }

    printf("\nIdentical and correct results: %s\n",same?"YES":"NO");

    printf("Global memory time: %f ms\n",timeGlobal/1000);
    printf("Shared memory time: %f ms\n",timeTiled/1000);
    printf("Speedup: %.2fx\n",timeGlobal/timeTiled);

    printf("\nReads per element of A:\n");
    printf("Global: %d\n",N);
    printf("Tiled: %d\n",N/TILE_SIZE);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
