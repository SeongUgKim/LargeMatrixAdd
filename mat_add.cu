#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#define ROW_SIZE (32)
#define COL_SIZE (32)
#define MAT_SIZE (ROW_SIZE*COL_SIZE)

#define ID2INDEX(_row, _col) (_row * COL_SIZE + _col)

enum ThreadLayout
{
	G1D_B1D = 0,
	G2D_B1D,
	G2D_B2D,
	NUM_LAYOUTS
};

__global__ void MatAddKernel_2D2D(float* dA, float* dB, float* dC)
{
	unsigned int col = threadIdx.x + (blockIdx.x * blockDim.x);
	unsigned int row = threadIdx.y + (blockIdx.y * blockDim.y);
	unsigned int index = ID2INDEX(row, col);
	if (col < COL_SIZE && row < ROW_SIZE)
	{
		dC[index] = dA[index] + dB[index];
	}
}

__global__ void MatAddKernel_1D1D(float* dA, float* dB, float* dC)
{
	unsigned int col = threadIdx.x + blockIdx.x * blockDim.x;
	if (col < COL_SIZE)
	{
		for (int row = 0; row < ROW_SIZE; ++row)
		{
			int index = ID2INDEX(row, col);
			dC[index] = dA[index] + dB[index];
		}
	}
}

__global__ void MatAddKernel_2D1D(float* dA, float* dB, float* dC)
{
	unsigned int col = threadIdx.x + (blockDim.x * blockIdx.x);
	unsigned int row = blockIdx.y;
	unsigned int index = ID2INDEX(row, col);
	if (col < COL_SIZE && row < ROW_SIZE)
	{
		dC[index] = dA[index] + dB[index];
	}
}

void MatAddGPU_2D1D(float* _dA, float* _dB, float* _dC)
{
	dim3 blockDim(32);
	dim3 gridDim((ceil((float)COL_SIZE / blockDim.x), ROW_SIZE));
	return MatAddKernel_2D1D << <gridDim, blockDim >> > (_dA, _dB, _dC);
}

void MatAddGPU_2D2D(float* _dA, float* _dB, float* _dC)
{
	dim3 blockDim(32, 32);
	dim3 gridDim(ceil((float)COL_SIZE / blockDim.x), ceil((float)ROW_SIZE / blockDim.y));
	MatAddKernel_2D2D << <gridDim, blockDim >> > (_dA, _dB, _dC);
}

void MatAddGPU_1D1D(float* _dA, float* _dB, float* _dC)
{
	dim3 blockDim(32);
	dim3 gridDim(ceil((float)COL_SIZE / blockDim.x));
	return MatAddKernel_1D1D << <gridDim, blockDim >> > (_dA, _dB, _dC);
}

int main(void)
{
	float* A;
	float* B;
	float* C[4];
	float* hC;

	float* dA;
	float* dB;
	float* dC;

	// host memory allocation
	A = new float[MAT_SIZE];
	B = new float[MAT_SIZE];
	for (int i = 0; i < NUM_LAYOUTS; ++i)
	{
		C[i] = new float[MAT_SIZE];
	}
	hC = new float[MAT_SIZE];
	memset(A, 0, sizeof(float) * MAT_SIZE);
	memset(B, 0, sizeof(float) * MAT_SIZE);
	memset(hC, 0, sizeof(float) * MAT_SIZE);
	for (int i = 0; i < NUM_LAYOUTS; ++i)
	{
		memset(C[i], 0, sizeof(float) * MAT_SIZE);
	}


	cudaMalloc(&dA, sizeof(float) * MAT_SIZE);
	cudaMalloc(&dB, sizeof(float) * MAT_SIZE);
	cudaMalloc(&dC, sizeof(float) * MAT_SIZE);
	cudaMemset(dA, 0, sizeof(float) * MAT_SIZE);
	cudaMemset(dB, 0, sizeof(float) * MAT_SIZE);
	cudaMemset(dC, 0, sizeof(float) * MAT_SIZE);

	for (int i = 0; i < MAT_SIZE; ++i)
	{
		A[i] = rand() % 100;
		B[i] = rand() % 100;
	}

	// check host poerformance
	for (int row = 0; row < ROW_SIZE; ++row)
	{
		for (int col = 0; col < COL_SIZE; ++col)
		{
			hC[ID2INDEX(row, col)] = A[ID2INDEX(row, col)] + B[ID2INDEX(row, col)];
		}
	}

	// copy the input matrices from host memory to device memory
	cudaMemcpy(dA, A, sizeof(float) * MAT_SIZE, cudaMemcpyHostToDevice);
	cudaMemcpy(dB, B, sizeof(float) * MAT_SIZE, cudaMemcpyHostToDevice);

	// kernel call
	MatAddGPU_2D2D(dA, dB, dC);
	cudaDeviceSynchronize();
	cudaMemcpy(C[G2D_B2D], dC, sizeof(float) * MAT_SIZE, cudaMemcpyDeviceToHost);

	MatAddGPU_1D1D(dA, dB, dC);
	cudaDeviceSynchronize();
	cudaMemcpy(C[G1D_B1D], dC, sizeof(float) * MAT_SIZE, cudaMemcpyDeviceToHost);

	MatAddGPU_1D1D(dA, dB, dC);
	cudaDeviceSynchronize();
	cudaMemcpy(C[G2D_B1D], dC, sizeof(float) * MAT_SIZE, cudaMemcpyDeviceToHost);

	bool isCorrect = true;
	for (int layout = 0; layout < NUM_LAYOUTS; ++layout)
	{
		isCorrect = true;
		for (int i = 0; i < MAT_SIZE; ++i)
		{
			if (hC[i] != C[layout][i])
			{
				isCorrect = false;
				break;
			}
		}
	}
	if (isCorrect)
	{
		printf("kernel works well\n");
	}
	else
	{
		printf("kernel fails to make correct result\n");
	}

	delete[] A;
	delete[] B;
	for (int i = 0; i < NUM_LAYOUTS; ++i)
	{
		delete[] C[i];
	}
	delete[] hC;
	cudaFree(dA);
	cudaFree(dB);
	cudaFree(dC);

	return 0;
}


