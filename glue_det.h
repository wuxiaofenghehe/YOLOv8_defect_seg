#pragma once

#include "opencv2/opencv.hpp"
#include <vector>
#include <NvInfer.h> 

using namespace nvinfer1;

#ifdef ALGORITHMSDK_EXPORTS  // 算法导出预处理指令
#define SBT_PROJ_SDK_EXPORTS __declspec(dllexport)  // 算法导出定义
#else
#define SBT_PROJ_SDK_EXPORTS __declspec(dllimport)  // 算法导入定义
#endif

typedef struct DetectInitInput {
	float* device_buffers[2];
	cudaStream_t stream;
	IExecutionContext* context;
	IRuntime* runtime;
	ICudaEngine* engine;
	float* output_buffer_host;
	float* decode_ptr_host;
	float* decode_ptr_device;
	//uint8_t* img_buffer_host;
	//uint8_t* img_buffer_device;
	int model_bboxes;

}DetectInit;

typedef struct glueInput {
	// 新接口
	cv::Mat image; // 共享内存图像
	//std::string typeID;
	std::string fileName; // 文件名，不包含后缀名
	DetectInit modelinput;

}GlueInput;

typedef struct glueOutput
{
	cv::Mat visual;
	int inferFlag = -1;
	bool inferTime = 0.0;
	std::vector<cv::Rect> defectLocate;
}GlueOutput;


extern "C++" SBT_PROJ_SDK_EXPORTS DetectInit modelinit();
extern "C++" SBT_PROJ_SDK_EXPORTS int DetectProcess(GlueInput input, GlueOutput& GlueDefectLocate);
extern "C++" SBT_PROJ_SDK_EXPORTS void DetectRealse(DetectInit modelinput);
