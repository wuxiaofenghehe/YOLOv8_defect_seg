//#include <fstream>
//#include <io.h>
//#include <iostream>
//#include <opencv2/opencv.hpp>
//#include <direct.h>
//#include <thread>
//#include "cuda_utils.h"
//#include "logging.h"
//#include "model.h"
//#include "postprocess.h"
//#include "preprocess.h"
//#include "utils.h"
//#include "json.hpp"
//#include "glue_det.h"
//
//Logger gLogger;
//const int kOutputSize = kMaxNumOutputBbox * sizeof(Detection) / sizeof(float) + 1;
//std::mutex mtx;
//
//// 读取JSON文件并解析为nlohmann::json对象
//nlohmann::json readJson(const std::string& jsonFilePath) {
//    std::ifstream file(jsonFilePath);
//    if (!file.is_open()) {
//        std::cerr << "Could not open JSON file: " << jsonFilePath << std::endl;
//        return nullptr;
//    }
//    std::cout << "Suceess open JSON file: " << jsonFilePath << std::endl;
//    nlohmann::json jsonData;
//    file >> jsonData;
//    return jsonData;
//}
//
//// 从多边形点计算bounding box
//cv::Rect calculateBoundingBox(const std::vector<cv::Point>& points) {
//    return cv::boundingRect(points);
//}
//
//// 提取JSON中bg标签的bounding box和mask
//std::pair<std::vector<cv::Rect>, cv::Mat> getBgBoundingBoxAndMask(const std::string& jsonFilePath,
//    const cv::Size& imageSize) {
//    auto jsonData = readJson(jsonFilePath);
//    if (jsonData.is_null()) {
//        return { std::vector<cv::Rect>(), cv::Mat() };
//    }
//
//    cv::Mat bgMask = cv::Mat::zeros(imageSize, CV_8UC1);  // 创建一个空白掩码
//
//    std::vector<cv::Rect> boundingBoxes;
//
//    for (const auto& shape : jsonData["shapes"]) {
//        if (shape["label"] == "bg") {
//            std::vector<cv::Point> points;
//            for (const auto& point : shape["points"]) {
//                points.emplace_back(point[0].get<int>(), point[1].get<int>());
//            }
//
//            // 计算bounding box
//            cv::Rect boundingBox = calculateBoundingBox(points);
//            boundingBoxes.push_back(boundingBox);
//
//            // 在bgMask上绘制多边形并填充
//            cv::fillPoly(bgMask, std::vector<std::vector<cv::Point>>{points}, cv::Scalar(255));
//        }
//    }
//
//    return { boundingBoxes, bgMask };
//}
//
//// 生成切片，并与bgMask做交集，保留相交的切片
//std::vector<cv::Rect> generateSlices(const cv::Rect& bgRect, const cv::Mat& bgMask, int sliceSize, float overlap) {
//    std::vector<cv::Rect> slices;
//    int step = sliceSize * (1 - overlap);
//
//    // 在宽度和高度方向上生成切片
//    for (int y = bgRect.y; y < bgRect.y + bgRect.height; y += step) {
//        for (int x = bgRect.x; x < bgRect.x + bgRect.width; x += step) {
//            int width = std::min(sliceSize, bgRect.x + bgRect.width - x);
//            int height = std::min(sliceSize, bgRect.y + bgRect.height - y);
//            cv::Rect sliceRect(x, y, width, height);
//
//            // 计算当前切片和bgMask的交集
//            cv::Mat sliceMask = bgMask(sliceRect);
//            if (cv::countNonZero(sliceMask) > 0) {  // 如果交集不为空，保留此切片
//                slices.push_back(sliceRect);
//            }
//        }
//    }
//
//    return slices;
//}
//
//void deserialize_engine(std::string& engine_name, IRuntime** runtime, ICudaEngine** engine,
//    IExecutionContext** context) {
//    std::ifstream file(engine_name, std::ios::binary);
//    if (!file.good()) {
//        std::cerr << "read " << engine_name << " error!" << std::endl;
//        assert(false);
//    }
//    size_t size = 0;
//    file.seekg(0, file.end);
//    size = file.tellg();
//    file.seekg(0, file.beg);
//    char* serialized_engine = new char[size];
//    assert(serialized_engine);
//    file.read(serialized_engine, size);
//    file.close();
//
//    *runtime = createInferRuntime(gLogger);
//    assert(*runtime);
//    *engine = (*runtime)->deserializeCudaEngine(serialized_engine, size);
//    assert(*engine);
//    *context = (*engine)->createExecutionContext();
//    assert(*context);
//    delete[] serialized_engine;
//}
//
//void prepare_buffer(ICudaEngine* engine, float** input_buffer_device, float** output_buffer_device,
//    float** output_buffer_host, float** decode_ptr_host, float** decode_ptr_device,
//    std::string cuda_post_process) {
//    assert(engine->getNbBindings() == 2);
//    // In order to bind the buffers, we need to know the names of the input and output tensors.
//    // Note that indices are guaranteed to be less than IEngine::getNbBindings()
//    const int inputIndex = engine->getBindingIndex(kInputTensorName);
//    const int outputIndex = engine->getBindingIndex(kOutputTensorName);
//    assert(inputIndex == 0);
//    assert(outputIndex == 1);
//    // Create GPU buffers on device
//    CUDA_CHECK(cudaMalloc((void**)input_buffer_device, kBatchSize * 3 * kInputH * kInputW * sizeof(float)));
//    CUDA_CHECK(cudaMalloc((void**)output_buffer_device, kBatchSize * kOutputSize * sizeof(float)));
//    if (cuda_post_process == "c") {
//        *output_buffer_host = new float[kBatchSize * kOutputSize];
//    }
//    else if (cuda_post_process == "g") {
//        if (kBatchSize > 1) {
//            std::cerr << "Do not yet support GPU post processing for multiple batches" << std::endl;
//            exit(0);
//        }
//        // Allocate memory for decode_ptr_host and copy to device
//        *decode_ptr_host = new float[1 + kMaxNumOutputBbox * bbox_element];
//        CUDA_CHECK(cudaMalloc((void**)decode_ptr_device, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element)));
//    }
//}
//
//void infer(IExecutionContext& context, cudaStream_t& stream, void** buffers, float* output, int batchsize,
//    float* decode_ptr_host, float* decode_ptr_device, int model_bboxes, std::string cuda_post_process) {
//    // infer on the batch asynchronously, and DMA output back to host
//    auto start = std::chrono::system_clock::now();
//    context.enqueue(batchsize, buffers, stream, nullptr);
//    if (cuda_post_process == "c") {
//        CUDA_CHECK(cudaMemcpyAsync(output, buffers[1], batchsize * kOutputSize * sizeof(float), cudaMemcpyDeviceToHost,
//            stream));
//        auto end = std::chrono::system_clock::now();
//        std::cout << "inference time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
//            << "ms" << std::endl;
//    }
//    else if (cuda_post_process == "g") {
//        CUDA_CHECK(
//            cudaMemsetAsync(decode_ptr_device, 0, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), stream));
//        cuda_decode((float*)buffers[1], model_bboxes, kConfThresh, decode_ptr_device, kMaxNumOutputBbox, stream);
//        cuda_nms(decode_ptr_device, kNmsThresh, kMaxNumOutputBbox, stream);  //cuda nms
//        CUDA_CHECK(cudaMemcpyAsync(decode_ptr_host, decode_ptr_device,
//            sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), cudaMemcpyDeviceToHost,
//            stream));
//        auto end = std::chrono::system_clock::now();
//        std::cout << "inference and gpu postprocess time: "
//            << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << "ms" << std::endl;
//    }
//
//    CUDA_CHECK(cudaStreamSynchronize(stream));
//}
//
//int extractNumberFromFilename(const std::string& filename) {
//    size_t pos = filename.find_last_of('_'); // 找到最后一个下划线的位置
//    if (pos == std::string::npos) {
//        std::cerr << "Invalid filename format: " << filename << std::endl;
//        return -1; // 返回错误值
//    }
//
//    std::string numberStr = filename.substr(pos + 4); // 提取下划线后面的数字部分
//    size_t dotPos = numberStr.find('.'); // 找到小数点的位置
//    if (dotPos != std::string::npos) {
//        numberStr = numberStr.substr(0, dotPos); // 截取小数点前面的部分
//    }
//
//    try {
//        int number = std::stoi(numberStr); // 将字符串转换为整数
//        return number;
//    }
//    catch (const std::invalid_argument& e) {
//        std::cerr << "Failed to convert string to integer: " << numberStr << std::endl;
//        return -1; // 返回错误值
//    }
//}
//
//int DetectProcess(GlueInput input, GlueOutput& GlueDefectLocate) {
//    if (input.image.empty())
//        return -1;
//
//    if (input.image.cols != 5472 && input.image.rows != 3648)
//        return -2;
//
//    if (GlueDefectLocate.visual.empty())
//        input.image.copyTo(GlueDefectLocate.visual);
//
//    std::string cuda_post_process = "c";
//
//    cv::Mat src = input.image.clone();
//    std::string jsonFilepath = jsonPath + input.fileName + ".json";
//
//    cv::Size imageSize = src.size();
//    std::pair<std::vector<cv::Rect>, cv::Mat> bgResult = getBgBoundingBoxAndMask(jsonFilepath, imageSize);
//    std::vector<cv::Rect> bgRectes = bgResult.first;
//    cv::Mat bgMask = bgResult.second;
//
//    std::vector<cv::Rect> allslices;
//    auto starttime = std::chrono::system_clock::now();
//    for (cv::Rect bgRect : bgRectes) {
//        std::cout << "bgRect size: " << bgRect.size() << std::endl;
//
//        if (bgRect.area() == 0)
//            return -2;  // 如果没有找到bg标签，返回错误
//
//        std::vector<cv::Rect> slices = generateSlices(bgRect, bgMask, 512, 0.1);
//        allslices.insert(allslices.end(), slices.begin(), slices.end());
//    }
//
//    std::vector<cv::Mat> sliceImages;
//    for (const auto& sliceRect : allslices) {
//        sliceImages.push_back(src(sliceRect).clone());
//        cv::rectangle(GlueDefectLocate.visual, sliceRect, cv::Scalar(0, 255, 0), 2);
//    }
//    auto sliceendoptime = std::chrono::system_clock::now();
//    std::cout << sliceImages.size() << std::endl;
//
//    // batch predict
//    /*#pragma omp parallel for num_threads(4)*/
//    {
//        /*std::lock_guard<std::mutex> lock(mtx);*/
//        for (size_t i = 0; i < sliceImages.size(); i += kBatchSize) {
//            // Get a batch of images
//            std::vector<cv::Mat> img_batch;
//            for (size_t j = i; j < i + kBatchSize && j < sliceImages.size(); j++) {
//                cv::Mat img = sliceImages.at(j);
//                img_batch.push_back(img);
//            }
//            // Preprocess
//            cuda_batch_preprocess(img_batch, input.modelinput.device_buffers[0], kInputW, kInputH, input.modelinput.stream);
//            // Run inference
//            infer(*input.modelinput.context, input.modelinput.stream, (void**)input.modelinput.device_buffers, input.modelinput.output_buffer_host, kBatchSize, input.modelinput.decode_ptr_host,
//                input.modelinput.decode_ptr_device, input.modelinput.model_bboxes, cuda_post_process);
//            std::vector<std::vector<Detection>> res_batch;
//
//            int number = extractNumberFromFilename(input.fileName);
//
//            // NMS
//            batch_nms(res_batch, input.modelinput.output_buffer_host, img_batch.size(), kOutputSize, kConfThresh, kNmsThresh);
//
//            // Draw bounding boxes
//            {
//                std::lock_guard<std::mutex> lock(mtx);
//                for (size_t index = 0; index < img_batch.size(); index++) {
//                    auto& res = res_batch[index];
//                    std::cout << res_batch[index].size() << std::endl;
//                    cv::Mat img = img_batch[index];
//                    std::lock_guard<std::mutex> lock(mtx);  // 锁定
//                    for (size_t j = 0; j < res.size(); j++) {
//                        cv::Rect detRoi;
//                        cv::Rect r = get_rect(img, res[j].bbox);
//
//                        // 映射检测框到原图
//                        detRoi.x = static_cast<int>(r.x + allslices[i + index].x);
//                        detRoi.y = static_cast<int>(r.y + allslices[i + index].y);
//                        detRoi.width = static_cast<int>((r.width));
//                        detRoi.height = static_cast<int>((r.height));
//                        GlueDefectLocate.defectLocate.push_back(detRoi);
//                        cv::rectangle(GlueDefectLocate.visual, detRoi, cv::Scalar(0, 0, 255), 1);
//                        cv::Point textOrg(detRoi.x, detRoi.y - 5); // 在矩形上方20像素处
//                        cv::putText(GlueDefectLocate.visual, input.fileName, textOrg, cv::FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 0.8, cv::LINE_AA);
//
//                    }
//                }
//            }
//        }
//    }
//    //std::string outFilepath = "../output/" + input.fileName + ".png";
//    //cv::imwrite(outFilepath, GlueDefectLocate.visual);
//
//    auto endoptime = std::chrono::system_clock::now();
//    std::cout << "Sigle Image inference time: " << std::chrono::duration_cast<std::chrono::milliseconds>(endoptime - starttime).count() << "ms" << std::endl;
//
//    return 0;
//}
//
//std::string extractFileNameWithoutExtension(const std::string& filePath) {
//    // 找到路径中的最后一个反斜杠
//    size_t lastSlashPos = filePath.find_last_of("\\/");
//
//    // 提取文件名
//    std::string fileName = filePath.substr(lastSlashPos + 1);
//
//    // 查找最后一个点号的位置
//    size_t dotPos = fileName.find_last_of('.');
//
//    // 如果找到了点号，则移除扩展名
//    if (dotPos != std::string::npos) {
//        fileName = fileName.substr(0, dotPos);
//    }
//
//    return fileName;
//}
//
////void processFolder(const std::string& folderPath, GlueInput glueinput) {
////    _mkdir("../output");
////
////    WIN32_FIND_DATAA findFileData;
////    HANDLE hFind = FindFirstFileA((folderPath + "\\*.bmp").c_str(), &findFileData);
////
////    if (hFind == INVALID_HANDLE_VALUE) {
////        std::cerr << "Failed to open folder: " << folderPath << std::endl;
////        return;
////    }
////
////    do {
////        const std::string filePath = folderPath + "\\" + findFileData.cFileName;
////        GlueOutput glueoutput;
////        cv::Mat matImage = cv::imread(filePath);
////        glueinput.image = matImage;
////        glueinput.fileName = extractFileNameWithoutExtension(filePath);
////        DetectProcess(glueinput, glueoutput);
////    } while (FindNextFileA(hFind, &findFileData) != 0);
////
////    FindClose(hFind);
////}
//
//// 处理单个文件的函数
//void processFile(const std::string filePath, GlueInput& glueinput, GlueOutput glueoutput) {
//    /*GlueOutput glueoutput;*/
//    cv::Mat matImage = cv::imread(filePath);
//    glueinput.image = matImage;
//    glueinput.fileName = extractFileNameWithoutExtension(filePath);
//    //DetectProcess(glueinput, glueoutput);
//    //cv::imwrite("../output/" + glueinput.fileName + ".png", glueoutput.visual);
//    // 处理图像并绘制检测框
//    if (DetectProcess(glueinput, glueoutput) == 0) {
//        /*for (size_t j = 0; j < glueoutput.defectLocate.size(); j++) {
//            cv::rectangle(glueoutput.visual, glueoutput.defectLocate.at(j), cv::Scalar(0, 0, 255), 1);
//        }*/
//        cv::imwrite("../outputmt/" + glueinput.fileName + ".png", glueoutput.visual);
//    }
//}
//
//// 处理文件夹的函数
//void processFolder(const std::string& folderPath, int numThreads = 1) {
//    _mkdir("../outputmt");
//
//    WIN32_FIND_DATAA findFileData;
//    HANDLE hFind = FindFirstFileA((folderPath + "\\*.bmp").c_str(), &findFileData);
//
//    if (hFind == INVALID_HANDLE_VALUE) {
//        std::cerr << "Failed to open folder: " << folderPath << std::endl;
//        return;
//    }
//
//    std::vector<std::thread> threads;
//    std::vector<GlueInput> glueInputs(numThreads);
//    std::vector<GlueOutput> glueOutputs(numThreads);
//
//    // 根据用户指定的线程数量初始化 GlueInput 和 modelinput
//    for (int i = 0; i < numThreads; ++i) {
//        glueInputs[i].modelinput = modelinit();
//    }
//
//    int fileIndex = 0;
//
//    do {
//        const std::string filePath = folderPath + "\\" + findFileData.cFileName;
//        // 每个线程处理不同的图片文件
//        threads.emplace_back(processFile, filePath, std::ref(glueInputs[fileIndex % numThreads]), glueOutputs[fileIndex % numThreads]);
//        fileIndex++;
//
//        // 如果线程数达到了 numThreads，则等待所有线程完成后再继续
//        if (threads.size() == numThreads) {
//            for (auto& t : threads) {
//                t.join();
//            }
//            threads.clear();  // 清空线程队列
//        }
//    } while (FindNextFileA(hFind, &findFileData) != 0);
//
//    // 等待剩余未处理的线程
//    for (auto& t : threads) {
//        t.join();
//    }
//
//    FindClose(hFind);
//
//    // 释放所有 GlueInput 实例和对应的 modelinput
//    for (auto& glueinput : glueInputs) {
//        DetectRealse(glueinput.modelinput);
//    }
//}
//
//DetectInit modelinit() {
//    std::string engine_name = std::string(modelPath);
//    DetectInit modelInput;
//    // Deserialize the engine from file
//    IRuntime* runtime = nullptr;
//    ICudaEngine* engine = nullptr;
//    IExecutionContext* context = nullptr;
//    //uint8_t *img_buffer_host = nullptr;
//    //uint8_t *img_buffer_device = nullptr;
//    deserialize_engine(engine_name, &runtime, &engine, &context);
//
//    cudaStream_t stream;
//    CUDA_CHECK(cudaStreamCreate(&stream));
//    cuda_preprocess_init(kMaxInputImageSize);
//
//    // Prepare cpu and gpu buffers
//    float* device_buffers[2];
//    float* output_buffer_host = nullptr;
//    float* decode_ptr_host = nullptr;
//    float* decode_ptr_device = nullptr;
//    auto out_dims = engine->getBindingDimensions(1);
//    int model_bboxes = out_dims.d[0];
//    prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &output_buffer_host, &decode_ptr_host,
//        &decode_ptr_device, "c");
//
//    modelInput.device_buffers[0] = device_buffers[0];
//    modelInput.device_buffers[1] = device_buffers[1];
//    modelInput.stream = stream;
//    modelInput.context = context;
//    modelInput.engine = engine;
//    modelInput.runtime = runtime;
//    modelInput.output_buffer_host = output_buffer_host;
//    modelInput.decode_ptr_host = decode_ptr_host;
//    modelInput.decode_ptr_device = decode_ptr_device;
//    modelInput.model_bboxes = model_bboxes;
//
//
//    return modelInput;
//}
//
//void DetectRealse(DetectInit modelinput) {
//    // Release stream and buffers
//    cudaStreamDestroy(modelinput.stream);
//    CUDA_CHECK(cudaFree(modelinput.device_buffers[0]));
//    CUDA_CHECK(cudaFree(modelinput.device_buffers[1]));
//    CUDA_CHECK(cudaFree(modelinput.decode_ptr_device));
//    delete[] modelinput.decode_ptr_host;
//    delete[] modelinput.output_buffer_host;
//    cuda_preprocess_destroy();
//    // Destroy the engine
//    delete modelinput.context;
//    delete modelinput.engine;
//    delete modelinput.runtime;
//}
//
////int main(int argc, char** argv) {
////
////    //GlueInput glueinput;
////    //std::string folderPath = "C:\\speedbotpj\\duanjiao\\OP3001\\images";
////    //auto starttime = std::chrono::system_clock::now();
////    //DetectInit modelinput = modelinit();
////    //glueinput.modelinput = modelinput;
////    //processFolder(folderPath, glueinput);
////    //auto endtime = std::chrono::system_clock::now();
////    //std::cout << "All detect time: "
////    //    << std::chrono::duration_cast<std::chrono::milliseconds>(endtime - starttime).count() << "ms"
////    //    << std::endl;
////    //DetectRealse(modelinput);
////
////
////    std::string imagePath = "C:\\Users\\Speedcab\\Desktop\\174122";
////    int numThreads = 4; // 设定线程数量
////    auto starttime = std::chrono::system_clock::now();
////    // 启用多线程处理
////    processFolder(imagePath, numThreads);
////    auto endtime = std::chrono::system_clock::now();
////    std::cout << "All detect time: "
////        << std::chrono::duration_cast<std::chrono::milliseconds>(endtime - starttime).count() << "ms"
////        << std::endl;
////
////    //GlueInput glueinput;
////    //GlueOutput glueoutput;
////    //std::string imageFile = "../images/1_CCD41.1.bmp";
////    //cv::Mat matImage = cv::imread(imageFile);
////    //glueinput.image = matImage;
////    //glueinput.fileName = "1_CCD41.1";
////    //int result = gluedetect(glueinput, glueoutput);
////
////    //// 检查结果
////    //if (result == 0) {
////    //    std::cout << "Glue detection completed successfully." << std::endl;
////    //    // 在 output.visual 中可以查看检测后的图像
////    //    cv::imwrite("output_visual.jpg", glueoutput.visual);
////
////    //}
////    //else {
////    //    std::cerr << "Glue detection failed with error code: " << result << std::endl;
////    //}
////
////    return 0;
////}