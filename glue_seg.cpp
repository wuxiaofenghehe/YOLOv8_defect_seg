
#include <fstream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include "cuda_utils.h"
#include "logging.h"
#include "model.h"
#include "postprocess.h"
#include "preprocess.h"
#include "utils.h"
#include "json.hpp"

Logger gLogger;
using namespace nvinfer1;
const int kOutputSize = kMaxNumOutputBbox * (sizeof(Detection) - sizeof(float) * 51) / sizeof(float) + 1;
const static int kOutputSegSize = 32 * (kInputH / 4) * (kInputW / 4);

// 读取 JSON 文件并解析为 nlohmann::json
nlohmann::json readJson(const std::string& jsonFilePath) {
    std::ifstream file(jsonFilePath);
    if (!file.is_open()) {
        std::cerr << "Could not open JSON file: " << jsonFilePath << std::endl;
        return nullptr;
    }
    nlohmann::json jsonData;
    file >> jsonData;
    return jsonData;
}

// 从多边形点集计算外接矩形（bounding box）
cv::Rect calculateBoundingBox(const std::vector<cv::Point>& points) {
    return cv::boundingRect(points);
}

// 从 JSON 读取 label 为 "bg" 的多边形，返回其外接矩形集合与整图二值 mask
std::pair<std::vector<cv::Rect>, cv::Mat> getBgBoundingBoxAndMask(const std::string& jsonFilePath,
    const cv::Size& imageSize) {
    auto jsonData = readJson(jsonFilePath);
    if (jsonData.is_null()) {
        return { std::vector<cv::Rect>(), cv::Mat() };
    }

    // 初始化整图大小的 8bit 单通道 mask，初始为全黑（0）
    cv::Mat bgMask = cv::Mat::zeros(imageSize, CV_8UC1);

    std::vector<cv::Rect> boundingBoxes;

    for (const auto& shape : jsonData["shapes"]) {
        if (shape["label"] == "bg") {
            std::vector<cv::Point> points;
            for (const auto& point : shape["points"]) {
                points.emplace_back(point[0].get<int>(), point[1].get<int>());
            }

            // 计算该多边形的外接矩形
            cv::Rect boundingBox = calculateBoundingBox(points);
            boundingBoxes.push_back(boundingBox);
            // 在 bgMask 上填充该多边形区域为白色（255）
            cv::fillPoly(bgMask, std::vector<std::vector<cv::Point>>{points}, cv::Scalar(255));
        }
    }

    return { boundingBoxes, bgMask };
}

// 基于 bgRect 和 bgMask 生成重叠切片，仅保留与 bg 区域相交的切片
std::vector<cv::Rect> generateSlices(const cv::Rect& bgRect, const cv::Mat& bgMask, int sliceSize, float overlap) {
    std::vector<cv::Rect> slices;
    int step = sliceSize * (1 - overlap);

    // 以步长 step 在 bgRect 的宽高方向滑动窗口生成切片
    for (int y = bgRect.y; y < bgRect.y + bgRect.height; y += step) {
        for (int x = bgRect.x; x < bgRect.x + bgRect.width; x += step) {
            int width = std::min(sliceSize, bgRect.x + bgRect.width - x);
            int height = std::min(sliceSize, bgRect.y + bgRect.height - y);

            cv::Rect sliceRect(x, y, width, height);
            // 计算当前切片区域内在 bgMask 上的像素是否包含前景
            cv::Mat sliceMask = bgMask(sliceRect);
            if (cv::countNonZero(sliceMask) > 0) {  // 非零表示与 bg 相交，保留该切片
                slices.push_back(sliceRect);
            }
        }
    }

    return slices;
}

static cv::Rect get_downscale_rect(float bbox[4], float scale) {

    float left = bbox[0];
    float top = bbox[1];
    float right = bbox[0] + bbox[2];
    float bottom = bbox[1] + bbox[3];

    left = left < 0 ? 0 : left;
    top = top < 0 ? 0 : top;
    right = right > kInputW ? kInputW : right;
    bottom = bottom > kInputH ? kInputH : bottom;

    left /= scale;
    top /= scale;
    right /= scale;
    bottom /= scale;
    return cv::Rect(int(left), int(top), int(right - left), int(bottom - top));
}

std::vector<cv::Mat> process_mask1(const float* proto, int proto_size, std::vector<Detection>& dets) {
    // 基于 proto 特征图与每个检测的 mask 向量，重建低分辨率掩码并上采样至输入尺寸
    std::vector<cv::Mat> masks;
    for (size_t i = 0; i < dets.size(); i++) {
        cv::Mat mask_mat = cv::Mat::zeros(kInputH / 4, kInputW / 4, CV_32FC1);
        auto r = get_downscale_rect(dets[i].bbox, 4);
        for (int x = r.x; x < r.x + r.width; x++) {
            for (int y = r.y; y < r.y + r.height; y++) {
                float e = 0.0f;
                for (int j = 0; j < 32; j++) {
                    e += dets[i].mask[j] * proto[j * proto_size / 32 + y * mask_mat.cols + x];
                }
                e = 1.0f / (1.0f + expf(-e));
                mask_mat.at<float>(y, x) = e;
            }
        }
        cv::resize(mask_mat, mask_mat, cv::Size(kInputW, kInputH));
        masks.push_back(mask_mat);
    }
    return masks;
}

cv::Mat scale_mask1(cv::Mat mask, cv::Mat img) {
    int x, y, w, h;
    float r_w = kInputW / (img.cols * 1.0);
    float r_h = kInputH / (img.rows * 1.0);
    if (r_h > r_w) {
        w = kInputW;
        h = r_w * img.rows;
        x = 0;
        y = (kInputH - h) / 2;
    }
    else {
        w = r_h * img.cols;
        h = kInputH;
        x = (kInputW - w) / 2;
        y = 0;
    }
    cv::Rect r(x, y, w, h);
    cv::Mat res;
    cv::resize(mask(r), res, img.size());
    return res;
}

void draw_mask_bw(cv::Mat& img, std::vector<Detection>& dets, std::vector<cv::Mat>& masks) {
    // 构建一个与原图同尺寸的二值掩码图
    cv::Mat img_mask = cv::Mat::zeros(img.size(), CV_8UC1);  // 单通道 8bit 二值图

    for (size_t i = 0; i < dets.size(); i++) {
        cv::Mat scaled_mask = scale_mask1(masks[i], img);
        cv::Rect r = get_rect(img, dets[i].bbox);
        // 在检测框范围内阈值化掩码
        for (int x = r.x; x < r.x + r.width; x++) {
            for (int y = r.y; y < r.y + r.height; y++) {
                float val = scaled_mask.at<float>(y, x);
                if (val > 0.5) {
                    // 概率大于阈值视为前景
                    img_mask.at<uchar>(y, x) = 1;
                }
            }
        }
    }
    // 用黑白两色在原图上可视化（前景为白，背景为黑）
    img.setTo(cv::Vec3b(0x00, 0x00, 0x00));
    img.setTo(cv::Vec3b(0xFF, 0xFF, 0xFF), img_mask);
}

void serialize_engine(std::string& wts_name, std::string& engine_name, std::string& sub_type, float& gd, float& gw,
    int& max_channels) {
    // 直接用 API 构建 YOLOv8 分割引擎并序列化为 plan 文件
    IBuilder* builder = createInferBuilder(gLogger);
    IBuilderConfig* config = builder->createBuilderConfig();
    IHostMemory* serialized_engine = nullptr;

    serialized_engine = buildEngineYolov8Seg(builder, config, DataType::kFLOAT, wts_name, gd, gw, max_channels);

    assert(serialized_engine);
    std::ofstream p(engine_name, std::ios::binary);
    if (!p) {
        std::cout << "could not open plan output file" << std::endl;
        assert(false);
    }
    p.write(reinterpret_cast<const char*>(serialized_engine->data()), serialized_engine->size());

    delete serialized_engine;
    delete config;
    delete builder;
}

void deserialize_engine(std::string& engine_name, IRuntime** runtime, ICudaEngine** engine,
    IExecutionContext** context) {
    // 从 plan 文件反序列化 TensorRT 引擎并创建执行上下文
    std::ifstream file(engine_name, std::ios::binary);
    if (!file.good()) {
        std::cerr << "read " << engine_name << " error!" << std::endl;
        assert(false);
    }
    size_t size = 0;
    file.seekg(0, file.end);
    size = file.tellg();
    file.seekg(0, file.beg);
    char* serialized_engine = new char[size];
    assert(serialized_engine);
    file.read(serialized_engine, size);
    file.close();

    *runtime = createInferRuntime(gLogger);
    assert(*runtime);
    *engine = (*runtime)->deserializeCudaEngine(serialized_engine, size);
    assert(*engine);
    *context = (*engine)->createExecutionContext();
    assert(*context);
    delete[] serialized_engine;
}

void prepare_buffer(ICudaEngine* engine, float** input_buffer_device, float** output_buffer_device,
    float** output_seg_buffer_device, float** output_buffer_host, float** output_seg_buffer_host,
    float** decode_ptr_host, float** decode_ptr_device, std::string cuda_post_process) {
    // 分配并绑定内存：输入张量、检测输出与分割 proto 输出
    assert(engine->getNbBindings() == 3);
    // In order to bind the buffers, we need to know the names of the input and output tensors.
    // Note that indices are guaranteed to be less than IEngine::getNbBindings()
    const int inputIndex = engine->getBindingIndex(kInputTensorName);
    const int outputIndex = engine->getBindingIndex(kOutputTensorName);
    const int outputIndex_seg = engine->getBindingIndex("proto");

    assert(inputIndex == 0);
    assert(outputIndex == 1);
    assert(outputIndex_seg == 2);
    // Create GPU buffers on device
    CUDA_CHECK(cudaMalloc((void**)input_buffer_device, kBatchSize * 3 * kInputH * kInputW * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)output_buffer_device, kBatchSize * kOutputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)output_seg_buffer_device, kBatchSize * kOutputSegSize * sizeof(float)));

    if (cuda_post_process == "c") {
        *output_buffer_host = new float[kBatchSize * kOutputSize];
        *output_seg_buffer_host = new float[kBatchSize * kOutputSegSize];
    }
    else if (cuda_post_process == "g") {
        if (kBatchSize > 1) {
            std::cerr << "Do not yet support GPU post processing for multiple batches" << std::endl;
            exit(0);
        }
        // Allocate memory for decode_ptr_host and copy to device
        *decode_ptr_host = new float[1 + kMaxNumOutputBbox * bbox_element];
        CUDA_CHECK(cudaMalloc((void**)decode_ptr_device, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element)));
    }
}

void infer(IExecutionContext& context, cudaStream_t& stream, void** buffers, float* output, float* output_seg,
    int batchsize, float* decode_ptr_host, float* decode_ptr_device, int model_bboxes,
    std::string cuda_post_process) {
    // 异步执行推理；根据模式将输出拷回 Host 或在 GPU 侧做 decode/NMS
    auto start = std::chrono::system_clock::now();
    context.enqueue(batchsize, buffers, stream, nullptr);
    if (cuda_post_process == "c") {

        std::cout << "kOutputSize:" << kOutputSize << std::endl;
        CUDA_CHECK(cudaMemcpyAsync(output, buffers[1], batchsize * kOutputSize * sizeof(float), cudaMemcpyDeviceToHost,
            stream));
        std::cout << "kOutputSegSize:" << kOutputSegSize << std::endl;
        CUDA_CHECK(cudaMemcpyAsync(output_seg, buffers[2], batchsize * kOutputSegSize * sizeof(float),
            cudaMemcpyDeviceToHost, stream));

        auto end = std::chrono::system_clock::now();
        std::cout << "inference time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count()
            << "ms" << std::endl;
    }
    else if (cuda_post_process == "g") {
        CUDA_CHECK(
            cudaMemsetAsync(decode_ptr_device, 0, sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), stream));
        cuda_decode((float*)buffers[1], model_bboxes, kConfThresh, decode_ptr_device, kMaxNumOutputBbox, stream);
        cuda_nms(decode_ptr_device, kNmsThresh, kMaxNumOutputBbox, stream);  //cuda nms
        CUDA_CHECK(cudaMemcpyAsync(decode_ptr_host, decode_ptr_device,
            sizeof(float) * (1 + kMaxNumOutputBbox * bbox_element), cudaMemcpyDeviceToHost,
            stream));
        auto end = std::chrono::system_clock::now();
        std::cout << "inference and gpu postprocess time: "
            << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << "ms" << std::endl;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
}

int main(int argc, char** argv) {
    cudaSetDevice(kGpuId);
    std::string wts_name = "";
    std::string engine_name = "../weights/yolov8sseg.engine";
    std::string img_dir = "../images/testseg/";
    std::string sub_type = "s";
    std::string cuda_post_process = "c";
    int model_bboxes;
    float gd = 0.33, gw = 0.50;
    int max_channels = 1024;

    // 若提供 wts 则在线构建并序列化引擎；否则从已有 plan 反序列化
    if (!wts_name.empty()) {
        serialize_engine(wts_name, engine_name, sub_type, gd, gw, max_channels);
        return 0;
    }

    // Deserialize the engine from file
    IRuntime* runtime = nullptr;
    ICudaEngine* engine = nullptr;
    IExecutionContext* context = nullptr;
    deserialize_engine(engine_name, &runtime, &engine, &context);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cuda_preprocess_init(kMaxInputImageSize);
    auto out_dims = engine->getBindingDimensions(1);
    model_bboxes = out_dims.d[0];
    // Prepare cpu and gpu buffers
    float* device_buffers[3];
    float* output_buffer_host = nullptr;
    float* output_seg_buffer_host = nullptr;
    float* decode_ptr_host = nullptr;
    float* decode_ptr_device = nullptr;

    //// Read images from directory（示例代码，当前未启用）
    //std::vector<std::string> file_names;
    //if (read_files_in_dir(img_dir.c_str(), file_names) < 0) {
    //    std::cerr << "read_files_in_dir failed." << std::endl;
    //    return -1;
    //}

    prepare_buffer(engine, &device_buffers[0], &device_buffers[1], &device_buffers[2], &output_buffer_host,
        &output_seg_buffer_host, &decode_ptr_host, &decode_ptr_device, cuda_post_process);

    // 读取输入大图并按 JSON 的 bg 区域生成切片列表
    cv::Mat src = cv::imread("../images/1_CCD41.1.bmp");
    cv::Mat drawimage = src.clone();
    std::string jsonDir = "../jsonfile/1_CCD41.1.json";
    cv::Size imageSize = src.size();

    auto slicestarttime = std::chrono::system_clock::now();
    std::pair<std::vector<cv::Rect>, cv::Mat> bgResult = getBgBoundingBoxAndMask(jsonDir, imageSize);
    std::vector<cv::Rect> bgRectes = bgResult.first;
    cv::Mat bgMask = bgResult.second;
    std::vector<cv::Rect> allslices;
    for (cv::Rect bgRect : bgRectes) {
        std::cout << "bgRect size: " << bgRect.size() << std::endl;

        if (bgRect.area() == 0)
            return -2;  // 未找到有效的 bg 区域

        std::vector<cv::Rect> slices = generateSlices(bgRect, bgMask, 512, 0.1);
        allslices.insert(allslices.end(), slices.begin(), slices.end());
    }
    std::vector<cv::Mat> sliceImages;
    for (const auto& sliceRect : allslices) {
        sliceImages.push_back(src(sliceRect).clone());
        cv::rectangle(drawimage, sliceRect, cv::Scalar(0, 255, 0), 2);
    }
    auto sliceendoptime = std::chrono::system_clock::now();
    std::cout << "sliceboxes time: "
        << std::chrono::duration_cast<std::chrono::milliseconds>(sliceendoptime - slicestarttime).count() << "ms"
        << std::endl;
    std::cout << sliceImages.size() << std::endl;

    // src_mask 保存整图的黑白掩码可视化结果
    cv::Mat src_mask(src.size(), CV_8UC3, cv::Scalar(0, 0, 0));

    // // batch predict
    for (size_t i = 0; i < sliceImages.size(); i += kBatchSize) {
        // Get a batch of images
        std::vector<cv::Mat> img_batch;
        std::vector<std::string> img_name_batch;
        for (size_t j = i; j < i + kBatchSize && j < sliceImages.size(); j++) {
            cv::Mat img = sliceImages[j];
            img_batch.push_back(img);
        }
        std::cout << img_batch.size() << std::endl;
        // 预处理
        cuda_batch_preprocess(img_batch, device_buffers[0], kInputW, kInputH, stream);
        // 执行推理
        infer(*context, stream, (void**)device_buffers, output_buffer_host, output_seg_buffer_host, kBatchSize,
            decode_ptr_host, decode_ptr_device, model_bboxes, cuda_post_process);
        std::vector<std::vector<Detection>> res_batch;
        if (cuda_post_process == "c") {
            // CPU 侧做 NMS
            batch_nms(res_batch, output_buffer_host, img_batch.size(), kOutputSize, kConfThresh, kNmsThresh);
            for (size_t b = 0; b < img_batch.size(); b++) {
                auto& res = res_batch[b];
                std::cout << res.size() << std::endl;
                cv::Mat img = img_batch[b];
                cv::Mat img_mask = img.clone();
                std::cout << res.size() << std::endl;
                // 用 proto 和每个检测的 mask 向量重建掩码
                auto masks = process_mask1(&output_seg_buffer_host[b * kOutputSegSize], kOutputSegSize, res);
                draw_mask_bw(img_mask, res, masks);
                // 将切片内的可视化结果拷贝回整图对应位置
                img_mask.copyTo(src_mask(cv::Rect(allslices[i + b].x, allslices[i + b].y, allslices[i + b].width, allslices[i + b].height)));

                /*std::string name = "maskresult_" + std::to_string(i + b) + ".png";
                cv::imwrite(name, img_mask);*/

                std::cout << masks.size() << std::endl;
                /*draw_mask_bbox(img, res, masks, labels_map);*/
                for (size_t j = 0; j < res.size(); j++) {
                    cv::Rect detRoi;
                    cv::Rect r = get_rect(img, res[j].bbox);
                    // 将切片内坐标映射回整图
                    detRoi.x = static_cast<int>(r.x + allslices[i + b].x);
                    detRoi.y = static_cast<int>(r.y + allslices[i + b].y);
                    detRoi.width = static_cast<int>((r.width));
                    detRoi.height = static_cast<int>((r.height));
                    cv::rectangle(drawimage, detRoi, cv::Scalar(0x27, 0xC1, 0x36), 1);
                }
            }
            cv::imwrite("src_mask.jpg", src_mask);
            cv::imwrite("src_detect.jpg", drawimage);
        }
        else if (cuda_post_process == "g") {
            // Process gpu decode and nms results
            // batch_process(res_batch, decode_ptr_host, img_batch.size(), bbox_element, img_batch);
            // TODO: 分割后处理当前尚未在 GPU 侧实现
            std::cerr << "seg_postprocess is not support in gpu right now" << std::endl;
        }
    }

    // Release stream and buffers
    cudaStreamDestroy(stream);
    CUDA_CHECK(cudaFree(device_buffers[0]));
    CUDA_CHECK(cudaFree(device_buffers[1]));
    CUDA_CHECK(cudaFree(device_buffers[2]));
    CUDA_CHECK(cudaFree(decode_ptr_device));
    delete[] decode_ptr_host;
    delete[] output_buffer_host;
    delete[] output_seg_buffer_host;
    cuda_preprocess_destroy();
    // Destroy the engine
    delete context;
    delete engine;
    delete runtime;

    return 0;
}