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
//void processFolder(const std::string& folderPath, GlueInput glueinput) {
//    _mkdir("../output");
//
//    WIN32_FIND_DATAA findFileData;
//    HANDLE hFind = FindFirstFileA((folderPath + "\\*.bmp").c_str(), &findFileData);
//
//    if (hFind == INVALID_HANDLE_VALUE) {
//        std::cerr << "Failed to open folder: " << folderPath << std::endl;
//        return;
//    }
//
//    do {
//        const std::string filePath = folderPath + "\\" + findFileData.cFileName;
//        GlueOutput glueoutput;
//        cv::Mat matImage = cv::imread(filePath);
//        glueinput.image = matImage;
//        glueinput.fileName = extractFileNameWithoutExtension(filePath);
//        DetectProcess(glueinput, glueoutput);
//    } while (FindNextFileA(hFind, &findFileData) != 0);
//
//    FindClose(hFind);
//}
//
//int main(int argc, char** argv) {
//
//    GlueInput glueinput;
//
//    /*auto ConfigData = readJson(glueinput.configPath);*/
//
//    std::string folderPath = "C:\\speedbotpj\\duanjiao\\OP3001\\images";
//    //std::string engine_name = "../weights/bs_8_yolov8s.engine";
//
//    auto starttime = std::chrono::system_clock::now();
//
//    DetectInit modelinput = modelinit();
//    glueinput.modelinput = modelinput;
//
//    processFolder(folderPath, glueinput);
//    auto endtime = std::chrono::system_clock::now();
//    std::cout << "All detect time: "
//        << std::chrono::duration_cast<std::chrono::milliseconds>(endtime - starttime).count() << "ms"
//        << std::endl;
//
//    DetectRealse(modelinput);
//
//    return 0;
//}