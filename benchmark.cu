

//Switch between CPU only, ARM NEON Optimisation, CUDA Kernel Optimisation
// #define TEST_MODE_CPU    
// #define TEST_MODE_NEON    
#define TEST_MODE_CUDA    


#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <algorithm>
#include <cmath>

#ifdef TEST_MODE_NEON
#include <arm_neon.h>
#endif

using namespace nvinfer1;


struct Detection {
    float x1, y1, x2, y2;
    float score;
    int cls;
};

class SimpleLogger : public ILogger {
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING)
            std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;


__global__
void decodeKernel(const float* out, Detection* dets, int* mask,
                  int numBoxes, int numClasses, float confThresh, int imgW, int imgH)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numBoxes) return;

    const int N = numBoxes;

    float cx = out[0 * N + i];
    float cy = out[1 * N + i];
    float w  = out[2 * N + i];
    float h  = out[3 * N + i];

    float bestScore = 0.f;
    int bestCls = -1;
    int clsOffset = 4 * N;

    for (int c = 0; c < numClasses; ++c) {
        float score = out[clsOffset + c * N + i];
        if (score > bestScore) {
            bestScore = score;
            bestCls = c;
        }
    }

    if (bestScore < confThresh || bestCls < 0) {
        mask[i] = 0;
        return;
    }

    float x1 = cx - w * 0.5f;
    float y1 = cy - h * 0.5f;
    float x2 = cx + w * 0.5f;
    float y2 = cy + h * 0.5f;

    x1 = fmaxf(0.0f, fminf(x1, (float)imgW));
    y1 = fmaxf(0.0f, fminf(y1, (float)imgH));
    x2 = fmaxf(0.0f, fminf(x2, (float)imgW));
    y2 = fmaxf(0.0f, fminf(y2, (float)imgH));

    dets[i].x1   = x1;
    dets[i].y1   = y1;
    dets[i].x2   = x2;
    dets[i].y2   = y2;
    dets[i].score = bestScore;
    dets[i].cls   = bestCls;

    mask[i] = 1;
}

__device__
float devIoU(const Detection& a, const Detection& b) {
    float x1 = fmaxf(a.x1, b.x1);
    float y1 = fmaxf(a.y1, b.y1);
    float x2 = fminf(a.x2, b.x2);
    float y2 = fminf(a.y2, b.y2);

    float inter = fmaxf(0.0f, x2 - x1) * fmaxf(0.0f, y2 - y1);
    float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);

    float denom = areaA + areaB - inter;
    if (denom <= 1e-5f) return 0.0f;
    return inter / denom;
}

__global__
void nmsKernel(const Detection* dets, int numDets, float iouThresh, int* keep)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numDets) return;

    const Detection& di = dets[i];
    bool keep_i = true;

    for (int j = 0; j < numDets; ++j) {
        if (i == j) continue;
        const Detection& dj = dets[j];

        if (dj.score > di.score || (dj.score == di.score && j < i)) {
            float iou = devIoU(di, dj);
            if (iou > iouThresh) {
                keep_i = false;
                break;
            }
        }
    }

    keep[i] = keep_i ? 1 : 0;
}


float computeIoU_CPU(const Detection& a, const Detection& b) {
    float x1 = std::max(a.x1, b.x1);
    float y1 = std::max(a.y1, b.y1);
    float x2 = std::min(a.x2, b.x2);
    float y2 = std::min(a.y2, b.y2);

    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
    float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);

    return inter / (areaA + areaB - inter + 1e-5f);
}

std::vector<Detection> nms_cpu(std::vector<Detection>& dets, float iouThresh) {
    std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
        return a.score > b.score;
    });

    std::vector<Detection> result;
    std::vector<bool> removed(dets.size(), false);

    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) continue;
        result.push_back(dets[i]);

        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (removed[j]) continue;
            if (computeIoU_CPU(dets[i], dets[j]) > iouThresh) {
                removed[j] = true;
            }
        }
    }
    return result;
}

void decode_cpu(const float* out, std::vector<Detection>& det, float confThresh, int numBoxes, int numClasses, int imgW, int imgH) {
    const float *ptrX = out + 0 * numBoxes;
    const float *ptrY = out + 1 * numBoxes;
    const float *ptrW = out + 2 * numBoxes;
    const float *ptrH = out + 3 * numBoxes;
    const float *ptrCls = out + 4 * numBoxes;

    det.clear();

    for(int i = 0; i < numBoxes; i++){
        float bestScore = 0.0f;
        int bestCls = -1;
        for(int c = 0; c < numClasses; c++){
            float score = ptrCls[c * numBoxes + i];
            if(score > bestScore){
                bestScore = score;
                bestCls = c;
            }
        }

        if(bestScore < confThresh || bestCls < 0) continue;

        float x1 = ptrX[i] - ptrW[i] * 0.5f;
        float y1 = ptrY[i] - ptrH[i] * 0.5f;
        float x2 = ptrX[i] + ptrW[i] * 0.5f;
        float y2 = ptrY[i] + ptrH[i] * 0.5f;

        x1 = std::max(0.0f, std::min(x1, (float)imgW));
        y1 = std::max(0.0f, std::min(y1, (float)imgH));
        x2 = std::max(0.0f, std::min(x2, (float)imgW));
        y2 = std::max(0.0f, std::min(y2, (float)imgH));

        if (x1 < x2 && y1 < y2)
            det.push_back(Detection{x1, y1, x2, y2, bestScore, bestCls});
    }
}

#ifdef TEST_MODE_NEON
void decode_neon(const float* out, std::vector<Detection>& det, float confThresh, int numBoxes, int numClasses, int imgW, int imgH) {
    const float *ptrX = out + 0 * numBoxes;
    const float *ptrY = out + 1 * numBoxes;
    const float *ptrW = out + 2 * numBoxes;
    const float *ptrH = out + 3 * numBoxes;
    const float *ptrCls = out + 4 * numBoxes;

    std::vector<float> all_x1(numBoxes);
    std::vector<float> all_y1(numBoxes);
    std::vector<float> all_x2(numBoxes);
    std::vector<float> all_y2(numBoxes);

    float32x4_t v_half = vdupq_n_f32(0.5f);

    for(int i = 0; i < numBoxes; i+=4) {
        float32x4_t v_cx = vld1q_f32(ptrX + i);
        float32x4_t v_cy = vld1q_f32(ptrY + i);
        float32x4_t v_w = vld1q_f32(ptrW + i);
        float32x4_t v_h = vld1q_f32(ptrH + i);

        float32x4_t v_half_w = vmulq_f32(v_w, v_half);
        float32x4_t v_half_h = vmulq_f32(v_h, v_half);

        float32x4_t v_x1 = vsubq_f32(v_cx, v_half_w);
        float32x4_t v_y1 = vsubq_f32(v_cy, v_half_h);
        float32x4_t v_x2 = vaddq_f32(v_cx, v_half_w);
        float32x4_t v_y2 = vaddq_f32(v_cy, v_half_h);

        vst1q_f32(&all_x1[i], v_x1);
        vst1q_f32(&all_y1[i], v_y1);
        vst1q_f32(&all_x2[i], v_x2);
        vst1q_f32(&all_y2[i], v_y2);
    }

    det.clear();
    det.reserve(100);

    for(int i = 0; i < numBoxes; i++) {
        float bestScore = 0.0f;
        int bestCls = -1;
        for(int c = 0; c < numClasses; c++){
            float score = ptrCls[c * numBoxes + i];
            if(score > bestScore){
                bestScore = score;
                bestCls = c;
            }
        }

        if(bestScore < confThresh || bestCls < 0) continue;

        float x1 = std::max(0.0f, std::min(all_x1[i], (float)imgW));
        float y1 = std::max(0.0f, std::min(all_y1[i], (float)imgH));
        float x2 = std::max(0.0f, std::min(all_x2[i], (float)imgW));
        float y2 = std::max(0.0f, std::min(all_y2[i], (float)imgH));

        if (x1 < x2 && y1 < y2) {
            det.push_back(Detection{x1, y1, x2, y2, bestScore, bestCls});
        }
    }
}
#endif


std::vector<char> readFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if(!f.is_open()) return {};
    size_t size = f.tellg();
    std::vector<char> data(size);
    f.seekg(0);
    f.read(data.data(), size);
    return data;
}

cv::Mat preprocess(const cv::Mat& img) {
    cv::Mat r, rgb, f32;
    cv::resize(img, r, cv::Size(640, 640));
    cv::cvtColor(r, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32F, 1.0 / 255.0);
    std::vector<cv::Mat> c(3);
    cv::split(f32, c);
    cv::Mat chw(3, 640 * 640, CV_32F);
    memcpy(chw.ptr(0), c[0].data, 640*640*4);
    memcpy(chw.ptr(1), c[1].data, 640*640*4);
    memcpy(chw.ptr(2), c[2].data, 640*640*4);
    return chw;
}

int main() {
    std::vector<std::string> imagesList = {
        "test.jpg",
        "zidane.jpg",
        "cars.jpg",
        "bicycles.png",
        "skate.png",
        "cars.png",
        "dog_cat.png",
        "donuts.png",
        "bears.png",
        "airplane.png"
    };

    const std::vector<std::string> classNames = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        "hair drier", "toothbrush"
    };

    const std::string windowName = "YOLO Detections";
    cv::namedWindow(windowName, cv::WINDOW_AUTOSIZE);

    std::string enginePath = "yolo11n_fp16.engine";

    auto data = readFile(enginePath);
    if(data.empty()) { std::cerr << "Nu gasesc engine: " << enginePath << "\n"; return 1; }

    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(data.data(), data.size());
    IExecutionContext* ctx = engine->createExecutionContext();

    const char* inputName  = engine->getIOTensorName(0);
    const char* outputName = engine->getIOTensorName(1);
    ctx->setInputShape(inputName, Dims4{1, 3, 640, 640});

    auto outDims = engine->getTensorShape(outputName);
    size_t outSize = 1;
    for (int i = 0; i < outDims.nbDims; ++i) outSize *= outDims.d[i];
    size_t inputSize = 1 * 3 * 640 * 640;

    const int numBoxes = 8400;
    const int numClasses = 80;

    float *dIn = nullptr, *dOut = nullptr;
    cudaMalloc(&dIn, inputSize * sizeof(float));
    cudaMalloc(&dOut, outSize * sizeof(float));

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    ctx->setInputTensorAddress(inputName, dIn);
    ctx->setOutputTensorAddress(outputName, dOut);

    Detection* dDecoded = nullptr;
    int* dMask = nullptr;
    Detection* dNmsIn = nullptr;
    int* dKeep = nullptr;

    cudaMalloc(&dDecoded, numBoxes * sizeof(Detection));
    cudaMalloc(&dMask,    numBoxes * sizeof(int));
    cudaMalloc(&dNmsIn,   numBoxes * sizeof(Detection));
    cudaMalloc(&dKeep,    numBoxes * sizeof(int));

    std::vector<int> hKeep(numBoxes);
    std::vector<Detection> hDecoded(numBoxes);
    std::vector<int> hMask(numBoxes);
    std::vector<float> hOut(outSize);

    // Warmup global
    std::cout << "Se executa warmup...\n";
    cv::Mat dummy = cv::Mat::zeros(640, 640, CV_8UC3);
    cv::Mat dummyPre = preprocess(dummy);
    for (int i = 0; i < 3; ++i) {
        cudaMemcpyAsync(dIn, dummyPre.ptr<float>(), inputSize * sizeof(float), cudaMemcpyHostToDevice, stream);
        ctx->enqueueV3(stream);
        cudaStreamSynchronize(stream);
    }

    std::cout << "Se ruleaza testul in modul: ";
    #ifdef TEST_MODE_CPU
        std::cout << "CPU (Standard C++)\n";
    #elif defined(TEST_MODE_NEON)
        std::cout << "NEON (ARM Optimized)\n";
    #elif defined(TEST_MODE_CUDA)
        std::cout << "CUDA (Full GPU)\n";
    #endif

 
    for (const std::string& imgPath : imagesList) {

        cv::Mat img = cv::imread(imgPath);
        if (img.empty()) {
            std::cerr << "Nu pot citi imaginea " << imgPath << " (sar peste)\n";
            continue;
        }

        std::cout << "Processing: " << imgPath << " ...\n";

        cv::Mat input = preprocess(img);
        const int IMG_W = img.cols;
        const int IMG_H = img.rows;

        int N = 100;
        double tInfer = 0.0;
        double tPost  = 0.0;
        std::vector<Detection> finalDets;

        auto now = []() { return std::chrono::high_resolution_clock::now(); };
        using ms = std::chrono::duration<double, std::milli>;

        for (int iter = 0; iter < N; ++iter) {
            auto t0 = now();
            cudaMemcpyAsync(dIn, input.ptr<float>(), inputSize * sizeof(float), cudaMemcpyHostToDevice, stream);
            ctx->enqueueV3(stream);


            auto t1 = now();

            finalDets.clear();

            #if defined(TEST_MODE_CPU) || defined(TEST_MODE_NEON)
                cudaMemcpyAsync(hOut.data(), dOut, outSize * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                std::vector<Detection> tempDets;

                #ifdef TEST_MODE_CPU
                    decode_cpu(hOut.data(), tempDets, 0.25f, numBoxes, numClasses, IMG_W, IMG_H);
                #else
                    decode_neon(hOut.data(), tempDets, 0.25f, numBoxes, numClasses, IMG_W, IMG_H);
                #endif

                finalDets = nms_cpu(tempDets, 0.45f);

            #elif defined(TEST_MODE_CUDA)
                int threads = 256;
                int blocks = (numBoxes + threads - 1) / threads;

                decodeKernel<<<blocks, threads, 0, stream>>>(dOut, dDecoded, dMask, numBoxes, numClasses, 0.25f, IMG_W, IMG_H);

                cudaMemcpyAsync(hDecoded.data(), dDecoded, numBoxes * sizeof(Detection), cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(hMask.data(), dMask, numBoxes * sizeof(int), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                std::vector<Detection> validDets;
                validDets.reserve(100);
                for(int k=0; k<numBoxes; ++k) {
                    if(hMask[k]) validDets.push_back(hDecoded[k]);
                }

                int numValid = validDets.size();
                if (numValid > 0) {
                    cudaMemcpyAsync(dNmsIn, validDets.data(), numValid * sizeof(Detection), cudaMemcpyHostToDevice, stream);

                    int tNms = 128;
                    int bNms = (numValid + tNms - 1) / tNms;
                    nmsKernel<<<bNms, tNms, 0, stream>>>(dNmsIn, numValid, 0.45f, dKeep);

                    cudaMemcpyAsync(hKeep.data(), dKeep, numValid * sizeof(int), cudaMemcpyDeviceToHost, stream);
                    cudaStreamSynchronize(stream);

                    for(int k=0; k<numValid; ++k) {
                        if(hKeep[k]) finalDets.push_back(validDets[k]);
                    }
                }
            #endif

            auto t2 = now();

            tInfer += std::chrono::duration_cast<ms>(t1 - t0).count();
            tPost  += std::chrono::duration_cast<ms>(t2 - t1).count();
        }

        std::cout << "Avg Inference Time: " << tInfer / N << " ms\n";
        std::cout << "Avg PostProcess Time: " << tPost / N << " ms\n";
        std::cout << "Total Average Time: " << (tInfer + tPost) / N << " ms\n";
        std::cout << "Estimated FPS: " << 1000.0 / ((tInfer + tPost) / N) << "\n";
        std::cout << "Detections last frame: " << finalDets.size() << "\n";

        float scaleX = (float)img.cols / 640.0f;
        float scaleY = (float)img.rows / 640.0f;

        for (const auto& det : finalDets) {
            int x1 = (int)(det.x1 * scaleX);
            int y1 = (int)(det.y1 * scaleY);
            int x2 = (int)(det.x2 * scaleX);
            int y2 = (int)(det.y2 * scaleY);

            x1 = std::max(0, std::min(x1, img.cols - 1));
            y1 = std::max(0, std::min(y1, img.rows - 1));
            x2 = std::max(0, std::min(x2, img.cols - 1));
            y2 = std::max(0, std::min(y2, img.rows - 1));

            cv::Scalar color(0, 255, 0);
            cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);

            std::string label = "Unk";
            if (det.cls >= 0 && det.cls < classNames.size()) {
                label = classNames[det.cls];
            }
            label += " " + std::to_string((int)(det.score * 100)) + "%";

            int baseLine;
            cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            int textY = std::max(y1, labelSize.height);

            cv::rectangle(img, cv::Point(x1, textY - labelSize.height), cv::Point(x1 + labelSize.width, textY + baseLine), color, cv::FILLED);
            cv::putText(img, label, cv::Point(x1, textY), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        }

        double avgTotalTime = (tInfer + tPost) / N;
        cv::putText(img, std::to_string((int)avgTotalTime) + " ms avg", cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);

        cv::imshow(windowName, img);

        if (cv::waitKey(0) == 27) {
            std::cout << "Iesire fortata.\n";
            break;
        }
    }

    cudaFree(dIn); cudaFree(dOut);
    cudaFree(dDecoded); cudaFree(dMask);
    cudaFree(dNmsIn); cudaFree(dKeep);
    delete ctx; delete engine; delete runtime;

    return 0;
}