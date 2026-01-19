import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import time

ENGINE_PATH = "yolo11n_fp16.engine"
IMG_SIZE = 640
N = 500

cuda.init()
device = cuda.Device(0)
cuda_context = device.make_context()  

TRT_LOGGER = trt.Logger(trt.Logger.ERROR)

def load_engine(path):
    with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        return runtime.deserialize_cuda_engine(f.read())

engine = load_engine(ENGINE_PATH)
context = engine.create_execution_context()

input_name = None
output_name = None

for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    mode = engine.get_tensor_mode(name)
    if mode == trt.TensorIOMode.INPUT:
        input_name = name
    else:
        output_name = name

print("Input: ", input_name)
print("Output: ", output_name)

output_shape = tuple(engine.get_tensor_shape(output_name))

def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[None, :]
    img = np.ascontiguousarray(img) 
    return img

img = cv2.imread("test.jpg")
img = preprocess(img)

d_input = cuda.mem_alloc(img.nbytes)
host_output = np.empty(output_shape, dtype=np.float32)
d_output = cuda.mem_alloc(host_output.nbytes)

stream = cuda.Stream()

context.set_tensor_address(input_name, int(d_input))
context.set_tensor_address(output_name, int(d_output))

try:
    for _ in range(20):
        cuda.memcpy_htod_async(d_input, img, stream)
        context.execute_async_v3(stream.handle)
        cuda.memcpy_dtoh_async(host_output, d_output, stream)
        stream.synchronize()

    start = time.time()
    for _ in range(N):
        cuda.memcpy_htod_async(d_input, img, stream)
        context.execute_async_v3(stream.handle)
        cuda.memcpy_dtoh_async(host_output, d_output, stream)
        stream.synchronize()
    end = time.time()

    fps = N / (end - start)
    print(f"\nFPS TensorRT FP16 = {fps:.2f}")

finally:   
    cuda_context.pop()
    del cuda_context

