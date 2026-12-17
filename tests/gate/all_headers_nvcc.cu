// SPDX-License-Identifier: Apache-2.0
// nvcc sm_75 入口的头自洽门：用同一份 all_headers.cpp 以 CUDA 语言编译+链接，
// 确认公共头在 nvcc 13.4 -arch=sm_75 下同样自洽。
#include "all_headers.cpp"
