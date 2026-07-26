<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/pytorch/pytorch/raw/main/docs/source/_static/img/pytorch-logo-light.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://github.com/pytorch/pytorch/raw/main/docs/source/_static/img/pytorch-logo-dark.png" />
  <img src="https://github.com/pytorch/pytorch/raw/main/docs/source/_static/img/pytorch-logo-dark.png" alt="PyTorch 标志" />
</picture>

--------------------------------------------------------------------------------

PyTorch 是一个 Python 软件包，提供两大高级特性：  
- 张量（Tensor）计算（类似 NumPy），并具备强大的 GPU 加速能力；  
- 基于“记录带”（tape-based）自动微分机制构建的深度神经网络。

您可根据需要，无缝复用熟悉的 Python 库（如 NumPy、SciPy 和 Cython）来扩展 PyTorch 功能。

我们的主干分支健康状态（持续集成信号）可在 [hud.pytorch.org](https://hud.pytorch.org/ci/pytorch/pytorch/main) 查看。

<!-- toc -->

- [关于 PyTorch 的更多介绍](#关于-pytorch-的更多介绍)
  - [面向 GPU 的张量库](#面向-gpu-的张量库)
  - [动态神经网络：基于记录带的自动微分](#动态神经网络基于记录带的自动微分)
  - [Python 优先](#python-优先)
  - [命令式编程体验](#命令式编程体验)
  - [快速且轻量](#快速且轻量)
  - [无痛扩展](#无痛扩展)
- [安装](#安装)
  - [预编译二进制包](#预编译二进制包)
    - [NVIDIA Jetson 平台支持](#nvidia-jetson-平台支持)
  - [从源码构建](#从源码构建)
    - [前置依赖](#前置依赖)
      - [NVIDIA CUDA 支持](#nvidia-cuda-支持)
      - [AMD ROCm 支持](#amd-rocm-支持)
      - [Intel GPU 支持](#intel-gpu-支持)
    - [获取 PyTorch 源码](#获取-pytorch-源码)
    - [安装依赖项](#安装依赖项)
    - [安装 PyTorch](#安装-pytorch)
      - [调整构建选项（可选）](#调整构建选项可选)
  - [Docker 镜像](#docker-镜像)
    - [使用预构建镜像](#使用预构建镜像)
    - [自行构建镜像](#自行构建镜像)
  - [构建文档](#构建文档)
    - [CI 错误排查](#ci-错误排查)
    - [生成 PDF 文档](#生成-pdf-文档)
  - [历史版本](#历史版本)
- [快速入门](#快速入门)
- [资源](#资源)
- [交流渠道](#交流渠道)
- [发布与贡献](#发布与贡献)
- [团队成员](#团队成员)
- [许可证](#许可证)

<!-- tocstop -->

## 关于 PyTorch 的更多介绍

[学习 PyTorch 基础知识](https://pytorch.org/tutorials/beginner/basics/intro.html)

从底层结构来看，PyTorch 是一个由以下核心组件构成的库：

| 组件 | 描述 |
| ---- | --- |
| [**torch**](https://pytorch.org/docs/stable/torch.html) | 类似 NumPy 的张量库，原生支持 GPU 加速 |
| [**torch.autograd**](https://pytorch.org/docs/stable/autograd.html) | 基于“记录带”的自动微分库，支持 `torch` 中所有可微分的张量运算 |
| [**torch.jit**](https://pytorch.org/docs/stable/jit.html) | 编译栈（TorchScript），可将 PyTorch 代码转换为可序列化、可优化的模型 |
| [**torch.nn**](https://pytorch.org/docs/stable/nn.html) | 深度集成 autograd 的神经网络库，专为极致灵活性而设计 |
| [**torch.multiprocessing**](https://pytorch.org/docs/stable/multiprocessing.html) | Python 多进程模块的增强版，支持跨进程共享 `torch.Tensor` 内存（适用于数据加载和 Hogwild 训练等场景） |
| [**torch.utils**](https://pytorch.org/docs/stable/data.html) | 包含 `DataLoader` 等实用工具函数，提升开发便利性 |

通常，PyTorch 主要用于以下两种场景：

- 替代 NumPy，以充分利用 GPU 算力；
- 作为深度学习研究平台，在保证极致灵活性的同时提供卓越性能。

进一步说明如下：

### 面向 GPU 的张量库

如果您使用过 NumPy，那么您已经接触过张量（即 `ndarray`）。

![张量示意图](https://github.com/pytorch/pytorch/raw/main/docs/source/_static/img/tensor_illustration.png)

PyTorch 提供的张量既可驻留在 CPU 上，也可部署在 GPU 上，并能带来数量级的计算加速。

我们提供了丰富的张量操作函数，涵盖切片、索引、数学运算、线性代数、归约（reduction）等，全面满足科学计算需求——而且全部经过高度优化，运行飞快！

### 动态神经网络：基于记录带的自动微分

PyTorch 构建神经网络的方式独具特色：它像一台“磁带录音机”，先记录前向计算过程，再回放以执行反向传播。

主流框架（如 TensorFlow、Theano、Caffe 和 CNTK）大多采用静态图范式：用户需预先定义完整网络结构，并反复复用该结构。若需修改网络行为（例如动态控制流或条件分支），往往必须推倒重来。

而 PyTorch 采用**反向模式自动微分（reverse-mode autodiff）** 技术，让您能任意、即时地更改网络逻辑，零延迟、零开销。该设计灵感源自多篇前沿研究论文，以及早期开源项目如 [torch-autograd](https://github.com/twitter/torch-autograd)、[autograd](https://github.com/HIPS/autograd) 和 [Chainer](https://chainer.org) 等。

尽管该技术并非 PyTorch 独创，但当前它是业界最快、最成熟的实现之一。无论您的研究多么天马行空，PyTorch 都能兼顾速度与灵活性。

![动态计算图](https://github.com/pytorch/pytorch/raw/main/docs/source/_static/img/dynamic_graph.gif)

### Python 优先

PyTorch 并非一个巨型 C++ 框架的 Python 封装层，而是**深度融入 Python 生态**的原生库。  
您可以像使用 [NumPy](https://www.numpy.org/) / [SciPy](https://www.scipy.org/) / [scikit-learn](https://scikit-learn.org) 那样自然地使用它。  
新神经网络层完全可用纯 Python 编写，并自由调用您偏爱的第三方库（如 [Cython](https://cython.org/) 或 [Numba](https://numba.pydata.org/)）。  
我们的理念是：**合适之处绝不重复造轮子**。

### 命令式编程体验

PyTorch 的设计理念是直观、线性、易上手：  
- 执行哪一行代码，就立即执行哪一行；  
- 不存在异步执行的“黑盒”抽象；  
- 调试器断点、报错信息与堆栈追踪清晰明了；  
- 堆栈追踪直接指向您代码中出错的确切位置。  

我们希望您永远不必再为晦涩的堆栈信息或不透明的异步执行引擎耗费数小时调试。

### 快速且轻量

PyTorch 框架开销极小。我们深度集成了多种硬件加速库，包括：  
- [Intel MKL](https://software.intel.com/mkl)  
- NVIDIA 的 [cuDNN](https://developer.nvidia.com/cudnn) 和 [NCCL](https://developer.nvidia.com/nccl)  

其 CPU/GPU 张量与神经网络后端经过多年生产环境验证，成熟稳定。

因此，无论训练小型还是超大规模神经网络，PyTorch 均表现出色。

相比 Torch 或其他同类框架，PyTorch 的内存占用极为高效。我们为 GPU 实现了定制化的内存分配器，确保深度学习模型内存利用率最大化——这意味着您能训练比以往更大规模的模型。

### 无痛扩展

编写新的神经网络模块，或对接 PyTorch 的张量 API，被设计为**简单直接、抽象层级极低**的过程。

- 您可直接使用 `torch` API 或熟悉的 NumPy 生态库（如 SciPy）在 Python 中编写新层：[教程示例](https://pytorch.org/tutorials/advanced/numpy_extensions_tutorial.html)  
- 若需用 C/C++ 编写高性能层，我们提供简洁高效的扩展 API，几乎无需样板代码：  
  - [C++ 扩展教程](https://pytorch.org/tutorials/advanced/cpp_extension.html)  
  - [C++ 扩展示例](https://github.com/pytorch/extension-cpp)

## 安装

### 预编译二进制包

通过 Conda 或 pip 安装预编译包的命令，请访问官网：[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

#### NVIDIA Jetson 平台支持

NVIDIA Jetson Nano、TX1/TX2、Xavier NX/AGX 及 AGX Orin 平台的 Python wheel 包请参见：  
[NVIDIA 开发者论坛帖](https://forums.developer.nvidia.com/t/pytorch-for-jetson-version-1-10-now-available/72048)  
L4T 容器镜像发布地址：[NGC 目录页](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-pytorch)

要求 JetPack 版本 ≥ 4.2；维护者为 [@dusty-nv](https://github.com/dusty-nv) 和 [@ptrblck](https://github.com/ptrblck)。

### 从源码构建

#### 前置依赖

若选择从源码编译，您需准备：

- Python 3.10 或更高版本  
- 完全支持 C++20 的编译器（Linux 下推荐 clang 或 gcc ≥ 11.3.0）  
- Windows 用户需安装 Visual Studio 或 Visual Studio Build Tools  
- 至少 10 GB 可用磁盘空间  
- 首次构建耗时约 30–60 分钟（后续增量构建显著更快）

\* PyTorch CI 使用 Visual C++ Build Tools，该工具随 Visual Studio Enterprise/Professional/Community 版本一同安装。您也可单独下载：[Visual Studio C++ 构建工具](https://visualstudio.microsoft.com/visual-cpp-build-tools/)。注意：**VS Code 默认不包含此工具**。

以下为典型环境配置示例：

* Linux：

```bash
$ source <CONDA_INSTALL_DIR>/bin/activate
$ conda create -y -n <CONDA_NAME>
$ conda activate <CONDA_NAME>
```

* Windows：

```bash
$ source <CONDA_INSTALL_DIR>\Scripts\activate.bat
$ conda create -y -n <CONDA_NAME>
$ conda activate <CONDA_NAME>
$ call "C:\Program Files\Microsoft Visual Studio\<VERSION>\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
```

> 注：Conda 环境非必需。您也可在标准虚拟环境中（如 `uv` 创建的环境）构建 PyTorch，前提是系统已手动安装所有无法通过 pip 获取的依赖（如 CUDA、MKL 等）。

##### NVIDIA CUDA 支持

如需启用 CUDA 支持，请参考 [PyTorch 官方支持矩阵](https://pytorch.org/get-started/locally/) 选择兼容的 CUDA 版本，并安装：

- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)  
- [NVIDIA cuDNN](https://developer.nvidia.com/cudnn) ≥ v9.0  
- 与 CUDA 兼容的编译器（详见 [CUDA 编译器兼容性列表](https://gist.github.com/ax3l/9489132)）

> 提示：可查阅 [cuDNN 支持矩阵](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html)，确认不同 cuDNN 版本对 CUDA、驱动及硬件的支持情况。

如需禁用 CUDA 支持，请设置环境变量：  
```bash
export USE_CUDA=0
```

其他常用环境变量详见 `cmake/EnvVarForwarding.cmake`。若 CUDA 安装路径非标准（如 `/usr/local/cuda-12.8`），请确保 `nvcc` 在 `PATH` 中可被找到：
```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
```

针对 Jetson Nano/TX1/TX2/AGX Xavier 等平台的构建指南，请参阅：[NVIDIA DevTalk 讨论帖](https://devtalk.nvidia.com/default/topic/1049071/jetson-nano/pytorch-for-jetson-nano/)

##### AMD ROCm 支持

如需启用 ROCm 支持，请安装：

- [AMD ROCm](https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html) ≥ 4.0  
- ROCm 当前仅支持 Linux 系统  

默认情况下，构建系统假定 ROCm 安装在 `/opt/rocm`。若安装路径不同，请设置环境变量 `ROCM_PATH` 指向实际安装目录。构建系统会自动检测 AMD GPU 架构；您也可通过 `PYTORCH_ROCM_ARCH` 环境变量显式指定架构（详见 [AMD GPU 架构支持列表](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html#supported-gpus)）

...（内容过长，已截断）