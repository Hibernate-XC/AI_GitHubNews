以下是该 GitHub 项目 README 文件的**专业、准确、面向中文开发者的中文翻译**，严格保留原始 Markdown 格式、代码块、链接与结构，并对技术术语（如 `LLVM`, `PTX`, `AMDGPU`, `ASAN`, `MLIR` 等）不做意译，仅作必要注释说明：

---

| **`文档`** | **`每日预编译包（Nightly Wheels）`** |
|------------|--------------------------------------|
| [![文档](https://github.com/triton-lang/triton/actions/workflows/documentation.yml/badge.svg)](https://triton-lang.org/) | [![预编译包](https://github.com/triton-lang/triton/actions/workflows/wheels.yml/badge.svg)](https://github.com/triton-lang/triton/actions/workflows/wheels.yml) |

# Triton 开发者大会 2025

![Triton 大会横幅](https://github.com/user-attachments/assets/b4b6972a-857c-417f-bf2c-f16f38a358c0)

第三届 Triton 开发者大会于 **2025 年 10 月 21 日** 在美国加利福尼亚州山景城的微软硅谷园区举行。

### 大会资料

大会录像与幻灯片现已在线公开：

- **大会视频回放**：[YouTube 播放列表](https://www.youtube.com/playlist?list=PLc_vA1r0qoiQqCdWFDUDqI90oY5EjfGuO)  
- **大会幻灯片**：[Google Drive 文件夹](https://drive.google.com/drive/folders/1KB6tD3UM1J0_eUp-F-JSlGrargLBawIr)

往届大会资料请参阅：
- [2024 年大会资料](docs/meetups/dev_conference_2024.md)  
- [2023 年大会资料](docs/meetups/dev-meetup-2023.md)

# Triton

这是 Triton 的**主开发仓库**。Triton 是一种用于编写高性能、定制化深度学习算子（primitives）的语言与编译器。其目标是提供一个开源环境，使开发者能以**比 CUDA 更高的开发效率**、同时又**比其他现有领域特定语言（DSL）更灵活的方式**编写高性能代码。

本项目的基础理论详见 MAPL 2019 论文：  
[Triton：一种面向分块神经网络计算的中间语言与编译器](http://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)  
若您在研究或项目中使用了 Triton，请务必引用该论文！

[官方文档](https://triton-lang.org) 提供了详细的安装指南与入门教程。此外，您还可尝试第三方提供的 [Triton 谜题集（Triton Puzzles）](https://github.com/srush/Triton-Puzzles)，所有谜题均可直接通过 Triton 解释器运行——**无需 GPU**。

# 快速安装

可通过 `pip` 安装最新稳定版 Triton：

```shell
pip install triton
```

预编译二进制包（wheels）支持 CPython 3.10–3.14。

# 从源码安装

```shell
git clone https://github.com/triton-lang/triton.git
cd triton

pip install -r python/requirements.txt  # 构建依赖
pip install -e .
```

或配合虚拟环境（virtualenv）使用：

```shell
git clone https://github.com/triton-lang/triton.git
cd triton

python -m venv .venv --prompt triton
source .venv/bin/activate  # Linux/macOS；Windows 用户请用 `.venv\Scripts\activate.bat`

pip install -r python/requirements.txt  # 构建依赖
pip install -e .
```

# 使用自定义 LLVM 构建

Triton 使用 LLVM 为 GPU（如 NVIDIA PTX、AMD GCN）和 CPU 生成目标代码。默认情况下，构建过程会自动下载预编译的 LLVM；您也可选择从源码构建并使用自定义 LLVM。

⚠️ 注意：LLVM **无稳定 ABI/API**，因此 Triton 仅兼容其指定版本的 LLVM，任意版本均可能无法构建成功。

为简化流程，推荐使用以下命令一键构建 LLVM 并安装 Triton：

```shell
make dev-install-llvm
```

<details>
<summary>（可选）手动从源码构建 LLVM 的详细步骤</summary>

1. 查看 Triton 所依赖的 LLVM 版本：打开 `cmake/llvm-info.json`，读取 `llvm_hash` 字段。例如：
   ```json
   "llvm_hash": "49af6502c6dcb4a7f7520178bd14df396f78240c"
   ```
   表示当前 Triton 分支基于 [LLVM 项目](https://github.com/llvm/llvm-project) 的该 commit 构建。

2. 进入您的 LLVM 仓库，执行：
   ```shell
   git checkout 49af6502c6dcb4a7f7520178bd14df396f78240c
   ```
   （可选）在此基础上进行自定义修改。

3. [按官方指南构建 LLVM](https://llvm.org/docs/CMake.html)。例如：
   ```shell
   $ cd $HOME/llvm-project  # 替换为您的 LLVM 仓库路径
   $ mkdir build && cd build
   $ cmake -G Ninja \
       -DCMAKE_BUILD_TYPE=Release \
       -DLLVM_ENABLE_ASSERTIONS=ON \
       ../llvm \
       -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld;clang" \
       -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU"
   $ ninja
   ```

4. 稍作休息 —— 此过程耗时较长。

5. 构建 Triton 时，设置如下环境变量指向您的 LLVM 构建目录：
   ```shell
   # 请根据实际路径调整
   $ export LLVM_BUILD_DIR=$HOME/llvm-project/build

   $ cd <triton 源码目录>
   $ LLVM_INCLUDE_DIRS=$LLVM_BUILD_DIR/include \
     LLVM_LIBRARY_DIR=$LLVM_BUILD_DIR/lib \
     LLVM_SYSPATH=$LLVM_BUILD_DIR \
     pip install -e .
   ```
</details>

# 构建技巧（Tips for building）

- 设置环境变量 `TRITON_BUILD_WITH_CLANG_LLD=true` 可启用 `clang` + `lld` 构建链，其中 `lld` 显著提升链接速度。
- 设置 `TRITON_BUILD_WITH_CCACHE=true` 启用 `ccache` 加速重复编译。
- 设置 `TRITON_HOME=/some/path` 可更改 Triton 缓存目录（`.triton`）位置，该目录用于存放构建缓存与下载文件。默认位于用户主目录，可随时修改。
- 若构建时内存不足，可通过 `MAX_JOBS` 环境变量限制并发任务数（作用于 `pip install -e .` 命令）。
- 向 `pip install` 传入 `--no-build-isolation` 参数可避免每次构建都重建 CMake 符号链接，从而显著加速“空构建”（nop builds）。
- 构建系统会在 Triton 仓库根目录下生成 `compile_commands.json`，供 VS Code IntelliSense 和 `clangd` 提供 C++ 代码补全、跳转等智能功能。

  若 IntelliSense 未生效，可尝试以下步骤：

  - 先执行本地构建：`pip install -e .`
  - 获取生成的 `compile_commands.json` 绝对路径：
    ```shell
    find ./build -name 'compile_commands.json' | xargs readlink -f
    # 示例输出：/Users/{username}/triton/build/cmake.macosx-11.1-arm64-cpython-3.12/compile_commands.json
    ```
  - 在 VS Code 中：
    - 安装 [C/C++ 扩展](https://marketplace.visualstudio.com/items?itemName=ms-vscode.cpptools)
    - 打开命令面板（Mac：`Shift + Command + P`；Windows/Linux：`Shift + Ctrl + P`）
    - 输入并选择 `C/C++: Edit Configurations (UI)`
    - 展开 “Advanced Settings”，将上述 `compile_commands.json` 的完整路径粘贴至 “Compile Commands” 输入框。

# 运行测试

目前尚无一键运行全部 Triton 测试的方案，但可按如下方式操作：

```shell
# 一次性初始化（注意：因 PyTorch 会覆盖本地安装，此步将重新安装本地 Triton）
$ make dev-install

# 运行全部测试（需 GPU）
$ make test

# 或不依赖 GPU 运行测试
$ make test-nogpu
```

# 开发调试技巧（Tips for hacking）

关于如何调试 Triton 前端（frontend），请参考官方 [调试教程](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)。以下为后端（backend）开发常用技巧：

**配置开关（Configuration knobs）**

完整开关列表见 [`python/triton/knobs.py`](python/triton/knobs.py)。您既可在 Python 中直接设置，也可通过环境变量控制。常见环境变量如下（完整列表请查阅 `knobs.py`）：

- `MLIR_ENABLE_DUMP=1`：对所有 kernel，在每个 MLIR Pass 执行前打印 IR。设为 `MLIR_ENABLE_DUMP=kernelName` 则仅对指定 kernel 生效。  
  ⚠️ Triton 缓存可能干扰 dump 输出；若无效，请先清空缓存：`rm -r ~/.triton/cache/*`
- `MLIR_DUMP_PATH`：指定 `MLIR_ENABLE_DUMP` 的输出路径；未设置则输出至 `stderr`。
- `LLVM_IR_ENABLE_DUMP=1`：在每个 LLVM IR Pass 执行前打印 IR。
- `TRITON_REPRODUCER_PATH=<reproducer_path>`：在每个 MLIR 编译阶段前生成 MLIR 复现文件（reproducer）。若任一阶段失败，该路径将保存失败前一刻的最小可复现 MLIR 代码。
- `TRITON_INTERPRET=1`：启用 Triton 解释器（而非 GPU 执行），您可在 kernel Python 代码中自由插入断点（`breakpoint()`）。
- `TRITON_ENABLE_LLVM_DEBUG=1`：向 LLVM 传递 `-debug` 参数，在 `stdout` 输出大量调试信息。若输出过于冗长，建议改用 `TRITON_LLVM_DEBUG_ONLY` 限定范围。
  - 更轻量的替代方案：启用 `LLVM_IR_ENABLE_DUMP=1` → 提取目标 LLVM Pass 前的 IR → 单独调用 LLVM `opt` 工具（如 `opt -debug-only=foo ...`）进行分析。
- `TRITON_LLVM_DEBUG_ONLY=<逗号分隔列表>`：等价于 LLVM 的 `-debug-only` 命令行选项，用于限制 LLVM 调试输出仅针对特定 Pass 或组件（由 LLVM/Triton 源码中 `#define DEBUG_TYPE` 定义）。支持多个值，例如：  
  `TRITON_LLVM_DEBUG_ONLY="tritongpu-remove-layout-conversions"`  
  或  
  `TRITON_LLVM_DEBUG_ONLY="tritongpu-remove-layout-conversions,regalloc"`
- `TRITON_ENABLE_ASAN=1`：启用 LLVM AddressSanitizer（ASAN），用于检测内存泄漏与越界访问。**当前仅支持 AMD 后端**，且必须使用 [ROCm 文档中指定的 ASAN 库](https://rocm.docs.amd.com/projects/llvm-project/en/latest/conceptual/using-gpu-sanitizer.html)。  
  ⚠️ 启用 ASAN 时，建议禁用 ROCm 栈与 PyTorch 内部的各类内存缓存策略，以最大化定位原始内存错误的能力。详情见此 [测试用例](https://github.com/triton-lang/triton/blob/main/third_party/amd/python/test/test_address_sanitizer.py)。
- `USE_IR_LOC={ttir,ttgir}`：强制 IR 位置信息（location）映射到对应 `.ttir` 或 `.ttgir` 源文件行号（而非 Python 源文件行号），便于将 IR 直接关联至最终生成的 `llir`/`ptx`。配合性能分析工具时，可实现 IR 级别指令耗时分解。
- `TRITON_PRINT_AUTOTUNING=1`：自动调优（autotuning）完成后，打印每个 kernel 的最优配置及总耗时。
- `DISABLE_LLVM_OPT`：若值为真（如 `"1"` 或 `"true"`），则禁用 `make_llir` / `make_ptx` 中的 LLVM 优化；否则解析为待禁用的优化标志列表（如 `DISABLE_LLVM_OPT="disable-lsr"`）。  
  > 注：循环强度缩减（Loop Strength Reduction, LSR）在寄存器压力较大时可能导致某些 kernel 性能波动达 10%。
- `TRITON_ALWAYS_COMPILE=1`：强制编译 kernel，忽略缓存命中。
- `MLIR_ENABLE_TIMING`：打印每个 MLIR Pass 的执行耗时。
- `LLVM_ENABLE_TIMING`：打印每个 LLVM Pass 的执行耗时。
- `TRITON_DEFAULT_FP_FUSION`：覆盖默认浮点融合行为（如 `mul+add → fma`）。
- `MLIR_ENABLE_DIAGNOSTICS=<逗号分隔列表>`：控制 MLIR 诊断信息输出级别。可选值：`warnings`, `remarks`, `stacktraces`, `operations`。  
  示例：  
  `MLIR_ENABLE_DIAGNOSTICS=remarks,operations` → 启用 remarks 与 IR 操作日志；  
  `MLIR_ENABLE_DIAGNOSTICS=warnings,stacktraces` → 启用警告与堆栈跟踪。  
  默认仅显示 errors；`warnings` 包含 errors + warnings；`remarks` 包含 errors + warnings + remarks。
- `MLIR_ENABLE_REMARK`：已弃用，请改用 `MLIR_ENABLE_DIAGNOSTICS=remarks`。
- `TRITON_KERNEL_DUMP`：启用各编译阶段 IR 及最终 `ptx`/`amdgcn` 的导出。
- `TRITON_DUMP_DIR`：当 `TRITON_KERNEL_DUMP=1` 时，指定 IR 与 `ptx`/`amdgcn` 的保存目录。
- `TRITON_KERNEL_OVERRIDE`：在每个编译阶段起始处，用用户指定的 IR / `ptx` / `amdgcn` 替换已编译 kernel。

…（后续内容因原文截断而省略）

--- 

如需继续翻译剩余部分（如 `TRITON_OVERR...` 后续内容、CI 配置说明、贡献指南等），欢迎提供完整原文，我将持续为您专业翻译。