<div align="center">
<img src="https://raw.githubusercontent.com/jax-ml/jax/main/images/jax_logo_250px.png" alt="logo"></img>
</div>

# 面向大规模可变换数值计算

[![持续集成](https://github.com/jax-ml/jax/actions/workflows/ci-build.yaml/badge.svg)](https://github.com/jax-ml/jax/actions/workflows/ci-build.yaml)  
[![PyPI 版本](https://img.shields.io/pypi/v/jax)](https://pypi.org/project/jax/)

[**变换（Transformations）**](#transformations)  
| [**扩展性（Scaling）**](#scaling)  
| [**安装指南（Installation）**](#installation)  
| [**更新日志（Change logs）**](https://docs.jax.dev/en/latest/changelog.html)  
| [**参考文档（Reference docs）**](https://docs.jax.dev/en/latest/)


## 什么是 JAX？

JAX 是一个面向加速器（accelerator）的 Python 数值计算与程序变换库，专为高性能数值计算和大规模机器学习而设计。

JAX 能够自动对原生 Python 和 NumPy 函数进行微分。它支持对循环、分支、递归和闭包等控制流结构求导，并可任意阶嵌套求导（例如：导数的导数的导数……）。JAX 提供反向模式微分（即“反向传播”），通过 [`jax.grad`](#automatic-differentiation-with-grad) 实现；同时也支持前向模式微分，且两种模式可任意组合，实现任意阶导数计算。

JAX 借助 [XLA](https://www.openxla.org/xla) 编译器，将你的 NumPy 程序编译并高效扩展至 TPU、GPU 及其他硬件加速器上运行。你也可以使用 [`jax.jit`](#compilation-with-jit) 对自己的纯函数进行即时编译（JIT）。编译与自动微分可任意组合，灵活叠加。

深入来看，JAX 实质上是一个**可组合、可扩展的函数变换系统**，既支持丰富的**变换能力**（[Transformations](#transformations)），又具备强大的**横向扩展能力**（[Scaling](#scaling)）。

⚠️ 这是一个研究性质项目，**并非 Google 官方产品**。请预期存在一些尚未打磨的“锋利边缘”（sharp edges）。欢迎你试用、[报告问题（bugs）](https://github.com/jax-ml/jax/issues)，并告诉我们你的想法！

```python
import jax
import jax.numpy as jnp

def predict(params, inputs):
  for W, b in params:
    outputs = jnp.dot(inputs, W) + b
    inputs = jnp.tanh(outputs)  # 作为下一层的输入
  return outputs                # 最后一层不加激活函数

def loss(params, inputs, targets):
  preds = predict(params, inputs)
  return jnp.sum((preds - targets)**2)

grad_loss = jax.jit(jax.grad(loss))  # 编译后的梯度计算函数
perex_grads = jax.jit(jax.vmap(grad_loss, in_axes=(None, 0, 0)))  # 高效的逐样本梯度
```

### 目录
* [变换（Transformations）](#transformations)  
* [扩展性（Scaling）](#scaling)  
* [常见陷阱与注意事项（Gotchas and sharp bits）](#gotchas-and-sharp-bits)  
* [安装指南（Installation）](#installation)  
* [引用 JAX（Citing JAX）](#citing-jax)  
* [参考文档（Reference documentation）](#reference-documentation)  


## 变换（Transformations）

JAX 的核心是一个**可扩展的数值函数变换系统**。以下是三个最常用、最具代表性的变换：`jax.grad`（自动微分）、`jax.jit`（即时编译）和 `jax.vmap`（自动向量化）。

### 使用 `grad` 实现自动微分

使用 [`jax.grad`](https://docs.jax.dev/en/latest/jax.html#jax.grad) 可高效计算反向模式梯度：

```python
import jax
import jax.numpy as jnp

def tanh(x):
  y = jnp.exp(-2.0 * x)
  return (1.0 - y) / (1.0 + y)

grad_tanh = jax.grad(tanh)
print(grad_tanh(1.0))
# 输出：0.4199743
```

`grad` 支持任意阶微分：

```python
print(jax.grad(jax.grad(jax.grad(tanh)))(1.0))
# 输出：0.62162673
```

你可以在 Python 控制流中自由使用微分（如 `if`、`for`、`while` 等）：

```python
def abs_val(x):
  if x > 0:
    return x
  else:
    return -x

abs_val_grad = jax.grad(abs_val)
print(abs_val_grad(1.0))   # 输出：1.0
print(abs_val_grad(-1.0))  # 输出：-1.0（abs_val 在反向传播时被重新执行）
```

更多内容请参阅：  
→ [JAX 自动微分食谱（Autodiff Cookbook）](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html)  
→ [自动微分参考文档](https://docs.jax.dev/en/latest/jax.html#automatic-differentiation)


### 使用 `jit` 进行编译

借助 XLA，你可以使用 [`jit`](https://docs.jax.dev/en/latest/jax.html#just-in-time-compilation-jit) 对函数进行端到端编译——既可用作装饰器 `@jit`，也可作为高阶函数调用：

```python
import jax
import jax.numpy as jnp

def slow_f(x):
  # 元素级运算在融合后性能提升显著
  return x * x + x * 2.0

x = jnp.ones((5000, 5000))
fast_f = jax.jit(slow_f)
%timeit -n10 -r3 fast_f(x)   # 编译后版本
%timeit -n10 -r3 slow_f(x)   # 原始未编译版本
```

⚠️ 注意：`jax.jit` 对函数内允许使用的 Python 控制流有一定限制。详情请参阅教程：  
→ [JIT 下的控制流与逻辑运算符（Control Flow and Logical Operators with JIT）](https://docs.jax.dev/en/latest/control-flow.html)


### 使用 `vmap` 实现自动向量化

[`vmap`](https://docs.jax.dev/en/latest/jax.html#vectorization-vmap) 将函数沿数组轴批量映射。但它**不是简单地在外层加循环**，而是将“批处理”下沉至底层原始操作（primitives）中——例如将矩阵-向量乘法自动优化为矩阵-矩阵乘法，从而大幅提升性能。

使用 `vmap` 可避免手动管理 batch 维度，使代码更简洁清晰：

```python
import jax
import jax.numpy as jnp

def l1_distance(x, y):
  assert x.ndim == y.ndim == 1  # 仅支持一维输入
  return jnp.sum(jnp.abs(x - y))

def pairwise_distances(dist1D, xs):
  return jax.vmap(jax.vmap(dist1D, (0, None)), (None, 0))(xs, xs)

xs = jax.random.normal(jax.random.key(0), (100, 3))
dists = pairwise_distances(l1_distance, xs)
dists.shape  # → (100, 100)
```

通过组合 `jax.vmap`、`jax.grad` 和 `jax.jit`，你可以轻松获得高效雅可比矩阵（Jacobian）或逐样本梯度（per-example gradients）：

```python
per_example_grads = jax.jit(jax.vmap(jax.grad(loss), in_axes=(None, 0, 0)))
```


## 扩展性（Scaling）

JAX 支持跨数千台设备的大规模分布式计算，提供三种互补的编程范式，均可自由组合：

* **基于编译器的自动并行化**（[Compiler-based automatic parallelization](https://docs.jax.dev/en/latest/parallel.html)）：你只需像在单台全局机器上编程一样编写代码，编译器会根据用户指定的约束，自动决定数据分片（sharding）与计算划分；
* **显式分片 + 自动分区**（[Explicit sharding and automatic partitioning](https://docs.jax.dev/en/latest/parallel.html)）：仍保持全局视角，但分片信息明确体现在 JAX 类型中，可通过 `jax.typeof` 检查；
* **手动按设备编程**（[Manual per-device programming](https://docs.jax.dev/en/latest/notebooks/shard_map.html)）：采用每设备（per-device）视角，显式管理数据与计算，并通过显式通信原语（collectives）完成设备间协同。

| 编程模式 | 视角（View） | 是否显式分片？ | 是否显式通信？ |
|----------|--------------|----------------|----------------|
| 自动（Auto） | 全局（Global） | ❌ | ❌ |
| 显式（Explicit） | 全局（Global） | ✅ | ❌ |
| 手动（Manual） | 每设备（Per-device） | ✅ | ✅ |

```python
from jax.sharding import set_mesh, AxisType, PartitionSpec as P
mesh = jax.make_mesh((8,), ('data',), axis_types=(AxisType.Explicit,))
set_mesh(mesh)

# 参数按 FSDP 方式分片：
for W, b in params:
  print(f'{jax.typeof(W)}')  # f32[512@data,512]
  print(f'{jax.typeof(b)}')  # f32[512]

# 数据按 batch 并行方式分片：
inputs, targets = jax.device_put((inputs, targets), P('data'))

# 梯度计算自动并行化！
gradfun = jax.jit(jax.grad(loss))
param_grads = gradfun(params, (inputs, targets))
```

更多细节请参阅：  
→ [并行计算教程（Parallelism tutorial）](https://docs.jax.dev/en/latest/parallel.html)  
→ [高级使用指南（Advanced guides）](https://docs.jax.dev/en/latest/advanced_guide.html)


## 常见陷阱与注意事项（Gotchas and sharp bits）

请务必查阅：  
→ [《JAX 常见陷阱》Notebook](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)


## 安装指南（Installation）

### 支持平台

|            | Linux x86_64 | Linux aarch64 | Mac aarch64  | Windows x86_64 | Windows WSL2 x86_64 |
|------------|--------------|---------------|--------------|----------------|---------------------|
| CPU        | ✅           | ✅            | ✅           | ✅             | ✅                  |
| NVIDIA GPU | ✅           | ✅            | ❌           | ❌             | ⚠️ 实验性支持         |
| Google TPU | ✅           | ❌            | ❌           | ❌             | ❌                  |
| AMD GPU    | ✅           | ❌            | ❌           | ❌             | ⚠️ 实验性支持         |
| Apple GPU  | ❌           | ❌            | ⚠️ 实验性支持   | ❌             | ❌                  |
| Intel GPU  | ⚠️ 实验性支持   | ❌            | ❌           | ❌             | ❌                  |


### 安装命令

| 平台              | 安装命令                                                                                      |
|-------------------|-------------------------------------------------------------------------------------------------|
| CPU               | `pip install -U jax`                                                                            |
| NVIDIA GPU        | `pip install -U "jax[cuda13]"`                                                                  |
| Google TPU        | `pip install -U "jax[tpu]"`                                                                     |
| AMD GPU（Linux）  | `pip install -U "jax[rocm7-local]"`                                                             |
| Intel GPU         | 请遵循 [Intel 官方说明](https://github.com/intel/intel-extension-for-openxla/blob/main/docs/acc_jax.md) |

更多安装方式（源码编译、Docker 镜像、CUDA 多版本支持、社区维护的 conda 包、常见问题解答等）详见：  
→ [JAX 官方安装文档](https://docs.jax.dev/en/latest/installation.html)


## 引用 JAX（Citing JAX）

若需在学术论文中引用 JAX，请使用如下 BibTeX 条目：

```bibtex
@software{jax2018github,
  author = {James Bradbury and Roy Frostig and Peter Hawkins and Matthew James Johnson and Yash Katariya and Chris Leary and Dougal Maclaurin and George Necula and Adam Paszke and Jake Vander{P}las and Skye Wanderman-{M}ilne and Qiao Zhang},
  title = {{JAX}: composable transformations of {P}ython+{N}um{P}y programs},
  url = {http://github.com/jax-ml/jax},
  version = {0.3.13},
  year = {2018},
}
```

> 💡 说明：  
> - 作者名按字母顺序排列；  
> - `version` 字段应取自 [`jax/version.py`](../main/jax/version.py) 中的实际版本号；  
> - `year` 指 JAX 项目开源发布的年份。

JAX 的早期雏形（仅支持自动微分与 XLA 编译）曾在 [SysML 2018 会议](https://mlsys.org/Conferences/2019/doc/2018/146.pdf) 上发表。目前我们正致力于撰写一篇更全面、更前沿的综述论文，系统阐述 JAX 的核心思想与全部能力。


## 参考文档（Reference documentation）

- JAX API 详细说明：[官方参考文档](https://docs.jax.dev/)  
- JAX 开发者入门指南：[开发者文档](https://docs.jax.dev/en/latest/developer.html)