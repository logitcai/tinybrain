# TinyBrain 专家算子实验

在仓库根目录、启动 Python 前设置环境变量。默认 baseline，不改变权重格式。
CPU 和 MPS 沿用原路径。仅路由专家使用这些内核，共享专家保持原样。

| TINYBRAIN_MOE | 分组投影与输入梯度 | 槽排序 | 第一层 ReLU² |
|---|---|---|---|
| baseline | 原 Triton | 稳定 argsort | 原实现 |
| persistent | 持久化 Triton，按平均负载桶调优 | 同上 | 原实现 |
| fast | 同上 | 64 个及以下专家采用稳定计数排序 | 融合并保存激活前值 |
| deepgemm | DeepGEMM BF16 NT | 同 fast | 原实现 |

所有路径的权重梯度仍用原 Triton。deepgemm 需要另装 deepseek-ai/DeepGEMM
（按 2.9.4 接口编写）和 SM90/SM100。显式选择后不支持的设备、精度或缺依赖会报错。
每次投影单独填充和收回，转置权重可能产生拷贝。专家宽度、偏载、填充和访存都会影响收益。
本次未引入 FP8。fast 与 deepgemm 是两个可选后端，不能同时替换同一次矩阵乘法。

## 验证与测量

在已安装 PyTorch 和 Triton 的环境执行。首次调优需在 CUDA Graph 捕获之前完成。
为便于比较，在同一 GPU 上使用单独进程，固定相同的频率、种子及微批大小。

```bash
python -m benchmarks.moe_dispatch --cpu
TRITON_INTERPRET=1 python -m benchmarks.check_moe_interpreter
for mode in baseline persistent fast; do
    TINYBRAIN_MOE=$mode python -m benchmarks.moe_dispatch --tokens 4096 --steps 100
done
# H100/B200 + DeepGEMM only
TINYBRAIN_MOE=deepgemm python -m benchmarks.moe_dispatch --tokens 4096 --steps 100
```

CUDA 校验覆盖空专家、重复槽、非整块、输出、输入梯度、两组权重梯度及门控梯度。
计时使用 64 专家、Top-3、512→576→512、BF16，含排序、分发、专家前反向和聚合。
不包含路由打分、共享专家、优化器和数据加载。请另用相同训练命令切换环境变量比较
完整训练 tokens/s、显存和 loss，验证后再考虑更改默认路径。回退时取消该环境变量。
