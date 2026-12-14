# Flash KDA CP 前向接口约定

本文记录研发中的接口。当前可执行入口是独立的 Ascend C 测试程序和配对测试桥接库，尚未注册 ACLNN 或安装 Python 公共入口。

## 目标与本次范围

| 项目 | 目标接口 | 当前原型 |
| --- | --- | --- |
| 会话 | `create_flash_kda_cp_session(*, cp_group, num_heads)` | 测试程序初始化 SHMEM，一次申请对称堆，连续三次发射后释放 |
| 上下文 | `build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous", cu_seqlens_cpu=None)` | 私有 `_kda_cp_plan.build_plan` 从全局边界和 PE 置换生成各 Rank 的计划 |
| 前向 | `fla_npu.cp.flash_kda_cp(q, k, v, g, beta, *, cp_context=..., ...)` | 独立程序直接发射 C0，测试桥接库可发射 C0～C3，策略不作为新的用户参数 |
| 输入 | BF16 Q/K/V，BF16 或 FP32 Gate 和 beta | BNSD，B=1，HK=HV，K=V=128，五个输入均为 BF16 |
| 预处理 | L2Norm、Gate 激活、beta sigmoid 分别可选 | 启用 L2Norm 和 beta sigmoid。外部 Gate、普通 Gate、Safe Gate 分别编译。测试程序使用 A_log=0，无偏置 |
| 输出 | BSND 或 TND BF16，按需返回本地各段尾态及保存项 | BSND BF16，独立程序附带全部段的 FP32 入口和尾态用于核验，配对测试只返回输出 |
| 边界 | 全局边界严格递增，首项为零，空序列拒绝 | 每个逻辑片等长，连续切分要求总长整除 CP，Zigzag 要求整除 2×CP。测试程序限制每卡 1～16384 个 token 和至多 64 个本地段 |
| 尚未接入 | BSND/TND/NTD 输入、正 stride 视图、state_v_first、训练缓存、兼容层 | 等待接入和验收，不对外宣称支持 |

2026-12-14 任务书将原接口表中的内部 32 行改为 64 行，并要求启用 Zigzag。一个物理 Rank 可持有两个逻辑片，片交界始终保留。每个本地序列段单独分块。切分点不跨卡补齐，首段承接同一序列的真实状态，新序列从零起算。推理默认门值为自然对数域的已激活值，外部模式不做第二次激活。

C0 与 C1 的测试桥接入口支持连续和 Zigzag 两种分区。C2 和 C3 的设备计划只接受连续切分。dense 与 packed 描述序列边界，两种边界均可用于连续切分。

## 固定参考

FLA 采用 [2d065147b71a24af8f92e9fe29a20869d0b40a13](https://github.com/fla-org/flash-linear-attention/tree/2d065147b71a24af8f92e9fe29a20869d0b40a13)，MIT 许可证。

| 语义 | 固定版本文件 | CPU 实现 |
| --- | --- | --- |
| 连续、Zigzag 的前后依赖 | `fla/ops/cp/context.py` | `_kda_cp_plan.py` 按片与序列取交集。前片、后片按本地存储顺序排列 |
| 逐 token 递推 | `fla/ops/kda/naive.py` | `recurrent` 使用 FP64，先按行衰减，再执行增量更新并输出 |
| WY 参数 | `fla/ops/kda/chunk_fwd_wy.py` | `prepare` 在有效行上求单位下三角逆，混合精度模式显式舍入中间量 |
| A、B 和线性作用 | `fla/ops/cp/chunk_fwd.py`、`chunk_delta_h.py`、`chunk_merge.py` | `summarize` 返回 FP32 [B,A]，`compose` 和 `apply` 使用 FP32。高精度数学检查使用 FP64 |
| 确定性检查 | `fla/ops/kda/backends/triton_ascend/fused_recurrent.py` | `check_fla.py` 比较未切分输出及尾态，另对照分区元数据 |

混合精度 CPU 模型用于检查舍入位置，三角求逆和指数计算与设备实现有浮点差异。正式判定仍需独立 ATK 标准。
