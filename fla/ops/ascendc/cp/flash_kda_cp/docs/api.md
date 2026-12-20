# Flash KDA CP 前向接口约定

当前 A3 单 Kernel 算子提供独立 C++ Host 库，公开 C ABI，使用进程内的 SHMEM 会话。尚未注册 ACLNN 或安装 Python 公共入口。下文的目标接口及早期测试程序另列。

## C++ Host 会话

在已加载 CANN 的 A3 环境设置 `SHMEM_ROOT` 指向 SHMEM v1.7.0 源码及构建目录。从算子目录执行 `bash op_host/build.sh "$OUT"`，产物为 `include/flash_kda_cp.h` 和 `lib/libflash_kda_cp.so`。部署时由动态链接器提供 CANN、SHMEM 及系统运行库。构建和运行均无需测试目录、Python 和校准 CSV。

1. 每个进程绑定本地设备和一个流，构造 `FlashKdaCpTopology`。所有参与者使用同一逻辑 Rank 到 PE 的置换和按 PE 排列的物理主机编号。用本进程的逻辑 Rank 和共享的引导地址调用 `FlashKdaCpOpen`。一个进程只打开一个会话。
2. 将全局序列边界、HV 和每卡长度传给 `FlashKdaCpPrepare`。返回信息包含执行路径、段顺序、发射组数、当前参与的辅助组数及本地和对称内存字节数。边界与拓扑均为 Host 地址，调用返回后可释放。Prepare 计算 Host 计划，首次需要更大的 C3 回放缓存时还会申请私有设备内存并初始化只读描述符。下一次 Forward 在绑定流上异步更新设备元数据。同形状同边界的连续发射可复用计划。
3. 调用 `FlashKdaCpForward(q, k, v, g, beta, aLog, output)` 异步发射。传入同一设备的连续缓冲区，调用方负责确保类型、大小、布局正确并保留到流执行完成。Q/K/V/G 均为 BF16 [1, HV, T, 128]，beta 为 BF16 [1, HV, T]，aLog 为 FP32 [HV]，独立输出为 BF16 [1, T, HV, 128]。沿用 G0，开启 Safe Gate、QK L2Norm 和 beta sigmoid。
4. 各进程串行、同序调用，每次集体发射的全局输入规格必须一致。异步发射返回零仅表示提交成功。消费结果前，在调用方已有的流同步点之后调用 `FlashKdaCpCheck()`，检查完成的发射。未同步时该调用只轮询已完成的任务。若返回异步错误，丢弃未确认输出，各 Rank 协调关闭并重建会话。Prepare 失败会使上一次计划失效，不可继续发射。结束时调用 `FlashKdaCpClose` 等待流并释放资源。更换通信组、设备或流时重建会话。

支持连续等长分区，CP 2～128，HV 24～128 且为 8 的倍数，每卡 T 为正的 int32 值，每卡至多 64 段。全局边界从 0 严格递增至 CP × T。稠密输入用两个端点表示，多序列输入传递所有端点。测试工具的强制选路、Zigzag、额外 Gate 模式和 C2 不属于此接口。

正式接口不设固定的每卡 token 上限。实际长度受设备显存、执行时间和同步等待时间约束。调用方应在转换到 int32 之前检查 T 的范围，并用 64 位整数计算 CP × T 和各张量字节数。传入裸指针时，Host 无法核实设备分配的大小。

单机 C1 双头和分列候选要求每个 Rank 的每个分段长度均为 128 的整数倍。其他长度仍可使用普通递推或倍增。双头每窗最多 5120 个 token，普通递推和分列每窗最多 10240 个 token，长段在同一次 Kernel 发射内分窗处理。Host 按成本选择路径，调用方无需拆分序列或传入窗口参数。

主辅核分工由 CP、HV 和每卡长度推导，不新增调用参数。所有正式路径发射 24 组，按 16+8、20+4 或 24+0 组织。返回的 `groups` 为发射总组数，`helpers` 为本 Rank 当前启用的辅助工作区数。多段扫描或没有可分担的尾段时，启用数可能小于配置数。路由编号 5 已停用，普通递推、双头、分列和倍增分别沿用编号 3、4、6 和 1。已覆盖的设备验证范围见验证记录。

C3 的内部调度不改变 route 编号。普通倍增和多根树在 Host 端通过独立的 MultiRootScan 模板参数发射，均返回 route=1。CP32 会话也会预留多根树通道。多根树改变 FP32 前缀复合的括号顺序，弱衰减时不保证与倍增路径逐位一致。单 Rank 上需要向下游发送摘要的末段超过 10240 行时，可以按 16384、32768 两档保留 Prepare 结果。超过上限或可选缓存申请失败时，使用原有分窗回放。localBytes 包含本会话实际保留的所有档位，symmetricBytes 包含适用通信组预留的多根树通道。Close 统一释放。调用端要在提交原生前向前确保输入生产操作已提交到绑定流，尤其是使用带独立派发队列的框架时。

## 目标与本次范围

| 项目 | 目标接口 | 当前原型 |
| --- | --- | --- |
| 会话 | `create_flash_kda_cp_session(*, cp_group, num_heads)` | 测试程序初始化 SHMEM，一次申请对称堆，连续三次发射后释放 |
| 上下文 | `build_flash_kda_cp_context(cu_seqlens, *, session, partition_layout="contiguous", cu_seqlens_cpu=None)` | 私有 `_kda_cp_plan.build_plan` 从全局边界和 PE 置换生成各 Rank 的计划 |
| 前向 | `fla_npu.cp.flash_kda_cp(q, k, v, g, beta, *, cp_context=..., ...)` | 独立程序直接发射 C0，测试桥接库可发射 C0～C3，策略不作为新的用户参数 |
| 输入 | BF16 Q/K/V，BF16 或 FP32 Gate 和 beta | BNSD，B=1，HK=HV，K=V=128，五个输入均为 BF16 |
| 预处理 | L2Norm、Gate 激活、beta sigmoid 分别可选 | 启用 L2Norm 和 beta sigmoid。外部 Gate、普通 Gate、Safe Gate 分别编译。测试程序使用 A_log=0，无偏置 |
| 输出 | BSND 或 TND BF16，按需返回本地各段尾态及保存项 | BSND BF16，独立程序附带全部段的 FP32 入口和尾态用于核验，配对测试只返回输出 |
| 边界 | 全局边界严格递增，首项为零，空序列拒绝 | 每个逻辑片等长，连续切分要求总长整除 CP，Zigzag 要求整除 2×CP。早期独立测试程序限制每卡 1～16384 个 token 和至多 64 个本地段 |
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
