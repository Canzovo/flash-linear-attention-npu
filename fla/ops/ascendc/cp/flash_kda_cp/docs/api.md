# Flash KDA CP 前向接口（A3）

算子提供独立的 C++ Host 动态库，通过 [C ABI](../op_host/op_api/flash_kda_cp.h) 调用。每个进程绑定一个设备、一条流和一个 SHMEM 会话。当前仅支持连续等长切分的前向计算。

## 构建

加载 A3 的 CANN 开发环境，设置 `SHMEM_ROOT` 指向已构建的 SHMEM v1.7.0 源码目录，设置 `OUT` 为输出目录。在算子目录执行以下命令。

```bash
bash op_host/build.sh "$OUT"
```

在输出目录下使用 `include/flash_kda_cp.h` 和 `lib/libflash_kda_cp.so`。运行时动态链接器须能找到 CANN 和 SHMEM 依赖库。

## 输入与输出

CP 为逻辑 Rank 数，HV 为头数，T 为每个 Rank 的 token 数。所有张量由调用方分配，必须在绑定设备上连续存储。批量固定为 1，Q、K、V 的头数相同，每头维度为 128。

| 参数 | 类型 | 每卡形状 | 含义 |
| --- | --- | --- | --- |
| `q`、`k`、`v` | BF16 | `[1, HV, T, 128]` | 查询、键、值 |
| `g` | BF16 | `[1, HV, T, 128]` | 未激活的逐通道门值 |
| `beta` | BF16 | `[1, HV, T]` | 未激活的更新系数 |
| `aLog` | FP32 | `[HV]` | 每头的对数衰减参数 |
| `output` | BF16 | `[1, T, HV, 128]` | 输出，序列维在头维之前 |

算子内部对 Q、K 做 L2 归一化（分母为 `sqrt(sum(x²) + 1e-6)`），查询缩放系数为 `1/sqrt(128)`。Safe Gate 的对数衰减为 `-5 × sigmoid(exp(aLog) × g)`，更新系数为 `sigmoid(beta)`。调用前无需自行激活。

## 拓扑与序列边界

- `FlashKdaCpTopology` 的 `world` 为 CP，取值 2～128。`rank` 为本进程的逻辑编号。`rankToPe` 是 0 到 CP−1 的排列，`hostByPe` 按 PE 给出非负主机编号。两个数组均有 CP 项。
- `FlashKdaCpShape` 的 `heads` 为 HV，取 24～128 间 8 的倍数。`tokens` 为正的 int32 值 T。全局长度按 int64 计算，实际可用长度受显存和同步超时约束。
- `cuSeqlens` 是严格递增的 int64 全局边界数组，`boundaryCount` 是数组元素数。Dense 使用 `[0, CP × T]`，Packed 依次给出所有序列的起止边界。Rank r 持有区间 `[r × T, (r + 1) × T)`，与各序列相交后最多形成 64 个本地段。跨卡的同一序列延续状态，新序列从零状态开始。

## 会话与错误处理

各 Rank 使用相同的拓扑映射、全局形状、边界和调用顺序。拓扑和边界数组放在 Host，分别在 Open、Prepare 返回后即可释放。

1. 绑定设备，调用 `FlashKdaCpOpen(&topology, endpoint, stream)`。所有参与者使用同一 SHMEM 引导地址，`stream` 为已创建的非空 aclrtStream。
2. 调用 `FlashKdaCpPrepare(&shape, &info)`。形状或序列边界变化时重新调用。准备失败后，旧计划失效。
3. 调用 `FlashKdaCpForward(q, k, v, g, beta, aLog, output)`。同一计划可连续异步发射。调用方保证输入已在绑定流上就绪或按流顺序可用，并保持缓冲区有效直至执行完成。裸指针不携带类型与容量信息。
4. 在消费输出前，同步绑定流并调用 `FlashKdaCpCheck()`。未同步时，Check 只检查已完成的发射。
5. 调用 `FlashKdaCpClose()` 等待绑定流并释放资源。切换设备、流或通信组前先关闭会话。

所有接口返回 0 表示本次调用成功。Forward 返回 0 仅表示提交成功。若发生异步错误，丢弃未确认的输出，各 Rank 协调关闭并重建会话。

`FlashKdaCpInfo` 返回路径编号 `route`、段次序标志 `localFirst`、发射组数 `groups`、当前 PE 启用的辅助工作区数 `helpers`，以及按字节计的本地与对称工作区大小 `localBytes`、`symmetricBytes`。两种 C3 路径共用编号 1，具体分发见[设计方案](design.md)。

[精度与性能结果](validation.md)
