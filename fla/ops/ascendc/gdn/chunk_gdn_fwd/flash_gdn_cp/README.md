# Flash GDN CP 前向开发

`FlashGdnCp` 是 A5 GDN chunk32 的同机 SHMEM 前向原型。每个 rank 一次混合 kernel 启动完成 FP32 E/M 摘要、跨卡前缀合成和本地递推。支持定长单序列和多序列 packed 的连续等长切分、BNSD 输入和 BSND 输出、K=V=128，支持 GVA。Q/K/V 和 beta logits 为 BF16，gate 为已处理的 FP32 log decay。核内完成 Q/K L2Norm 与 beta sigmoid。

连续 packed 推理支持四维 BNSD 输入，物理 B 为 1。每个 rank 为同一批次调用一次算子。传设备 INT32 的本地序列边界 `localCuSeqlens`，首项为 0，末项为本卡 token 数。首段的前驱数和尾段的后继数分别由 `preNumRanksByPart`、`postNumRanksByPart` 指定。组内 rank 编号来自通信 context。每个本地起始段使用零态，仅首个续接段接收前缀。Torch Stable 入口可在 stream 后依次传 `local_cu_seqlens, pre_ranks, post_ranks`。

例如全局边界 `[0,8192,24576,106496,131072]` 按四卡连续切分，每卡 32768 token。rank 0 的本地边界为 `[0,8192,24576,32768]`，rank 3 为 `[0,8192,32768]`。两张中间卡均为 `[0,32768]`。正式前向把输出写回原本地 token 位置。

## 核内数据流

CP 的 chunk32 实现位于 op_kernel/arch35/chunk32。其中矩阵搬运、Vector 指令和正式前向流水迁自上游单卡 GDN chunk32（7e866024），摘要流水、FP32 边界状态写回和时序调整由 CP 目录维护。

- 每个摘要 chunk 由交替的 AIV 准备 K、gate、beta 和 V，再根据 Cube 的 KKT 求逆。AIC 只生成一次带负号的 `W`，并保留在 L0A bank 0，连续发起 E 和 M 的投影。E 从零开始，使用 `U = A @ Vb` 作为投影的累加初值。M 从单位阵开始，投影的累加初值为零。
- 两条状态在每个 AIV 上各占 64 行 FP32 UB，并使用独立 BF16 L1 影子。E 和 M 的投影及缩放残差各用一份槽位。AIC 用 L0 bank 1 计算两条状态增量，Fixpipe 回写到各自已释放的 UB 状态影子。尾块只读有效 token。
- KKT、残差和状态增量由 AIC 的 Fixpipe 发给 AIV 的 V pipe。逆矩阵、已缩放残差和状态由 AIV 的 MTE3 发给 AIC 的 MTE1。E 的残差从 L0C bank 0 取走后，M 在写入同一 bank 前消费 `FIX_M(0)`。各 AIV 完成两条状态更新和上传后释放 UB 状态槽。
- 两路投影发出后，AIC 可在已经释放的 bank 0 算下一块的 KKT。AIV 在等待当前增量期间解下一块的逆，或准备下下块。下下块沿用当前 chunk 的 L1 槽，在第二路增量读完当前 K 后发布。
- 摘要的 E、M 各有两个 K 行半片。第二个半片复用 L0B 中的残差，MTE1 只加载新的 L0A K 面板。第一轮 MAD 后发出的 M→MTE1 事件保护 L0A 复用，FIX→M 事件保护 L0C。
- 进入下一 chunk 时，AIC 收到逆矩阵即可先算 U/W，与上一块 AIV 的状态更新并行。E、M 的 BF16 L1 影子分别就绪。AIC 读 E 前只等 E 的两半，读 M 前再等 M 的两半。最后一块直接写回 FP32 摘要，省去后继状态事件。
- AllGather 的首 rank 从零态开始，一遍前向同时产出 O 和 FP32 的 E，将 E 直接写入 TX 记录。两条 AIV 各完成本半片的 MTE3 写回后才置生产标志。接收侧从 E0 开始合并，跳过 M0。窗口保留原有记录步长。倍增 PTP 沿用 E/M 路径。
- 每批包含至多 4 个连续 value head。计算组完成一个 head 的两路摘要并写入 TX 后分别置生产标志。本组后续有待算的摘要时继续计算。AllGather 按实际可用核组数轮转分配 head，每个计算组可处理多个 head。发送批次优先均分给没有额外摘要或正式前向 head 的组；这些组不够覆盖所有批次时，在全部计算组之间均分批次。当 head 多于核组时，发送组发布自己的第一个 head 后即处理首轮覆盖的完整批次。批内所有 head 的两路生产标志齐备后即可发送，其余批次仍在组内摘要循环结束后发送。每批仅一个 AIV0 向下游合发，并负责本批 ACK 与退出前的发送确认。每个 head 包含 64 KiB E 和 64 KiB M。
- 某个 head 只等所属批的所有前驱 READY。两条 AIV 分工拷首个 E 的 64 行，随后 AIC 做 FP32 `M @ H`，各 AIV 加本前驱 E 后写回 H0。AIC 收齐该 head 的末次写回再标记完成，计算组接着跑该 head 的正式前向。每批所有 head 的 H0 合成完后单独回 ACK。退出前排空发出的各批 ACK，确保下一 epoch 复用安全。
- H0 走 CP 本地 chunk32 的 FP32 入口，AIC/AIV 以双槽执行正式前向。H0 和末态的临时缓冲由执行器 workspace 提供。

## CP4/CP8 调度实验

`gcp_torch_smoke.py --schedule` 通过测试 session 选择调度，默认是现有的 `ag`。

| 调度 | 通信 | 正式前向分核 |
| --- | --- | --- |
| `ag` | 每批直接发送给所有后继 | 与摘要使用同一映射 |
| `ptp` | 倍增 PTP scan | 与摘要使用同一映射 |
| `balance` | 每批直接发送给所有后继 | 有后继时将正式前向分核轮转 `min(r, G-r)` 组，其中 `G` 为本次计算组数，`r = Hv % G`。多算一个摘要和多算一个正式前向的核组重叠数降至 `max(0, 2r-G)` |
| `ptp-balance` | 倍增 PTP scan | 同 `balance` |

PTP 每轮只向距本 rank `1 << round` 的后继发送。向下一轮发送前，用 FP32 合并左侧区间和本地记录。对较新的记录 `(E_b, M_b)` 和较旧的记录 `(E_a, M_a)`，合成得到 `E_b + M_b @ E_a` 和 `M_b @ M_a`。本地 H0 排除当前 rank，按从最远前驱区间到最近前驱区间的顺序合成。每轮、每批有独立的 RX/TX 和 READY/ACK，需按 `ScanWindowBytes(ranks, heads)` 分配会话。双头组在发完本组后续轮需要的摘要后进入正式前向。

## 构建与验证

设置 `FLA_GDN_CP_SHMEM_SOURCE` 指向已构建的 SHMEM 源码树。用 `bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=flash_gdn_cp -j64` 构建。SHMEM 会话按 `DenseWindowBytes(ranks, heads)` 分配窗口。每批单独计入 READY/ACK 槽位，尾批只传有效 head。运行环境需加载 CANN、当前 OPP，并将同一版本 SHMEM 的动态库加入库路径。测试脚本集中在 `tests/atk/flash_gdn_cp/scripts`。

- `smoke_gdn_cp_kernel.cpp` 通过 SHMEM 的 `aclshmem_add_fusion_example` 构建。include 路径加入本目录 `op_kernel/arch35`。四个进程各传 `4 rank device tcp://IP:port 35`，检查两轮 epoch 的 FP64 H0 和输出。
- `gcp_torch_smoke.py` 默认从 Torch NPU 张量直接调用两段式 ACLNN，加 `--stable` 验证 Stable-ABI 适配器。会话辅助库由 `flash_gdn_cp_test_session.cpp` 编译并链接 SHMEM 和 AscendCL。
- 原基线脚本按 chunk64 Prepare、CP 摘要、AllGather、CP 合并、FwdH 和 FwdO 执行。同机 SHMEM 对照使用 `gcp_baseline_mailbox_kernel.cpp`，在 SHMEM 源码树中将它加入 `aclshmem_add_collective_example(gcp_baseline_mailbox)` 并链接 `shmem`。原基线脚本用 `--shmem-bridge` 指定生成的动态库，用 `--shmem-endpoint` 指定同组 endpoint，用 `--match-bf16-beta` 对齐输入值。

中间 rank 先生成摘要，取得 H0 后运行正式前向。公开接口中的定长多 batch、训练缓存、完整数值开关和正式 session 绑定仍在开发中。
