# Flash GDN CP 前向开发

`FlashGdnCp` 是 A5 GDN chunk32 的同机 SHMEM 前向原型。每个 rank 一次混合 kernel 启动完成 FP32 E/M 摘要、跨卡前缀合成和本地递推。当前范围为定长单序列、连续等长切分、BNSD 输入和 BSND 输出、K=V=128，支持 GVA。Q/K/V 和 beta logits 为 BF16，gate 为已处理的 FP32 log decay。核内完成 Q/K L2Norm 与 beta sigmoid。

## 核内数据流

- 两条 AIV 分别执行 E 和 M 的递推，一次从 GM 拉取 32 token，FP32 状态留在 UB。尾块只处理有效 token。M 从单位矩阵开始，E 从零开始。
- 最后一组的 AIV0 独占 SHMEM 进展。所有 head 的两份摘要都经 MTE3 落地后，用 SHMEM put-with-signal 发布整片记录。每个 head 包含 64 KiB E 和 64 KiB M。
- AIV0 按源 rank 顺序合成入口 H0。AIV1 等待本组 H0 走完本地递推前的准备。通信 AIV 在所有 H0 消费完 RX 内容后回 ACK，退出前等待下游 ACK。
- H0 走原有 chunk32 的 FP32 initial state 入口，AIC/AIV 继续执行原有的两槽流水和输出。H0 和末态的临时缓冲由执行器 workspace 提供。

## 构建与验证

设置 `FLA_GDN_CP_SHMEM_SOURCE` 指向已构建的 SHMEM 源码树。用 `bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=flash_gdn_cp -j64` 构建。运行环境需加载 CANN、当前 OPP，并将同一版本 SHMEM 的动态库加入库路径。测试脚本集中在 `tests/atk/flash_gdn_cp/scripts`。

- `smoke_gdn_cp_kernel.cpp` 通过 SHMEM 的 `aclshmem_add_fusion_example` 构建。include 路径加入本目录 `op_kernel/arch35` 和单卡 GDN chunk32 头文件目录。四个进程各传 `4 rank device tcp://IP:port 35`，检查两轮 epoch 的 FP64 H0 和输出。
- `gcp_torch_smoke.py` 默认从 Torch NPU 张量直接调用两段式 ACLNN，加 `--stable` 验证 Stable-ABI 适配器。会话辅助库由 `flash_gdn_cp_test_session.cpp` 编译并链接 SHMEM 和 AscendCL。
- 原基线脚本按 chunk64 Prepare、CP 摘要、AllGather、CP 合并、FwdH 和 FwdO 执行。 同机 SHMEM 对照使用 `gcp_baseline_mailbox_kernel.cpp`，在 SHMEM 源码树中将它加入 `aclshmem_add_collective_example(gcp_baseline_mailbox)` 并链接 `shmem`。原基线脚本用 `--shmem-bridge` 指定生成的动态库，用 `--match-bf16-beta` 对齐输入值。

原型的摘要仍含逐 token 状态更新。下一版需将摘要接入 chunk32 的块内因子和 Cube 更新，以减少计算和等待。公开接口中的多 batch、packed、训练缓存、完整数值开关和正式 session 绑定仍在开发中。
