# Flash GDN CP 前向开发

本分支包含连续切分的 host metadata、CP 数值标杆和设备侧 SHMEM 对称窗口收发。目标入口为 `FlashGdnCpFwd`，计算主体以仓内 A5 GDN chunk32 `GdnFwd32::Kernel` 为基线。目前设备收发通过独立冒烟 kernel 验证。摘要的 FP32 计算、前缀合成、chunk32 真实状态入口与公开算子注册仍待接入同一次主计算 kernel。

## 窗口与进展

每个 head 的通信记录为 128 KiB，依次保存 FP32 E 和 M。每个源 rank 的 RX 和每个目标 rank 的 ACK 按槽拆开。发送先核对旧代次的 ACK，再用 SHMEM put-with-signal 发布新代次。接收组在通知匹配且按平台规则完成缓存可见性处理后读取数据。接收组的最后一次读取完成后才能回 ACK。

`TrySend` 会在目标仍无 credit 时立即返回。实际 put-with-signal 由专属通信 AIV 调用，具备该调用提供的同步完成语义。调用方必须在提交前发布完整本地 payload，并在 SHMEM 逻辑 rank 到 PE 映射已知后传对应 PE。调用方按侧路拓扑决定该设备 API 是否可用。

## 验证

- `tests/atk/flash_gdn_cp/scripts/test_flash_gdn_cp_contract.py` 在 CPU 校验 dense、packed 分片与仿射摘要。FP64 逐 token 公式验证非零入口、GVA 和跨片续算。
- `smoke_flash_gdn_cp_shmem.cpp` 使用 SHMEM 仓库的 `aclshmem_add_fusion_example` 构建。通过 include 路径引用本目录的 `op_kernel/arch35`，测试同机四个 PE 的 payload 可见性、四次信号代次和 ACK。
- `bench_flash_gdn_cp_baseline.py` 测量原有 chunk64 Prepare、CP 摘要、AllGather、CP 合并、FwdH、FwdO。每个 rank 单独采集 `msprof`。由 `report_baseline.py` 从最后一个完整调用取 Prepare 开始至 FwdO 完成的设备跨度，并报告各 rank 最大值。基准输入为 BF16、B=1、HK=16、HV=32、K=V=128。默认开启 Q/K L2Norm 和 beta sigmoid。
