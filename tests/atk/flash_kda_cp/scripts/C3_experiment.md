# A3 C3 多根树配对实验

仅用于复现 `95ec27f8` 的 C3 G0 主矩阵。正常构建继续使用原来的倍增。实验构建只编译 16+8 Lookahead 和 24+0 None 两种多根树特化，保留原始倍增目标文件，使用同一个 Host 会话切换。所有 Rank 使用同一库并按相同顺序执行。

## 构建

加载 A3 的 CANN 工具链，设置 SHMEM_ROOT 指向已构建的 SHMEM v1.7.0。在仓库根目录执行以下命令，OUT 指向新的空输出目录。

```bash
op=fla/ops/ascendc/cp/flash_kda_cp
bash "$op/op_host/build.sh" "$OUT/build"
bash "$op/op_host/build_mr.sh" "$OUT/paired"
export FLASH_KDA_CP_LIB="$OUT/paired/lib/libflash_kda_cp.so"
```

## 运行

使用现有 Host G0 的分布式启动环境和相同顺序的物理 PE，每机 16 个 Rank，CP8 使用前 8 个。每个 Rank 需有独立 LOCAL_RANK，统一设置 WORLD_SIZE、MASTER_ADDR、MASTER_PORT、BOOTSTRAP，并分别设置 RANK。每次用新的共享结果目录，所有进程从同一结果目录启动。SCRIPTS 指向本目录。对每个 CP 取下表中对应的一行参数，按 shell 展开为独立用例编号。

| CP | 参数 |
|---:|---|
| 8 | 36 38 40 |
| 16 | {54..71} |
| 32 | {72..89} |
| 64 | {90..107} |
| 128 | {108..125} |

以 CP16 为例，每个 Rank 在各自的环境中运行以下命令，完成后将其 op_summary CSV 复制到对应的 profile 目录第一层。确保每个 Rank 仅保留本批次的文件。

```bash
msprof --output="profile$RANK" python -Bu "$SCRIPTS/c3_ab.py" 5 {54..71} >"rank$RANK" 2>&1
cp "profile$RANK"/PROF_*/mindstudio_profiler_output/op_summary_*.csv "profile$RANK/"
```

全部 Rank 正常退出后，执行 `python "$SCRIPTS/c3_report.py" "$FLASH_KDA_CP_LIB" "$RUN16"`，也可在库参数后顺序传入多个 CP 结果目录。该脚本校验库哈希、派发、输入输出一致性和任务数，再导出逐 Rank 耗时和逐配置结果。预热轮标记为 0。热轮每轮先取最慢 Rank，再取 5 轮中位数。

## 实验约束

多根树参考 [PR #7](https://github.com/Coding-Pangolin/flash-linear-attention-npu/pull/7/changes) 的按头分根方案。8 个连续 PE 组成一组，按 8 个 Head 一组将各 PE 的摘要转给对应的根。每个根上 8 个计算组执行 Sklansky 扫描。组间先移位再二叉倍增，最后将 B 返回原 Head 对应的下一叶。使用真实段首决定哪些边参与合并。实验仅支持每 Rank 一段、组内同机、逻辑 Rank 和 PE 恒等映射。Host 在未使用的段描述区域保存组内起点、跨组起点和发送掩码。保留原 C3 的对称空间大小。A5 的 UDMA、四叉和双波重叠不在本实验内。
