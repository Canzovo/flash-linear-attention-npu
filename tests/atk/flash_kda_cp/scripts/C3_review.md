# C3 固定 8 根消融实验

本分支在 `cd208eb7` 上验证跨组和回传改动，只用于 A3 的 G0 配对基准测试。保留原调度和默认倍增。小规模试跑中曾观察到停滞，不能作为生产实现。

## 构建

先按父提交的 C3_experiment.md 构建倍增和原版 8 根目标文件。将父提交的配对目录命名为 `v2`，与 `build` 和新实验目录同级。以下命令使用已配置好的 CANN、SHMEM_ROOT 和全新的 OUT 目录。BASE 指向父提交工作树。

```bash
op=fla/ops/ascendc/cp/flash_kda_cp/op_host
bash "$BASE/$op/build.sh" "$OUT/build"
bash "$BASE/$op/build_mr.sh" "$OUT/v2"
bash "$op/build_mr.sh" "$OUT/review"
export FLASH_KDA_CP_LIB="$OUT/review/lib/libflash_kda_cp.so"
```

## 运行

沿用父提交的启动方式和每 16 个 rank 同机的映射。各 rank 的运行目录一致，测试脚本所在目录加入 PYTHONPATH。每组 8 个 rank。编号 0 为倍增，1 为原 8 根，2 为两阶段四叉，3 按需省略 A，4 进一步将 ACK 等待移到本地放行后，5 进一步合并同一 head 两条 lane 的分发与回传。后四个版本逐项累加。

```bash
python sym8.py
msprof --output="profile$RANK" python review_ab.py 3 0,1,2,3,4,5 114 115 120 121 116 117 122 123 > "rank$RANK" 2>&1
```

示例是 CP128 的第一批。每个批次使用单独的目录。CP16、32、64、128 各从编号 54、72、90、108 开始。第一批偏移依次为 6、7、12、13、8、9、14、15，第二批为 10、11、16、17、0、1、2、3、4、5。CP8 单独测编号 36、38、40。把每个 rank 的 op_summary CSV 放在对应的 profile 目录第一层，再用 `python ana8.py "$FLASH_KDA_CP_LIB" 批次目录...` 汇总。若存在与原实验对应的 92008、92016、92032、92064、92128 目录，汇总同时比对原始输入和输出摘要。

变体使用备选段描述区存储收发掩码，仅适用于每个 rank 只有一段、按 rank 顺序映射 PE、每组位于同一机器的配置。B-only 需要前缀已覆盖序列开头且初始状态为零。第二阶段传输的窗口仅在需要时跨越四组，多个对端仍然顺序发送及合并。
