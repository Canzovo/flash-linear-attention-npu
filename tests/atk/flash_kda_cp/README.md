# Flash KDA CP 开发期验证

当前覆盖独立 CPU 数学标杆、FLA 元数据和 Triton Ascend 对照、直接发射的 A3 单 Kernel 前向。尚未归档 ATK 正式验收结果。直接调用程序没有安装到 Python 包。接口范围、状态精度和已测结果见[接口](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/api.md)、[设计](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/design.md)和[验证记录](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/validation.md)。

## 单机自适应对照

在共享构建的单机连续分区上，使用 `paired.py` 的 `--native --cut 0 --send-first` 和实际的 `--hosts-by-pe`。将下列三个参数传给所有 Rank，表文件相对于脚本目录。前两项建立直接递推对照，第三项启用 C3 比较。保持原调用可以复测对照。

```text
--direct-table calibration/a3_direct.csv
--column-table calibration/a3_columns.csv
--scan-comparison calibration/a3_scan.csv
```

该选项仅影响计划选择。比较性能时逐轮分别取两条路径的最慢 Rank，按形状及输入组分开汇总。G0 的结果不能代替真实模型验证。

### A3 单机按工作量分配准备任务

测试共享桥时同时设置 `TEST_CP_FAMILY=1`、`TEST_CP_PAIR=1`、`TEST_CP_COLUMNS=1`。保留 16 个主组、128 块主缓存、流水级 2 和原有重叠选项。选择 `TEST_PREP_HELPERS=8` 启用按任务量计算的分工。设备至少需要 24 个 Cube 核和 48 个 Vector 核，桥接库在初始化前检查。所有 Rank 使用相同构建，重新启动进程。原四组对照保持 `TEST_PREP_HELPERS=4`。

主测试按每卡 2K、4K、8K，G0 和 G3 分表。16K 单列回归。每次先记录首轮，热轮逐次在各自路径上取最慢 Rank，按形状取中位数。Kernel 加速比等于同批三段式含 CP 任务总耗时除以融合任务耗时。同步区间和设备任务分开统计。分工实现和约束见[设计](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/design.md)。

## CPU 与参考实现

在仓库根目录设置 `FLA_SOURCE` 指向 FLA 提交 `2d065147b71a24af8f92e9fe29a20869d0b40a13` 的检出目录。CPU 用例使用 PyTorch、pytest 和 einops。未设置该变量时跳过可选的 FLA 朴素实现对照。

```bash
export REPO="$PWD"
export PYTHONPATH="$REPO/torch_custom/fla_npu/fla_npu:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scripts="$REPO/tests/atk/flash_kda_cp/scripts"
python -m pytest -q "$scripts"/test*.py
python "$scripts/matrix.py" main
python "$scripts/matrix.py" 16k
python "$scripts/matrix.py" extended
python "$scripts/matrix.py" extended-16k
```

性能矩阵仅使用 HV 32、64、96。主表共 54 例，扩展表共 72 例。16K 单独统计，`16k` 为 CP2、4、8 的 18 例，`extended-16k` 为 CP16、32、64、128 的 24 例。生成清单不代表已实测。下标从零开始，每套独立编号，依次按 CP、HV、长度、dense / packed 排列。历史用例须用形状和布局关联，不直接使用旧下标。

`matrix.py` 的 G0 构造器使用原始 Rank 级 NPU 随机数顺序和种子。主矩阵的 packed 边界为总长的 0、1/16、3/16、13/16 和 1。开发期 `device_case.py` 使用可跨设备复现的 CPU 全序列输入，packed 烟测包含首尾短序列。两者不能混算。

在已安装匹配的 torch_npu 和 Triton Ascend 的独立环境中，绑定一张空闲的健康 NPU 后执行以下命令。确认 JIT 缓存中存在 `fused_recurrent_kda_fwd_kernel_npu` 的实际编译产物。

```bash
PYTHONPATH="$FLA_SOURCE:$PYTHONPATH" python "$scripts/check_fla.py" "$RUN/fla"
```

## 直接启动

使用独立的 CANN 9.3.0 A3 容器。加载 CANN 环境并设置 `SHMEM_ROOT` 指向已构建的 SHMEM v1.7.0 源码根目录。设置 `RUN` 为可写的独立实验目录，先确保所有参与的逻辑设备空闲。开发期二进制使用 CANN 编译器直接构建。

```bash
build="$REPO/fla/ops/ascendc/cp/flash_kda_cp/tests/build_transport.sh"
mkdir -p "$RUN"
cd "$RUN"
bash "$build" transport
TEST_GATE=2 TEST_GROUPS=20 bash "$build" forward
export LD_LIBRARY_PATH="$SHMEM_ROOT/build/lib:$LD_LIBRARY_PATH"
python "$scripts/device_case.py" generate case --world 2 --tokens 100 --gate G6
```

测试驱动每个 PE 启动一个进程，参数依次为 PE 号、总 PE 数、进程可见设备号和 SHMEM 会话的 TCP 引导地址。所有进程使用同一 `BOOTSTRAP` 与输入目录。下例只展示两张已分配的同机卡。跨机时由各节点在对应设备启动自己的 PE。先执行 `transport` 核验 FP32 双槽环形消息，确认通过后再运行 `forward`。

```bash
set -e
for program in transport forward; do
    (cd case && "../$program" 0 2 0 "$BOOTSTRAP") &
    first=$!
    (cd case && "../$program" 1 2 1 "$BOOTSTRAP") &
    second=$!
    wait "$first"
    wait "$second"
done
python "$scripts/device_case.py" compare case --world 2 --tokens 100 --gate G6
```

- `TEST_GATE` 取 0、1、2，分别配合 `--mode external`、`--mode softplus`、`--mode safe`。默认 Safe Gate，编译和输入不匹配时提前拒绝。模板声明与 Host 校验使用 Ascend C 模板接口，直接发射以编译时模板参数实例化。公共 ACLNN 分发尚未接入。
- `TEST_GROUPS` 仅用于测试不同计算组数，上限 20。默认每头一组，余头在本组轮转。串行对照使用 1。该参数不会添加到目标公开接口。
- 生成、对比时保持形状、布局、PE 置换及门控选项相同。可用 `--world 4 --heads 32 --tokens 130 --layout zigzag --packed --reverse --gate G7` 覆盖余头和折返点。直接程序连续调用三次，保存最后一次的全部有效输出、入口和末态。比较脚本严格检查同序列交接的 FP32 位模式与重置，输出各项误差，不据此替代 ATK。
- 采集时在每个 PE 的程序前加 `msprof --output="$PROFILE"` 并分别指定独立输出位置。按每次发射的 Task Duration(us) 统计，初始化、分配和释放不能并入 Kernel 耗时。端到端对照按下节另行执行。

## 单 Kernel 与三段式 CP 配对采集

使用同一 CANN、PyTorch 和 SHMEM 版本。为基线单独编译固定提交的五个算子，确保 `fla_npu.ops.ascendc`、OPP 和 op_api 来自同一份构建。把源码中的 `torch_custom/fla_npu/fla_npu` 加入 Python 搜索路径以加载私有计划模块。指定 `SHMEM_ROOT` 后，在独立构建目录运行以下命令。

```bash
TEST_CACHE_TILES=128 TEST_GROUPS=16 TEST_SCAN=1 bash "$REPO/fla/ops/ascendc/cp/flash_kda_cp/tests/build_transport.sh" bridge
export KDA_BRIDGE="$PWD/libkda_cp.so"
scripts="$REPO/tests/atk/flash_kda_cp/scripts"
```

桥接库只供测试，构建和运行必须选用同一种策略。复测紧凑缓存时使用 16 组、每组 128 块。原有默认参数为 20 组、每组 64 块。128 块不能配 20 组，编译期检查对称堆容量。下表中的选项只作用于测试脚本。

| 路径 | 编译时 TEST_SCAN | 运行时选项 |
| --- | ---: | --- |
| 真实状态交接 | 0 | 无 |
| 固定切点 | 3 | `--cut 0`、`--cut 1`、`--cut 2` 或 `--cut 3` |
| 整段摘要交接 | 3 | `--cut 4`，只支持下述测试构建 |
| 分层扫描 | 2 | `--tree --hosts-by-pe` 后按 PE 逐项列出实际主机编号 |
| 递归倍增 | 1 | `--scan` |

C1 整段交接在内部段上构造完整摘要，保留实际入口并在发出尾态后生成本地输出。首末段仍取零切点。使用独立目录构建下列测试库，再设置 `KDA_BRIDGE`。启动前检查库的 `kda_whole_cut` 声明。该配置也可用普通切点进行对照。连续切分可加 `--send-first`，Zigzag 使用逻辑顺序。

```bash
TEST_LOCAL_X=1 TEST_SCAN_PIPELINE=2 TEST_CUT_PARTS=2 TEST_PREP_HELPERS=4 \
    TEST_CACHE_TILES=128 TEST_GROUPS=16 TEST_SCAN=3 bash "$build" bridge
export KDA_BRIDGE="$PWD/libkda_cp.so"
```

### 输入与评分重叠的独立测试

使用两个独立的构建目录，`build` 指向同一版 `build_transport.sh`。下列第一组配置使用 C3 的 `--scan`，第二组使用 C1 的 `--cut 0 --send-first` 或 `--cut 3 --send-first`。C1 的首末段都取零切点，只有内部段的分工随切点变化。两组均使用 Safe Gate。在任一构建目录完成编译后，将该目录的 `libkda_cp.so` 设为 `KDA_BRIDGE`，所有 Rank 核对动态库散列。

```bash
# C3
TEST_CP_OVERLAP=1 TEST_LOCAL_X=1 TEST_SCAN_PIPELINE=2 TEST_CUT_PARTS=0 \
    TEST_PREP_HELPERS=4 TEST_CACHE_TILES=128 TEST_GROUPS=16 TEST_SCAN=2 bash "$build" bridge

# C1
TEST_CP_OVERLAP=1 TEST_LOCAL_X=1 TEST_SCAN_PIPELINE=0 TEST_CUT_PARTS=2 \
    TEST_PREP_HELPERS=4 TEST_CACHE_TILES=128 TEST_GROUPS=16 TEST_SCAN=3 bash "$build" bridge
```

未设置 `TEST_CP_OVERLAP` 时沿用默认构建。C3 的实验开关同时包含前缀双缓冲与 Qg 输出行复用。只做开关对比时不能将全部差值归因于输入搬运。验证表中的分项对照固定了相同缓存布局。

### 同一会话复用三种扫描策略

显式构建共享测试库，所有 Rank 使用同一个动态库。在每次准备采集时核对二进制散列和 PE 的物理主机分组。未启用该选项时的构建方式不变。

```bash
TEST_CP_FAMILY=1 TEST_CP_OVERLAP=1 TEST_LOCAL_X=1 TEST_SCAN_PIPELINE=2 TEST_CUT_PARTS=0 \
    TEST_PREP_HELPERS=4 TEST_CACHE_TILES=128 TEST_GROUPS=16 TEST_SCAN=2 bash "$build" bridge
```

下面以 CP2 为例。按多卡采集说明设置进程环境，两进程均在同一台主机。切换检查和四批配对测试分别在独立的结果目录运行，每批使用新的进程。每一批中所有 Rank 的参数及离线表都要相同。

1. 在切换检查目录运行 `python -u "$scripts/switch_scan.py" --suite main --family --hosts-by-pe 0 0 >"rank$RANK" 2>&1`。对每个形状的 G0 和 G6 交错运行 C3、C2、C1 的四个切点。六种策略各复访一次，检查输出有限、同策略复访一致、输入不变、每个计划只缓存一次。
2. 分三批运行下节的 msprof 采集和 `paired_report.py`，公共参数为 `--suite main --select {0..17} --repeat 5 --hosts-by-pe 0 0`。三批分别追加 `--cut 0 --send-first`、`--scan`、`--tree`。每批都保留 Rank 输出、调用记录、设备轨迹和完整汇总。
3. 所有进程结束后，在采集目录之外构造离线表。参数使用上述四批的结果目录。生成器校验轨迹与切换输入输出，传入的库、主机分组和这些采集的来源需由启动方核对。
4. 在独立的第四批配对测量中，传入同样的公共参数并追加 `--policy "$policy"`。不要再指定固定扫描选项。核对实际记录的 scan、cut、send_first 和对应固定路径的输出，独立统计端到端加速比。

```bash
python "$scripts/family_calibrate.py" --library "$KDA_BRIDGE" --suite main --hosts-by-pe 0 0 \
    --switch "$switch" --cut "$cut" --doubling "$doubling" --tree "$tree" --out "$policy"
```

`--family` 的切换检查覆盖 main 和 extended。生成器要求该 CP 的形状完整、两组输入均有全体 Rank 的切换记录。表内仅允许连续分区，C1 仅自动选择零切点且独立发送段优先。策略、复用和拒绝条件见设计文档。切换指纹检查只用于回归。

### 零切点窗口的验证

- 共享构建以 `--cut 0 --send-first` 调用 C1。主表用 `--suite main`，每卡 16K 用 `--suite 16k`。在同一会话检查不同策略的缓存复用时，`switch_scan.py --family` 也接受 `16k` 和 `extended-16k`，主机映射仍需与 Rank 顺序相符。
- 用 `scan_cache_check.py --reverse --all-gates --cut 0` 检查 128 块主区、160 块物理容量附近以及长段非对齐尾块。用同一配置的原版检查复访指纹。要验证 C3，去掉两端的切点参数。不同数学路径间的指纹差异另记，不能用同策略复访代替双标杆。
- `direct_wave.project` 的输入是连续切分计划、HV、标定的微秒代价和有向 PE 对的交接时间。以每批 16 头推进，返回逐 Rank 的结束时间、等待总时间、回执等待和首批等待。用 `cache_tiles=128, window_helpers=False` 表示原版。默认按共享构建的物理容量切分。它不读取张量，也不发射算子。

### 多卡配对采集

每个 Rank 单独设置 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT` 和 SHMEM 的 `BOOTSTRAP`，各 Rank 在同一结果目录下写入不同文件。以下示例要求已经启动完整的 128 个进程，且每个进程绑定不同的物理卡。扩展表 CP128 的下标为 54 至 71，可按头数分成每批 6 例。主表 CP2、CP4、CP8 分别取 0～17、18～35、36～53，改用 `--suite main`。

```bash
msprof --output="profile$RANK" python -u "$scripts/paired.py" \
    --suite extended --scan --select 54 55 56 57 58 59 --repeat 5 >"rank$RANK" 2>&1
# 所有 Rank 完成后汇总
python "$scripts/paired_report.py" . 128
python "$scripts/paired_report.py" . 128 --host-only
```

两路共用已生成的输入。会话初始化、进程组初始化、输入生成和输出校验在调用区间外，首次调用包含本次计划构造。首轮与后续轮次分开统计。每轮交换执行顺序，计时区间从显式同步返回开始，到调用后首次设备同步返回结束。默认模式验证设备任务顺序和 Host 同步事件。设备任务缺失时只允许单独导出 `host_paired.csv` 和 `host_intervals.jsonl`，不能据此推断设备任务耗时。缺少 Rank、信号检查失败、同步记录不完整或输入输出不稳定时均拒绝汇总。

### C3 连续切分的独立发送段优先

使用同一构建和同一组输入分批比较 `--scan` 与 `--scan --send-first`。CP8 每卡 2K 至 8K 使用 `--suite main --select {36..53}`，每卡 16K 使用 `--suite 16k --select {12..17}`。C3 只在本卡既要接收入口又有另一条独立序列向后发送时重排。先用 `--repeat 5`，交换两批启动顺序再用 `--repeat 10`。每批独立汇总，逐卡比较输入和输出指纹，分别核对三段式、原顺序和发送优先的最慢 Rank 及最长热轮。新增选项不改变 C1 原有含义，仅用于连续分区的 C1 和 C3 显式对照，不能与 `--tree` 或 `--policy` 合用。

## 跨批次核对

先对每批结果执行 `paired_report.py --host-only`，并单独尝试严格的设备任务核验。在每批独立的结果目录中保留两类报告。以下示例要求输入目录合计恰好覆盖 CP128 的 18 个 G0 用例，首轮单列，另有至少 5 轮。对全量扩展表去掉 `--worlds 128` 并补齐其他 CP 的结果目录。

```bash
python "$scripts/suite_report.py" --suite extended --worlds 128 --out "$OUT" "$BATCHES"/*
```

脚本逐例复核 Rank 数量、形状、布局、策略、同一 Rank 的输入输出哈希和计时区间。每轮取最慢 Rank，随后按各路中位数计算加速比。用例遗漏或跨批次重复均终止汇总。没有完整设备任务的批次只保留端到端结果。汇总同时生成未达两倍的用例、退化用例和逐调用压缩 CSV。

### 合成门控的配对复测

`paired.py` 和 `suite_report.py` 都接受 `--gate`。默认 G0 沿用原始采样和文件名。G3、G4、G5、G6 分别以 0.9、0.99、0.999、0.9999 为目标保留率。G7 的偶数通道使用 G6，奇数通道保留原始 G0 采样。G8 在交替通道使用 −100 和 100。构造过程沿用同一随机种子和抽样顺序，门控在计算输入指纹和计时前设置，两个实现共用同一份输入。G1、G2 需要真实模型样本。

以每卡 2K 至 8K 的 G7 为例，在各 Rank 的配对命令中增加 `--gate G7`，分别用 CP2、CP4、CP8 执行主表各自的 18 个形状。把三批数据按上节流程独立导出后汇总。

```bash
python "$scripts/suite_report.py" --suite main --gate G7 --out "$OUT" "$CP2" "$CP4" "$CP8"
```

该命令生成 `main_G7_54.csv`、`main_G7_calls.csv.gz` 及相应的未达标和退化明细。扩展表使用 `--suite extended` 并提供 CP16、CP32、CP64、CP128 各批结果。每批日志的门控必须与指定值一致，禁止跨门控拼表。各形状的设备时间只在任务记录完整时用于比较。

## 最慢 Rank 和预算核对

完成 `paired_report.py` 的设备任务核验后，执行 `python "$scripts/sync_windows.py" "$OUT" "$WORLD_SIZE" "$OUT/windows.csv"`。保留各 Rank 的首次调用和全部热轮。脚本核对同一进程线程的同步事件、调用起止与跨 Rank 顺序。以最后一次设备同步的入口为界，`before_sync_us` 和 `sync_us` 两段之和等于该次端到端时间。首段包含异步发射期间已执行的设备工作，末段包含尚未完成的计算和通信。两段都不能直接当作纯 Host 成本。用同一 Rank、轮次和路径关联设备任务时长，不对 Host 和设备的时间戳做减法。

需要对照同次融合调用的 Cube 和 Vector 流水时执行下列命令。支持直接写入 CSV 或压缩 CSV。

```bash
python "$scripts/fused_pipes.py" "$OUT" "$WORLD_SIZE" "$OUT/fused_pipes.csv.gz"
```

脚本使用 `intervals.jsonl` 中的 Rank、设备任务起始时间、名称和时长逐项匹配 `op_summary`。时间戳保留十进制精度。每次融合必须有且只有一个 MIX_AIC 任务。重复、遗漏、跨 Rank 顺序不同、设备时长不符或计数器无效时终止导出。首次调用的轮号为 0。分析每轮的最慢卡时，按端到端时长和按设备时长选出的 Rank 可能不同，需要分别保留。各流水存在重叠，不能相加为总耗时，也不宜将向量核标量计数直接解释成通信等待。

若三段式缺失部分设备任务，可另跑 `python "$scripts/fused_pipes.py" "$OUT" "$WORLD_SIZE" "$OUT/scan_only.csv.gz" --scan-only`。仅适用于每次融合调用发射一个 KdaCpScan 的配对驱动。脚本重新核对所有 Rank 的原始调用记录和 Host 同步窗口，按每卡的发射顺序与设备上按起始时间排序的融合任务一一配对，不对齐两种时钟。融合任务数不符、时间戳重复或任一 Rank 缺失时不导出。该表只用于分析融合设备耗时和流水，不能据此补算三段式设备耗时，也不把原批次标为设备任务完整。

将逐例 `coverage.csv` 及同批次的逐卡任务 `tasks/<sample>.csv.gz` 放在同一实验目录，执行 `python "$scripts/rank_budget.py" "$OUT"`。所有时长以 us 为单位。每个形状先用三段式各轮最慢 Rank 的时长中位数计算 2× 的时间上限。首次调用不参与中位数。计时缺失、Rank 重复、融合发射多次或报告与实际时长不一致时停止汇总。

`rank_budget.csv` 的 `slowest_ranks`、`slowest_host_us`、`same_rank_device_us` 和 `same_rank_gap_us` 按热轮对应，保留每轮最慢 Rank 及其同卡设备时长和差值。并列时采用较小的 Rank。`median_same_rank_gap_us` 先计算同卡差值再取中位数。该差值可能含发射和等待等开销，无法单独测量计划查询成本。

## 长段缓存验证

C2/C3 双缓冲构建在段长超过 128 块时保留首批和备用区中的末批 Prepare 结果。16 个主组全部参与、本卡单段且长度达到 10240 时，协作组分担首批的最后 48 块。`test_prefix_cache.py` 在 CPU 上回放主区和备用区的槽位，覆盖多次回绕和部分尾块。C1 仍按实际切点回放。用 `scan_cache_check.py --reverse --all-gates` 检查缓存边界和重复访问，覆盖 8192 附近、备用区第一次写满的 10240 附近及后续回绕。对比两次运行时使用同一版本的检查脚本。

16K 每个 CP 各六例。使用配对脚本的 `--suite extended-16k` 配合 `--select`，CP16 的索引为 0～5，CP32 为 6～11，CP64 为 12～17，CP128 为 18～23。启动时使用完整的对应卡组。用 `suite_report.py` 指定同名 suite 和实际运行的 `--worlds`，即可独立汇总。CP128 不足 128 卡时不可代测。

## 对齐各 Rank 的实际计算量

`scan_roles.py` 接收 `suite_report.py` 导出的全形状汇总及同一批 `fused_pipes.py` 生成的逐 Rank 流水表。一个输入批次需要有相同的 suite 和形状集合。若 `suite_report.py` 合并了多批，先按一一对应的 suite 与 index 选取本批记录。流水文件支持 CSV 和 gzip。分析仅依赖 Python 标准库，沿用上面的 PYTHONPATH。

```bash
python "$scripts/scan_roles.py" "$jobs" "$pipes" "$roles"
```

脚本用全局边界重建连续分区，按本地段数、前驱数、后继数和需要构造摘要的分块总数分组。C3 只统计有后继的段。C2 还统计有前驱的链尾。C1 根据实际切点计算本地前缀，C0 为零。例子中 CP32 的 packed 场景有四个链尾，序号分别是 1、5、25、31。物理卡号不会改变这些逻辑依赖。

先验证每轮全体 Rank 完整且不重复，再核对两种逐轮峰值的热轮中位数与配对报告一致。首轮仅检查覆盖。每组每轮对固定成员取中位数，再对热轮取中位数。slowest_host_rounds 与 slowest_device_rounds 分别统计该组在全体 Rank 中出现端到端和设备最大值的次数，同值取较小 Rank。逐组统计用于分析计数器。判断是否达到 2× 时仍按所有 Rank 的端到端峰值。

## C1 与 C3 缓存复访

使用同一个桥接库配置、相同 PE 映射和相同切点，对比两个独立构建。每个 PE 独立写记录，运行环境设置同配对测试。C1 按四分之一为单位传入切点，并对独立发送段优先排序。省略 `--cut` 时使用原有 C3 检查。C1 的零切点需要显式传入 `--cut 0`。

```bash
python -u "$scripts/scan_cache_check.py" --reverse --all-gates --cut 3 >"rank$RANK"
# 两组 CP4 运行结束后
python "$scripts/scan_cache_check.py" --world 4 --reverse --all-gates --cut 3 --compare "$control" "$candidate"
```

每个 PE 用 23 种长度和两种分段方式运行七种门控，然后逆序再次访问。每次重新创建输入并检查输入未被修改、输出有限、重复调用稳定。计入计划缓存的是边界、设备、头数、映射和切点等元数据。不同的门控数值继续使用相同的 Safe Gate 模式，不影响计划。检查器拒绝混用 C1 与 C3 记录，或对比两个不同切点。

C3 的长段复访可单独选用 `--bank-boundaries` 检查备用区回绕，或选用 `--receiver-boundaries` 检查链尾。两者均与 `--cut` 互斥。链尾组用 HV64 的 12287、16383、16384 和 HV96 的 16384。dense 检查首批 10240 个 token 后的完整批次和余数。packed 在链首尾保留独立短序列，检查同卡多段的原有路径。两次发射和对比时使用相同的选项。

```bash
python -u "$scripts/scan_cache_check.py" --receiver-boundaries --reverse --all-gates >"rank$RANK"
python "$scripts/scan_cache_check.py" --world 4 --receiver-boundaries --reverse --all-gates --compare "$control" "$candidate"
```

## Zigzag 设备检查

为每个 PE 设置 `RANK`、`LOCAL_RANK`、`WORLD_SIZE` 和同一个 `BOOTSTRAP`。由测试启动器在每个进程传入 `KDA_BRIDGE` 并在独立结果目录发射。以下示例使用 CP4 的 C1，构建桥接库时指定 `TEST_SCAN=3`。C0 使用 `TEST_SCAN=0` 并省略 `--cut`。C2、C3 设备入口仅支持连续切分。

```bash
python -u "$scripts/zigzag_check.py" --heads 32 --cut 3 --reverse >"rank$RANK" 2>&1
# 所有进程成功结束后，使用同一结果目录
python "$scripts/zigzag_report.py" . 4
```

检查连续调用三次的输出一致性，切换 dense、packed 和折返点重置后再回到 dense。按逻辑位置拼接并与未切分 FP64 递推对照。指定 C1 切点时，检查程序还会保存同切点的分块混合精度参考结果 `mixed-*.pt` 并检查参考链的入口和尾态。

## 未完成的正式验收

还需接入公开入口和原生 ATK 精度标准，固化精度、性能、内存和 TilingKey 覆盖用例，补充反向拦截、长期交替形状和异常会话重建。真实模型样本须保留实际参数、激活和边界。

## G0 单流计划切换

使用测试代码中的 `switch_batch.cpp` 作为独立共享库，用 C++17、-O2、-fPIC、-shared 编译，包含算子 op_host 与 CANN 头文件，链接 ascendcl 和 dl。分别指定两个版本的 FLASH_KDA_CP_LIB。每个 Rank 运行 `switch_session.py --driver <测试共享库>`，提供与 host_g0 相同的引导地址、设备和分布式环境，所有 Rank 使用同一节点。输出目录按版本和 CP 隔离。

每种输入预分配缓冲区，预热一轮。常规计时用 5 个热轮，每轮重复完整模式 6 次。每个计时区间只在开始之前对齐各 Rank，结束时同步一次绑定流。记录 C++ 侧每步耗时，包含 Prepare、Forward、队尾等待和错误检查，不含输入生成、建连、输出分配和校验。reuse 对照在热轮跳过 Prepare。每轮先取 Rank 最大值，再取中位数。

另用 msprof 加上 `--rounds 1 --loops 3` 采集 Kernel，保留逐 Rank 的 op_summary。使用 `switch_report.py CP 旧版目录 新版目录 旧版采集目录 新版采集目录 输出.csv`。按每步最慢 Rank 的 Task Duration 汇总每个交替周期，取三个热周期的中位数。两类时间来自不同进程，不能直接相减作为 Host 开销。
