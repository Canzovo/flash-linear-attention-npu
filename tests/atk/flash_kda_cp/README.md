# Flash KDA CP 开发期验证

当前覆盖独立 CPU 数学标杆、FLA 元数据和 Triton Ascend 对照、直接发射的 A3 单 Kernel 前向。尚未归档 ATK 正式验收结果。直接调用程序没有安装到 Python 包。接口范围、状态精度和已测结果见[接口](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/api.md)、[设计](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/design.md)和[验证记录](../../../fla/ops/ascendc/cp/flash_kda_cp/docs/validation.md)。

## CPU 与参考实现

在仓库根目录设置 `FLA_SOURCE` 指向 FLA 提交 `2d065147b71a24af8f92e9fe29a20869d0b40a13` 的检出目录。CPU 用例使用 PyTorch、pytest 和 einops。未设置该变量时跳过可选的 FLA 朴素实现对照。

```bash
export REPO="$PWD"
export PYTHONPATH="$REPO/torch_custom/fla_npu/fla_npu:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
scripts="$REPO/tests/atk/flash_kda_cp/scripts"
python -m pytest -q "$scripts/test_scan.py"
python "$scripts/matrix.py" main
python "$scripts/matrix.py" 16k
python "$scripts/matrix.py" extended
```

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
- 生成、对比时保持形状、布局、PE 置换及门控选项相同。可用 `--world 8 --heads 28 --tokens 130 --layout zigzag --packed --reverse --gate G7` 覆盖余头和折返点。直接程序连续调用三次，保存最后一次的全部有效输出、入口和末态。比较脚本严格检查同序列交接的 FP32 位模式与重置，输出各项误差，不据此替代 ATK。
- 采集时在每个 PE 的程序前加 `msprof --output="$PROFILE"` 并分别指定独立输出位置。按每次发射的 Task Duration(us) 统计，初始化、分配和释放不能并入 Kernel 耗时。正式端到端基线及多轮计划仍需单独执行。

## 未完成的正式验收

还需接入公开入口和原生 ATK 精度标准，固化精度、性能、内存和 TilingKey 覆盖用例，补充反向拦截、长期交替形状和异常会话重建。真实模型样本须保留实际参数、激活和边界。
