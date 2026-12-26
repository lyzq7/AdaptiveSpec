# AdaptiveSpec 学习资料与实验归档

## 从读本开始

在 GitHub 打开下列两个文件，分别点击 **Download raw file**，放在同一目录，保留文件名。双击第一份即可离线阅读，无需安装模型。已克隆仓库时直接打开本目录里的文件。

1. [AdaptiveSpec-guide.html](AdaptiveSpec-guide.html) 收录 36 个页面、源码定位、公式、流程图和实测图表。第一次学可以先读第 00 章，再跟着第 10 章单步看一次拒绝。
2. [AdaptiveSpec-trace.html](AdaptiveSpec-trace.html) 可以逐轮查看 CPU 和 GPU 上的候选、验证与回滚。

## 查实验结果

- [七模式报告](../docs/BENCHMARK_REPORT.md) 汇总 3,360 次主实验。可以直接看 [CPU 统计](results/final/cpu/summary.json) 和 [HIP 统计](results/final/hip/summary.json)。
- [results](results/) 保存 257 份文件，包括原始记录、数值探针、边界案例、压测、覆盖率和脱敏日志。[证据压缩包](AdaptiveSpec-evidence.zip) 包含相同的 results 目录。
- [extra-runs](extra-runs/) 另存 48 份开发期记录与图表，不参与正式统计。
- [版本对照](results/SOURCES.md) 记录不同实验对应的 [六份历史源码](revisions/)。读本和交付时源码固定在 `921638b`，提供 [ZIP](AdaptiveSpec-source.zip) 和 [tar.gz](AdaptiveSpec-source.tar.gz) 两种格式。最新说明以仓库 [首页](../README.md) 为准。

## 核验归档

在完整仓库的根目录使用 WSL 或 Linux 运行以下命令。核验已有数据不需要模型或 GPU。

```bash
(cd delivery && sha256sum --quiet -c SHA256SUMS)
python3 -B benchmarks/verify_delivery.py --root delivery/results
```

第一条成功时不输出内容。第二条校验 4,224 条主实验及消融记录、124 条边界记录和 28 条快速测试记录，并比对报告。`cli_replay` 为 `false` 表示本次只核验归档，未调用可执行程序重放。

## 运行预编译程序

| 下载 | 适用环境 |
| --- | --- |
| [CPU 版](aspec-cpu-linux-x86_64.tar.gz) | x86-64，支持 AVX2、F16C、FMA 和 BMI2 |

CPU 包由 `921638b` 的源码重新构建，包含命令行、HTTP 服务、基准、测试、llama.cpp 与 ggml 动态库和第三方许可。正式测速所用的程序摘要见各实验的 manifest。重新打包时关闭了 `GGML_NATIVE`，改为从包内相对路径加载动态库，请勿用新包的速度替代原始报告。

测试环境为 WSL2 Ubuntu 26.04 x86-64，需 glibc 2.43、支持 GLIBCXX_3.4.32 的 libstdc++ 和 libgomp。可用 `ldd --version` 检查系统版本。旧版 Linux 或其他 GPU 请参考[源码构建说明](../README.md)，Windows 请在 WSL 内运行。

### 用 CPU 跑一个例子

在仓库根目录用 Bash 执行。运行单元测试无需权重。最后两行演示如何获取并校验一个目标模型，然后做 24 个 token 的补全。模型权重未随包分发。

```bash
mkdir -p build/prebuilt
tar -xzf delivery/aspec-cpu-linux-x86_64.tar.gz -C build/prebuilt
bin=build/prebuilt/aspec-cpu/bin
"$bin/unit_tests"
python3 scripts/fetch.py --model target
"$bin/aspec" --config configs/cpu.json --mode fixed --k 4 --max-tokens 24 \
  --prompt 'one two three one two three one two'
```

只想重放实验时，解压 CPU 包后即可执行以下命令，不需要下载模型。

```bash
python3 -B benchmarks/verify_delivery.py --root delivery/results \
  --replay-exe "$PWD/build/prebuilt/aspec-cpu/bin/aspec"
```
