# OpenKDA：面向 AMD 与多后端异构算力的开源算子设计智能体

> **语言**：[English (README.md)](README.md) | **简体中文**  
> **魔搭 AI 公开赛 2027 · 赛道 1.1 (`OpenKDA`)** & **Build on SGLang 黑客松 (`OpenKDA-SGLang`)**  
> **核心定位**：将上游 NVIDIA-only 的 [`NVlabs/kda`](https://github.com/NVlabs/kda)（强绑定 `pynvml` / `nvidia-smi` / `nvcc` / `ncu`）彻底解耦为 **零 `pynvml`、零第三方运行时依赖** 的四架构自主算子设计、防作弊隔离裁判、硬件计数器诊断与 **SGLang/FLA 零侵入热插拔推理加速框架**。

---

## 为什么做 OpenKDA？（痛点与破局）

上游 `NVlabs/kda` 证明了大模型驱动的自主 Kernel Design Agent 能够写出超越手写基线的 GPU 算子，但它从设备探测、锁频、剖析到硬件知识库全链路硬编码 NVIDIA CUDA——在 **AMD Strix Halo (`gfx1151`)**、**Radeon AI PRO R9700 (`gfx1201`)**、**Instinct MI300X / MI308X (`gfx942`)** 或国产非英伟达芯片（**沐曦 C550**、**华为昇腾 910B**）上连探测阶段都无法通过。

**`OpenKDA v0.3.0`** 提供了一套开箱即用、经红队对抗审计且已在多款真实物理芯片跑通的开源底座：

```mermaid
flowchart TD
    A["多厂商硬件抽象层 HardwareBackend\nAMD ROCm / MetaX MACA / Ascend NPU / NVIDIA CUDA\n（零 pynvml 依赖 · 自动匹配冷缓存冲洗与硬件 SKILL.md）"] --> B["自主演进算子代理 EvolutionaryKernelAgent\n纯标准库 OpenAI 兼容协议（ModelScope / vLLM / SGLang）\n自动注入硬件 SKILL.md + rocprofv3 瓶颈诊断 + 逐 shape 掉队反馈"]
    B --> C["第 0 关：AST 静态防作弊门禁 static_gate.py\n执行前直接拦截 SDPA / torch.ops / fla / flashinfer / subprocess / 伪装饰器"]
    C --> D["子进程隔离防作弊裁判 subprocess_judge.py + _worker.py\n环境密钥脱敏 · 防伪 Nonce · 进程组 SIGKILL 超时 · 3 种子精度校验\n只读输入篡改/别名/跨调用缓存复用/退化零输出检测 · 配对 ABBA 10% 热漂移钳位"]
    D --> E["防篡改 SHA-256 JSONL 账本 + rocprofv3 计数器诊断\nopenkda profile · openkda report --format html（离线评委看板）"]
```

---

## 支持的四类异构硬件后端（零 `pynvml`）

| 硬件后端 | 目标芯片与架构 | 探测与剖析工具 | 冷缓存冲洗策略 | 硬件知识库（自动注入） |
| :--- | :--- | :--- | :--- | :--- |
| **`AMDROCmBackend`** | **Instinct MI300X / MI308X (`gfx942`)**<br>**Strix Halo (`gfx1151`)**<br>**Radeon AI PRO R9700 (`gfx1201`)** | `amd-smi` → `rocm-smi` → `torch.version.hip`<br>`rocprofv3` 计数器解析与瓶颈分类 | `gfx942`：`512 MB`（2×256 MB MALL）<br>`gfx1151`：上限 `48 MB`（保护统一内存）<br>`gfx1201`：`128 MB`（2×64 MB L3） | `amd-mi300x-gfx942`<br>`amd-strix-halo-gfx1151`<br>`amd-r9700-gfx1201`<br>`rocm-profiling` |
| **`MetaXMACABackend`** | **沐曦 曦云 C550 (`maca_80`, 64 GB HBM, Wave64)** | `mx-smi` / `mcpti` | `32 MB`（4×8 MB L2） | `metax-c550-maca` |
| **`AscendNPUBackend`** | **华为昇腾 910B / 910C / 950（192 KB UB）** | `npu-smi` / `msprof` | `128–384 MB` | `triton_ascend` / `tilelang_ascend` |
| **`NVIDIACUDABackend`** | **NVIDIA Ampere / Hopper / Blackwell** | 纯 CLI `nvidia-smi` / `ncu`（零 `pynvml`） | `64–256 MB` | SM80–SM120 规则 |

---

## 真实多芯硬件在环实证（零稻草人 Eager 基线，100% 原始逐字账本）

### 1. 真实 AMD ROCm 7.2 CDNA3（`AMD Instinct MI308X` / `gfx942`，80 CUs，191.69 GiB HBM3）
全部测试均在物理 MI308X（`Card Model 0x74b6` / `M3080202`，`torch 2.12.0`，`HIP 7.2.53211`，`Triton 3.7.1`，`rocprofv3 1.1.0`）上以 **512 MB 冷 MALL 冲洗 + 子进程隔离 + Stage 0 AST 门禁 + 3 种子 `[0, 1337, 2027]`** 严格对标 **真实上游 `fla-org/flash-linear-attention` Triton 内核**（原始逐字账本：[`evidence/amd_gfx942_suite_ledger.jsonl`](evidence/amd_gfx942_suite_ledger.jsonl)｜实机 `rocprofv3` 诊断：[`evidence/amd_gfx942_rocprof_summary.json`](evidence/amd_gfx942_rocprof_summary.json)）：

| 算子 / 实测项目（对标真实上游 `FLA` Triton） | 冷 512MB MALL ABBA 均值 vs 上游 `FLA` | vs FP32 参考 | 关键实测发现 |
| :--- | :---: | :---: | :--- |
| **`kda_l2norm_fwd`**（Gen-0 `seed`） | **1.10×** | **7.13×** | `T=65536, D=128` 达 `1.25×`；非 2 次幂 `D=96` 掉队 `0.97×` |
| **`kda_l2norm_fwd`**（Gen-1 `evolved`：`D=96` 64+32 拆分 + Wave64 autotune） | **1.16×** | **7.46×** | **5/5 形状全线跑赢上游 `FLA`！** `D=96` 跃升至 **`1.17×`**（`56.7` vs `66.1 us`），`T=65536` 达 **`1.28×`** |
| **`fused_kda_gate`**（vs `fla.ops.kda.gate.fused_kda_gate`） | **1.20×** | **4.40×** | 长序列 `B=4, T=2048, K=128` 达 **`1.62×`**、`T=512` 达 **`1.49×`**、非 2 次幂 `K=96` 达 **`1.28×`**；并在 `decode_B=64` 实机触发 ABBA 热漂移钳位防虚标 |
| **`fused_rmsnorm_gated`**（vs `fla.modules.norm.fused_norm_gate.rms_norm_gated`） | **1.12×** | **5.12×** | `decode T=64` 达 **`1.58×`**（`6.94` vs `10.96 us`），`prefill T=2048` 达 **`1.25×`**，`D=96` 达 **`1.01×`** |
| **真机 `rocprofv3` 硬件性能计数器**（`_kda_l2norm_rocm_kernel`） | **`MEMORY_BANDWIDTH_BOUND`** | — | 实采 `FETCH_SIZE = 131,085 KB` → **`1,179.9 GB/s`** 读带宽（`avg=113.77 us`, `31` 次调用, `98.53%`, `VGPR=20`, `SGPR=32`, `LDS=0 B`, `Scratch=0 B`, `WG=256`, `GridWGs=32768`） |
| **实机 Roofline 与上游 `FLA` KDA/GDN 冒烟** | **PASS** | — | 实测 `85.6 TFLOPS FP16 / 77.6 TFLOPS BF16 / 1902.4 GB/s` HBM 拷贝；`chunk_kda` 前反向（`1862.9 us`）与 `chunk_gated_delta_rule`（`1566.9 us`）均 `PASS` |

- **离线可交互评委看板**：已基于上述全部原始账本与 `rocprofv3` 计数器预生成 [`evidence/openkda_dashboard.html`](evidence/openkda_dashboard.html)（24 KB，零外链 CDN，双击浏览器即可查看）。
- **同卡验证与上游生态反哺（11 枚高含金量活跃上游 PR）**：
  - **AMD `gfx942` ROCm 7.2 实卡验证**：[`ROCm/aiter#10264`](https://github.com/ROCm/aiter/pull/10264)（MLA `-inf` NaN：`3 failed -> 9 passed`）、[`ROCm/aiter#10266`](https://github.com/ROCm/aiter/pull/10266)（FlashKDA 慢衰减：`9.58e-3 / 4.16e-2 fail -> 89 passed`，提前拦截 `gfx942` 64 KiB LDS 溢出）、[`triton-lang/triton#13418`](https://github.com/triton-lang/triton/pull/13418)（AMD `HIPLauncher` 多 CTA scratch 分配）、[`vllm-project/vllm#77685`](https://github.com/vllm-project/vllm/pull/77685) / [`#77686`](https://github.com/vllm-project/vllm/pull/77686)（TurboQuant SoA 与超 $2^{31}$ `int64`）。
  - **国产大模型推理 PD 分离 KV Cache 底座（`vLLM-Ascend` 实测缺陷）**：[`kvcache-ai/Mooncake#6909`](https://github.com/kvcache-ai/Mooncake/pull/6909)（`Fixes #6844`，稀疏 `device_extra_refs` 修复重复 Hash 逐出误删 4,352 tokens 前缀，ASan+UBSan `58/58` 全绿、官方前置 CI 4/4 全绿）。

---

## SGLang / FLA 零侵入热插拔加速与公平端到端基准

为把 OpenKDA 演进出的 AMD Wave64 Triton 算子直接落地到 **SGLang** 与 **FLA（`KimiDeltaAttention`）** 真实推理链路，同时不侵入上游引擎源码、不破坏 SGLang 多进程 `fork` 模型：

- **零侵入懒加载 `sys.meta_path` 注入（[`src/openkda/integrations/sglang_kda_patch.py`](src/openkda/integrations/sglang_kda_patch.py)）**：`write_sglang_sitecustomize()` 生成纯标准库 `sitecustomize.py`，仅在进程真正导入 `sglang.kernels.ops.attention.fla.*`、`sglang.srt.layers.attention.fla.*`、`fla.modules.norm.*` 或 `fla.ops.kda.*` 时才注入 OpenKDA Wave64 Triton 核（**启动时不提前 `import torch`**，兼容 `fork` 多进程与 PEP 660 editable 安装；精准区分 SGLang 单张量 `y` 与 FLA 二元组 `(y, rstd)` 返回契约，并在不满足形状/梯度守卫时安全回退原实现）。
- **单脚本公平端到端 KDA 基准（[`examples/bench_sglang_kda_e2e.py`](examples/bench_sglang_kda_e2e.py)）**：同脚本开关对比真实上游 FLA `KimiDeltaAttention`（Eager vs `torch.compile(default)` 等量 warmup/iters + 等价校验 vs OpenKDA Triton 注入），支持挂载真实 `sglang.bench_one_batch_server` ABBA 开关，输出严格 RFC 8259 JSON。
- **`ROCm/aiter#10266` 三方精度与核级延迟验证器（[`examples/verify_aiter_10266_adiag.py`](examples/verify_aiter_10266_adiag.py)）**：系统对比 `raw_bf16` vs PR `#10266`（`a_minus_i`）vs 候选方案 `fp32_a_diag`（每段每头仅 512 B，占 `A_seg` 0.78%），在 5 组边界体制（含 `#10083` 慢衰减及 Copilot `#discussion_r5053226182` 强衰减 `A=2^-10` & `h0=1003.0`）实现 **9/9 CPU 数学断言全通过**，并内置 MI308X Wave 2 一键实卡接棒脚本 [`scripts/mi308x_wave2_baton2.sh`](scripts/mi308x_wave2_baton2.sh)。

### 2. 真实物理沐曦 C550（64 GB, `maca_80`）与 NVIDIA A10（24 GB）
在物理独占 64 GB 沐曦 C550（Wave64、64 KiB SRAM/AP，与 AMD CDNA3 共享 Wave64 + 64 KiB LDS 物理约束，账本：[`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl)）与 NVIDIA A10 上同样完成全链路验证，并向上游提交 5 支真卡实测 PR：

| 算子 / 贡献 | 上游 PR | 冷 L2 ABBA 账本（vs 通用 / vs Ref） | 官方热缓存套件 vs Torch Ref |
| :--- | :--- | :---: | :---: |
| `extend_attention` (`bf16`) | [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) | **6.48×**（最高 **13.35×**）/ **13.27×** | **20.22×**（7 组 shape；反超 MTT S5000 的 19.58×） |
| `context_attention` (`fp32`) | [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) | **2.37×**（最高 **4.41×**）/ **5.64×** | 核心 6 组 **5.37×** / 全 10 组 **9.45×** |
| MetaX MACA 完整后端 + Wave64/LDS 修复 | [`fla-org/flash-linear-attention#2311`](https://github.com/fla-org/flash-linear-attention/pull/2311) | `chunk_kda` **55.10×**（`3.63 ms`） | 上游 H100 CI 零跳过全绿，同步修复共享的 64 KB LDS Bug |
| V1 Triton Decode & GLM-5-Next KDA | [`MetaX-MACA/vLLM-metax#407`](https://github.com/MetaX-MACA/vLLM-metax/pull/407) / [`#408`](https://github.com/MetaX-MACA/vLLM-metax/pull/408) | Decode **2.61×**（最高 **3.29×**）；KDA Decode **1.66×** | 修复 `fused_kda_gate` Wave64 崩溃与 5 核 `int64` 溢出 |

---

## 30 秒评委一键复现指南（零 GPU 也可完整验证防作弊与看板）

```bash
git clone https://github.com/zabr1314/openkda-multi-backend.git
cd openkda-multi-backend
pip install -e ".[dev]"

# 1. 运行全量 43 项零 GPU 单测（4 厂商后端、AST 反作弊、子进程隔离、loopback LLM 演进、rocprofv3 解析、SGLang 懒加载集成、HTML 安全渲染）
pytest -v

# 2. 零 GPU 验证 ROCm/aiter#10266 5 组边界体制三方精度断言（9/9 PASS）
python3 examples/verify_aiter_10266_adiag.py --cpu-dry-run --out-json /tmp/aiter_10266_cpu.json

# 3. 解析真实 AMD MI308X 的 rocprofv3 硬件计数器并输出瓶颈诊断与调优指令
openkda profile --input evidence/amd_gfx942_rocprof_summary.json --backend cpu

# 4. 一键渲染多架构离线可交互 HTML 评委看板（合并 AMD MI308X + 沐曦 C550 + rocprofv3）
openkda report \
  --ledger evidence/amd_gfx942_suite_ledger.jsonl \
  --ledger evidence/metax_c550_ledger.jsonl \
  --rocprof evidence/amd_gfx942_rocprof_summary.json \
  --format html \
  --out evidence/openkda_dashboard.html

# 5. 在 AMD ROCm 机器（MI300X / MI308X / Strix Halo / R9700 / W7900D）上实跑 KDA 三算子套件或 Wave 2 端到端基准
PYTHONPATH=src python3 examples/run_amd_mi300x_suite.py \
  --fla-repo /path/to/flash-linear-attention \
  --out-dir evidence/amd_suite
bash scripts/mi308x_wave2_baton2.sh
```

---

## 路线图与联系信息

- [x] 彻底移除 `pynvml`，构建 AMD ROCm / MetaX MACA / Ascend NPU / NVIDIA CUDA 四厂商后端协议
- [x] 构建红队对抗加固的 Stage 0 AST 门禁 + 子进程隔离裁判 + 配对 ABBA 10% 漂移钳位 + `flock` SHA-256 账本
- [x] 构建 `rocprofv3` 硬件计数器瓶颈诊断器、SGLang/KDA 三算子真实上游套件、零侵入懒加载 SGLang/FLA 热插拔与离线 HTML 看板（43/43 CI 全绿）
- [x] 在真实 **AMD Instinct MI308X (`gfx942`)**、**沐曦 C550 (64 GB)** 与 **NVIDIA A10** 上完成多芯实卡闭环
- [ ] 待 MI308X Wave 2 实卡接棒及赛事官方配发 **AMD Strix Halo (`gfx1151`)**、**Radeon AI PRO R9700 (`gfx1201`)** / **W7900D** 后，回填实卡端到端 SGLang 推理数据与多代自动演进轨迹

- **作者 / 联系**：Yulin Hong（`zabr1314`）· `yulin@yuyuanaigc.com`
- **国内免梯镜像（GitCode）**：[gcw_jEmkCup3/openkda-multi-backend](https://gitcode.com/gcw_jEmkCup3/openkda-multi-backend)
- **License**：Apache-2.0
