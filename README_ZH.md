<div align="center">

<p>
  <img src="asserts/SkillEarth.png" alt="SkillEarth logo" width="420">
</p>

<p>
  <img src="asserts/title_gradient.svg" alt="Teaching General-Purpose Agents to Act on Earth via Skill Evolution" width="100%">
</p>

<p>
  <img src="asserts/tagline_gradient.svg" alt="A Self-evolving skill framework for Tool-Driven Geospatial Intelligence" width="76%">
</p>

<p>
  <b>通过技能进化，教会通用智能体在地球上行动</b><br>
  <span style="color: gray; font-size: 16px;">面向工具驱动地理空间智能的自进化技能框架</span>
</p>

<p>
  <b>Haojun Tang</b><sup>1,2</sup> &nbsp;·&nbsp;
  <b>Wenda Zhao</b><sup>2,✉</sup> &nbsp;·&nbsp;
  <b>Xiang Zhou</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Qiwei Lin</b><sup>3</sup> &nbsp;·&nbsp;
  <b>Lida Huang</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Yan Wang</b><sup>1,✉</sup>
</p>

<p>
  <sup>1</sup> 清华大学智能产业研究院（AIR）<br>
  <sup>2</sup> 大连理工大学<br>
  <sup>3</sup> 北京无线电测量研究所
</p>

<p>
  <a href="https://xinr-tang.github.io/SkillEarth-homepage/"><img src="https://img.shields.io/badge/Homepage-SkillEarth-2ea44f" alt="Homepage"></a>
  <a href="https://arxiv.org/abs/2611.15481"><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B" alt="arXiv"></a>
  <a href="https://huggingface.co/XinRan-Tang/skillbank-oea"><img src="https://img.shields.io/badge/HuggingFace-skillbank--oea-F9D371" alt="OpenEarth-Bench SkillBank"></a>
  <a href="https://huggingface.co/XinRan-Tang/skillbank-eb"><img src="https://img.shields.io/badge/HuggingFace-skillbank--eb-F9D371" alt="Earth-Bench SkillBank"></a>
</p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</p>

<sub>✉ 通讯作者</sub>

</div>


<p align="center">
  <img src="asserts/Teaser.png" alt="SkillEarth teaser" width="100%">
</p>

<p align="justify" style="margin-top: -10px;">
<span style="color: gray; font-size: 14px;"><b>图 1.</b> SkillEarth 概览。（a）技能引导执行的示例，展示提取出的技能如何引导多步工具执行。（b）在 <a href="https://github.com/mbzuai-oryx/OpenEarthAgent" style="color: #00A9E8;">OpenEarth-Bench</a>（端到端模式）与 <a href="https://github.com/opendatalab/Earth-Agent" style="color: #00A9E8;">Earth-Bench</a>（IF 模式）上，与已有遥感智能体的定量对比。</span>
</p>

## 📖 &nbsp; 概述

<div align="justify">

近期的遥感（Remote Sensing，RS）智能体依靠多步工具调用完成真实任务，任务流程往往很复杂。但这类智能体通常依赖预定义的专业知识，或者依赖模型参数更新。一旦出现新工具、新任务或新的执行模式，就要更新专家知识，或者重新训练模型。因此，它们在动态的地球环境中难以持续适应。

本文的目标是让通用智能体掌握遥感工具调用知识。这些知识直接从演示轨迹中自动提取，既不需要专家介入，也不需要更新参数。为此，我们提出 <span style="color: #00A9E8;"><b>SkillEarth</b></span>：一种自进化的技能提取方法。它把遥感工具调用知识外化为技能文件，这些文件可复用、可检索、可进化，并通过<span style="color: #00A9E8;"><b>基于观测证据的进化</b></span>（observation-grounded evolution）不断打磨。

已有的自动技能提取方法多依靠结果反思，对技能做整体修正。SkillEarth 与之不同：它把技能进化锚定在真实的工具链执行上，并把<span style="color: #00A9E8;"><b>双评审反馈与观测证据路由图</b></span>（grounded observation routing，GOR）结合起来，对技能组件做精准修正。

由此得到的技能<span style="color: #00A9E8;"><b>可泛化、可靠、可迁移</b></span>：在 3 个前沿大模型与 4 个开源大模型上，都能提升遥感工具调用的整体表现；技能由真实工具执行的反馈打磨而成；跨模型复用时不需要重新训练。在 OpenEarth-Bench 与 Earth-Bench 上的实验表明，SkillEarth 在工具选择、参数正确性、执行顺序一致性与任务完成率上，都优于已有的遥感智能体和技能提取方法。

</div>

## 📢 &nbsp; 最新动态

- **2026-11-17** — 我们的工作被 [遥感与深度学习](https://mp.weixin.qq.com/s/TQ4Q0vXDDWGv3DupWQ28fA?poc_token=HBE7GmujfNSUualK6ulzSZ8CEbMpF6ft2MP1PvWZ) 报道。📰 🎉🎉🎉
- **2026-11-15** — 技能提取框架即将发布。🔥
- **2026-11-15** — 推理与评测脚本已上线，可用于复现我们的结果。🚀
- **2026-11-14** — 我们发布了技能库：[skillbank-oea](https://huggingface.co/XinRan-Tang/skillbank-oea) 与 [skillbank-eb](https://huggingface.co/XinRan-Tang/skillbank-eb)。🎉
- **2026-11-13** — 我们的工作被 [AI热报](https://aitop.news/item/58356?utm_source=chatgpt.com) 报道。📰 🎉🎉🎉
- **2026-11-11** — 我们的论文 [SkillEarth: Teaching General-Purpose Agents to Act on Earth via Skill Evolution](https://arxiv.org/abs/2611.15481) 已公开。🔥🔥🔥

## 📦 &nbsp; 已发布的技能库

下载我们发布的技能库，可以直接使用，也可以在此基础上继续开发。

<div align="center">
<table align="center">
  <thead>
    <tr>
      <th align="center">技能库</th>
      <th align="center">基准</th>
      <th align="left">骨干模型</th>
      <th align="center">链接</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><strong>skillbank-oea</strong></td>
      <td align="center">OpenEarth-Bench</td>
      <td align="left">
        <img src="https://unpkg.com/@lobehub/icons-static-svg@latest/icons/openai.svg" height="16" alt="OpenAI"> <a href="https://developers.openai.com/api/docs/models/gpt-5.6-terra">GPT-5.6-Terra</a><br>
        <img src="https://unpkg.com/@lobehub/icons-static-svg@latest/icons/bytedance-color.svg" height="16" alt="ByteDance"> <a href="https://lf3-static.bytednsdoc.com/obj/eden-cn/lapzild-tss/ljhwZthlaukjlkulzlp/seed2/0214/Seed2.0%20Model%20Card.pdf">Doubao-Seed-2.0-Mini</a><br>
        <img src="https://unpkg.com/@lobehub/icons-static-svg@latest/icons/deepseek-color.svg" height="16" alt="DeepSeek"> <a href="https://fe-static.deepseek.com/chat/transparency/deepseek-V4-model-card-EN.pdf">DeepSeek-V4-Flash</a><br>
        <img src="https://unpkg.com/@lobehub/icons-static-svg@latest/icons/deepseek-color.svg" height="16" alt="DeepSeek"> <a href="https://huggingface.co/deepseek-ai/DeepSeek-R1">DeepSeek-R1</a><br>
        <img src="https://cdn.simpleicons.org/qwen/6950EF" height="16" alt="Qwen"> <a href="https://huggingface.co/Qwen/Qwen2.5-7B-Instruct">Qwen2.5-7B-Instruct</a><br>
        <img src="https://cdn.simpleicons.org/qwen/6950EF" height="16" alt="Qwen"> <a href="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507">Qwen3-4B-Instruct</a><br>
        <img src="https://unpkg.com/@lobehub/icons-static-svg@latest/icons/mistral-color.svg" height="16" alt="Mistral AI"> <a href="https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3">Mistral-v0.3-Instruct</a>
      </td>
      <td align="center"><a href="https://huggingface.co/XinRan-Tang/skillbank-oea">🤗 Hugging Face</a></td>
    </tr>
    <tr>
      <td align="center"><strong>skillbank-eb</strong></td>
      <td align="center">Earth-Bench</td>
      <td align="left">
        <img src="https://cdn.simpleicons.org/qwen/6950EF" height="16" alt="Qwen"> <a href="https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507">Qwen3-4B-Instruct</a>
      </td>
      <td align="center"><a href="https://huggingface.co/XinRan-Tang/skillbank-eb">🤗 Hugging Face</a></td>
    </tr>
  </tbody>
</table>
</div>

推理时，智能体默认按余弦相似度检索最相关的前 1 个技能。你也可以把这些技能接入自己的执行框架，例如 `Codex` 或 `Claude Code`。

> [!IMPORTANT]
> 技能库中展示的工具名称与 OpenEarth-Bench 和 Earth-Bench 发布的工具名称保持一致。请提前配置好相应的工具环境。

## 🧠 &nbsp; 方法

<p align="center">
  <img src="asserts/framework.png" alt="SkillEarth framework" width="100%">
</p>

<p align="justify" style="margin-top: -10px;">
<span style="color: gray; font-size: 14px;"><b>图 2.</b> SkillEarth 总览。（a）提取器（Extractor）用大模型推断出的组件覆盖模板，构造按组件组织的技能。（b）进化器（Evolver）利用双评审反馈与 GOR 图，验证并改进技能。（c）决策器（Decider）决定把技能合并、丢弃，还是加入技能库。（d）应用阶段，执行器（Executor）使用检索到的技能生成最终答案。</span>
</p>

与已有的技能提取方法不同，SkillEarth 把每个技能表示为 6 个可独立编辑的组件，即 `s = (n, d, w, p, r, ℓ)`：

<div align="center">
  <table>
    <thead>
      <tr>
        <th>组件</th>
        <th>含义</th>
        <th align="center">是否可编辑</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>n</code></td><td>技能名称</td><td align="center">✓</td></tr>
      <tr><td><code>d</code></td><td>技能描述</td><td align="center">✓</td></tr>
      <tr><td><code>w</code></td><td>何时使用（激活条件）</td><td align="center">✓</td></tr>
      <tr><td><code>p</code></td><td>执行计划</td><td align="center">✓</td></tr>
      <tr><td><code>r</code></td><td>观测证据路由（输出 → 参数绑定）</td><td align="center">✓</td></tr>
      <tr><td><code>ℓ</code></td><td>所需工具及其参数结构（schema）</td><td align="center">✗（由轨迹固定）</td></tr>
    </tbody>
  </table>
</div>


<p align="justify">
每个组件都是一个独立的 Python 对象，只在最终渲染时才写入 <code>SKILL.md</code>。技能进化分三个阶段：

1. <span style="color: #00A9E8;"><b>按组件的技能提取。</b></span> 每个组件都从演示轨迹中独立提取，得到可控的结构，为后续进化提供支持。
2. <span style="color: #00A9E8;"><b>基于观测证据的技能进化。</b></span> 真实的工具执行、双评审反馈与 GOR 图共同定位失败点，并指导有针对性的技能修订。
3. <span style="color: #00A9E8;"><b>技能决策。</b></span> 系统判断进化后的技能应当加入技能库、与已有技能合并，还是丢弃。

最终得到的技能库与骨干模型无关，可以跨大模型复用。已发布的技能库有两个：面向 OpenEarth-Bench 的 `skillbank-oea`，以及面向 Earth-Bench 的 `skillbank-eb`。
</p>


## ✨ &nbsp; 核心特性

### 1. 泛化能力

技能引导在 <span style="color: #00A9E8;"><b>3 个前沿模型</b></span>（GPT-5.6-Terra、Doubao-Seed-2.0-Mini 和 DeepSeek-V4-Flash）与 <span style="color: #00A9E8;"><b>4 个开源模型</b></span>（Mistral-v0.3-Instruct、DeepSeek-R1、Qwen2.5-7B-Instruct 和 Qwen3-4B-Instruct）上，都提升了遥感任务表现。论文给出了完整的指标明细。

<p align="center">
  <img src="asserts/e2e_bar.png" alt="End-to-end results with and without skill guidance" width="100%">
</p>

<p align="justify" style="margin-top: -10px;">
  <span style="color: gray; font-size: 14px;"><b>图 3.</b> 不同大模型（3 个前沿模型与 4 个开源模型）在 OpenEarth-Bench 上的端到端任务执行结果，对比是否使用技能引导。</span>
</p>


### 2. 跨模型迁移

提取出的技能可以在不同模型家族之间双向迁移，在 OpenEarth-Bench 上同时提升前沿模型与开源模型的表现。完整的分步与端到端迁移结果见下。**加粗**表示该评测模型下的最优结果，“—”表示不使用技能引导的基线。表中指标缩写沿用论文与原版 README 的写法。

<details>
<summary><b>🔹 前沿 → 开源：Qwen3-4B-Instruct</b></summary>

#### 分步技能迁移

| 技能来源 | Inst. ↑ | Tool. ↑ | ArgN. ↑ | ArgV. ↑ | Summ. ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| —（不使用技能） | 98.47 | 87.70 | 84.33 | 33.67 | 92.55 |
| Doubao-Seed-2.0-Mini | 98.66 | **91.31** | **86.97** | **37.12** | **94.46** |
| DeepSeek-V4-Flash | 98.47 | 90.26 | 86.94 | 37.07 | 93.22 |
| GPT-5.6-Terra | **98.80** | 90.53 | 86.82 | 36.20 | 93.04 |

#### 端到端技能迁移

| 技能来源 | Per. ↑ | Op. ↑ | Logic. ↑ | GIS. ↑ | AnyOr. ↑ | SameO. ↑ | Uni. ↑ | Ans. ↑ | Gen. ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| —（不使用技能） | 13.31 | 12.54 | 11.80 | 76.42 | 15.23 | 14.63 | 18.48 | 16.94 | 7.59 |
| Doubao-Seed-2.0-Mini | **33.14** | **33.58** | **23.82** | **80.23** | **23.95** | **23.78** | **27.20** | **21.26** | **23.45** |
| DeepSeek-V4-Flash | 23.98 | 25.58 | 20.09 | 77.53 | 22.07 | 21.73 | 24.12 | 18.92 | 18.62 |
| GPT-5.6-Terra | 29.26 | 31.69 | 18.48 | 76.21 | 20.62 | 20.36 | 22.93 | 17.32 | 22.76 |

</details>

<details>
<summary><b>🔹 开源 → 前沿：DeepSeek-V4-Flash</b></summary>

#### 分步技能迁移

| 技能来源 | Inst. ↑ | Tool. ↑ | ArgN. ↑ | ArgV. ↑ | Summ. ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| —（不使用技能） | 99.78 | 84.92 | 78.90 | 40.32 | 96.64 |
| Qwen3-4B-Instruct | 99.92 | 89.08 | 81.59 | **43.41** | 96.70 |
| Qwen2.5-7B-Instruct | **99.98** | **89.77** | **82.15** | 43.24 | **96.79** |

#### 端到端技能迁移

| 技能来源 | Per. ↑ | Op. ↑ | Logic. ↑ | GIS. ↑ | AnyOr. ↑ | SameO. ↑ | Uni. ↑ | Ans. ↑ | Gen. ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| —（不使用技能） | 26.05 | **38.51** | 13.11 | 82.27 | 50.90 | 50.21 | 56.54 | 53.41 | 55.86 |
| Qwen3-4B-Instruct | **40.84** | 37.60 | 31.91 | 81.79 | **57.74** | **57.31** | **62.70** | **60.22** | **62.07** |
| Qwen2.5-7B-Instruct | 40.67 | 35.96 | **36.18** | **82.65** | 56.72 | 56.29 | 61.93 | 60.13 | 61.38 |

</details>

## 🚀 &nbsp; 快速上手

### 🛠️ &nbsp; 1. 环境准备

SkillEarth 需要为规划模型准备一个环境，并为 OpenEarth-Bench 与 Earth-Bench 分别准备工具调用环境。若要在本地部署大模型，请安装 **vLLM**；若使用第三方大模型 API，可跳过这一步。

#### 1.1 大模型环境（vLLM）

```bash
export PROJECT_ROOT=SkillEarth
cd "$PROJECT_ROOT"

conda create -n vllm python=3.10 -y
conda activate vllm
python -m pip install --upgrade pip
pip install -r requirements/vllm.txt
```

#### 1.2 OpenEarth-Bench 工具调用环境

OpenEarth-Bench 需要 3 个独立的 conda 环境：

- **`tool-server-e1`**：控制器与核心工作进程。
- **`tool-server-e2`**：变化检测。
- **`tool-server-e3`**：目标检测。

安装脚本位于 [`requirements/oea/`](requirements/oea/)。

<details>
<summary><b>tool-server-e1（主服务与核心工作进程）</b></summary>

```bash
conda create -n tool-server-e1 python=3.10 -y
conda activate tool-server-e1
python -m pip install --upgrade pip
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
conda install -c conda-forge qgis -y
pip install -r requirements/oea/tool-server-e1.txt
```
</details>

<details>
<summary><b>tool-server-e2（变化检测）</b></summary>

```bash
conda create -n tool-server-e2 python=3.10 -y
conda activate tool-server-e2
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
  --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements/oea/tool-server-e2.txt
```
</details>

<details>
<summary><b>tool-server-e3（目标检测）</b></summary>

```bash
conda create -n tool-server-e3 python=3.10 -y
conda activate tool-server-e3
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
pip install --extra-index-url https://miropsota.github.io/torch_packages_builder \
  mmcv==2.2.0+pt2.5.1cu121
pip install -r requirements/oea/tool-server-e3.txt
```
</details>

接着，把 `tool_server/oea/tool_workers/scripts/launch_scripts/config/skillearth.yaml` 中的 `conda_env` 取值改为上面的环境名：

```yaml
ChangeDetection: tool-server-e2
ObjectDetection: tool-server-e3
```

最后，下载所需的预训练权重（GroundingDINO、Qwen3-VL-8B、SAM 2.1、TEOChat、LAE-DINO 和 EasyOCR），并按照 [OpenEarth-Bench 模型说明](models/oea/oea.md) 配置 Google Earth Engine 密钥。

#### 1.3 Earth-Bench 工具调用环境

创建一个专用环境，并安装 Earth-Bench 的依赖。

```bash
conda create -n tool-server-eb python=3.10 -y
conda activate tool-server-eb
conda install -c conda-forge gdal=3.4.1 -y
pip install -r requirements/eb/requirements.txt
```

运行 Earth-Bench 之前，请按照 [Earth-Bench 模型说明](models/eb/eb.md) 下载所需的预训练权重。

### 🗂️ &nbsp; 2. 基准数据集下载

#### 2.1 OpenEarth-Bench

请按照 [OpenEarth-Bench 数据集说明](datasets/oea/README.md) 完成全部准备工作。`data/` 目录存放官方的 [OpenEarthAgent 数据集](https://huggingface.co/datasets/MBZUAI/OpenEarthAgent)，其中包含轨迹所需的图像。

为了可复现地构建技能库，我们额外提供了一份准备好的训练子集，包含 `train_split.json` 与 `train_gpkgs/`。`train_split.json` 固定了用于技能提取的 1,050 条演示轨迹，`train_gpkgs/` 提供这些轨迹对应的 GeoPackage 工具缓存。

> 请从[训练子集](https://drive.google.com/file/d/1CXuwvm4PzLpgowDqKayp9d0jNcqzvnwR/view?usp=sharing)下载，并解压到 `datasets/oea/` 下。官方原始数据集必须按数据集说明放在 `datasets/oea/data/` 下。

#### 2.2 Earth-Bench

请按照 [Earth-Bench 数据集说明](datasets/eb/README.md) 下载官方场景数据，并放在 `datasets/eb/Earth-Bench/benchmark/data/` 下。该说明还给出了 `question.json` 与 `extracted_tool_calls_GT.json` 的存放位置。

### 🧪 &nbsp; 3. 运行推理

至此，准备工作全部完成，你可以把已发布的技能库应用到遥感任务上。先选定一个基准，然后在不同终端分别启动规划模型服务与对应的工具服务，再运行推理。

> 💡 **运行前先完成配置。** 把相关脚本中的 `Path/to/SkillEarth` 替换为本地的仓库路径。使用本地大模型时，配置模型权重路径与 `CUDA_VISIBLE_DEVICES`；使用第三方大模型 API 时，改为配置服务端点与 API 密钥。

#### 3.1 启动规划大模型

以本地 Qwen 模型为例，先修改 [`scripts/model/start_qwen_vllm.sh`](scripts/model/start_qwen_vllm.sh) 中的模型路径与 GPU 设置，然后启动 vLLM 服务：

```bash
conda activate vllm
cd /path/to/SkillEarth
bash scripts/model/start_qwen_vllm.sh
```

仓库也提供了 [DeepSeek-R1](scripts/model/start_deepseek_r1_vllm.sh) 与 [Mistral](scripts/model/srart_mistral_vllm.sh) 的启动脚本。若使用第三方大模型 API，请跳过这一步，并在选定的推理或评测脚本中配置 API 端点、模型标识与 API 密钥。

#### 3.2 启动工具服务

打开第二个终端，激活对应的工具环境。推理或评测期间，模型服务与工具服务都要保持运行。

<details>
<summary><b>🛰️ OpenEarth-Bench</b></summary>

```bash
conda activate tool-server-e1
cd /path/to/SkillEarth
bash scripts/tools/run_tools_oea.sh
```

控制器监听 `http://127.0.0.1:20001`。请在 [`tool_server/oea/tool_workers/logs/server_log/`](tool_server/oea/tool_workers/logs/server_log/) 中确认所有工作进程都已就绪。
</details>

<details>
<summary><b>🌍 Earth-Bench</b></summary>

启动前，请先在 [`scripts/tools/run_tools_eb.sh`](scripts/tools/run_tools_eb.sh) 顶部更新 conda 环境路径、GPU 编号、模型位置以及所需的 API 密钥。

```bash
cd /path/to/SkillEarth
bash scripts/tools/run_tools_eb.sh
```

在 [`tool_server/eb/logs/run_tools_eb.log`](tool_server/eb/logs/run_tools_eb.log) 中查看服务是否就绪。
</details>

#### 3.3 运行示例任务

示例脚本会从已下载的技能库中检索最相关的技能，并用它引导多步工具调用。执行前，请在所选脚本顶部修改查询语句、图像路径、模型端点与技能库路径。

```bash
cd /path/to/SkillEarth

# 🛰️ OpenEarth-Bench 示例
bash scripts/inference/inference_oea.sh

# 🌍 Earth-Bench 示例
bash scripts/inference/inference_eb.sh
```

每个脚本都会把智能体的执行轨迹写入其配置的输出目录。工具输出分别位于 [`tool_server/oea/tool_workers/tools_output/`](tool_server/oea/tool_workers/tools_output/) 与 [`tool_server/eb/tool_outputs/`](tool_server/eb/tool_outputs/)。

### 📊 &nbsp; 4. 评测

两个基准都提供了评测脚本，你可以用自己的模型端点，或者用受支持的第三方模型复现文中指标。运行期间，选定的模型服务与对应的工具服务都要保持在线。

> 📁 **已报告的结果：** SkillEarth 的完整评测结果见 [`evaluation_results/`](evaluation_results/)。

> ✅ **评测前：** 请在相应评测脚本顶部设置仓库根目录、模型名称、技能库路径、端点或 API 密钥，以及 GPU 配置。

#### 4.1 OpenEarth-Bench

开源权重模型通过 vLLM 提供服务时，使用本地脚本；前沿模型使用云端脚本。

```bash
cd /path/to/SkillEarth

# 🖥️ 本地模型：分步评测与端到端评测
bash scripts/eval/oea/local_eval_step.sh
bash scripts/eval/oea/local_eval_e2e.sh

# ☁️ 云端模型：分步评测与端到端评测
bash scripts/eval/oea/cloud_eval_step.sh
bash scripts/eval/oea/cloud_eval_e2e.sh
```

#### 4.2 Earth-Bench

Earth-Bench 的评测分四步：生成智能体轨迹、解析轨迹、计算分步指标、计算端到端指标。

```bash
cd /path/to/SkillEarth

# 1. 生成智能体轨迹
bash scripts/eval/eb/trajectory.sh

# 2. 解析轨迹，为指标计算做准备
bash scripts/eval/eb/process.sh

# 3. 计算分步指标
bash scripts/eval/eb/local_eval_step.sh

# 4. 计算端到端指标
bash scripts/eval/eb/local_eval_e2e.sh
```

## 📚 &nbsp; 引用

如果 SkillEarth 对你的研究有帮助，请引用：

```bibtex
@misc{tang2026skillearthteachinggeneralpurposeagents,
      title={SkillEarth: Teaching General-Purpose Agents to Act on Earth via Skill Evolution}, 
      author={Haojun Tang and Wenda Zhao and Xiang Zhou and Qiwei Lin and Lida Huang and Yan Wang},
      year={2026},
      eprint={2611.15481},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.15481}, 
}
```

## 🙏 &nbsp; 致谢

我们衷心感谢 [OpenEarthAgent](https://github.com/mbzuai-oryx/OpenEarthAgent) 与 [Earth-Agent](https://github.com/opendatalab/Earth-Agent) 的作者和维护者。他们的开创性工作，以及开放的代码库、基准、数据集与评测资源，支撑了本研究。SkillEarth 建立在 OpenEarth-Bench 与 Earth-Bench 的评测生态之上。
