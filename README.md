# 二维人体骨骼识别与视频动作评分系统

这是一套在 Windows 本机运行的太极拳辅助训练系统。它把**查资料、对照示范、定位偏差、复练比较**连在一起。比如，先问“云手怎么移重心”，打开课件核对图解，再上传自己的录像，在报告里找到手脚配合差异最大的几秒。第二次练习可以沿用同一版示范，比较同一阶段的变化。

- **多模态问答**使用检索增强生成（RAG）。系统先从本地课件、文献、图片和视频中找依据，再组织回答。点开来源可以核对页码、原文、配图或视频时点。
- **动作评分**从单目视频提取二维人体关键点，在时间上对齐练习和示范，计算可测部位与阶段的匹配分。它还支持实时跟练、通用动作对比和侧面深蹲计次。
- **结果的含义**取决于选用的示范和可见关节。单张照片只能测可见角度，短片可以得到局部反馈，整套分要求各阶段有充分证据。识别置信度、匹配分和教练评价应分开解读。

| 阅读目的 | 直接跳转 |
| --- | --- |
| 第一次使用 | [现有环境启动](#在当前工作区运行) · [新机器安装](#安装与后端选择) · [检查服务与示例](#检查服务与示例) |
| 查资料和练动作 | [资料目录](#检索资料目录) · [多模态问答](#太极多模态问答) · [太极评分与跟练](#太极拳综合评分与实时跟练) · [侧面深蹲](#侧面深蹲兼容接口) |
| 阅读和修改项目 | **[逐文件说明](#逐文件说明)** · [按功能读代码](#按功能读代码) · [测试文件](#测试文件) · [素材与标注](#素材与标注) · [运行数据](#运行数据) |
| 对接或验证 | [视频与评分](#视频与评分) · [REST 接入](#rest-接入) · [配置与缓存](#配置缓存和运行边界) · [验收记录](VALIDATION.md) |

## 项目概览

| 想解决的问题 | 从哪里开始 | 可以看到什么 |
| --- | --- | --- |
| 云手前后是哪两式？ | [离线知识图谱](outputs/taichi-knowledge-graph.html) 或多模态问答 | 两次单鞭各自的式序、课件页和示范图 |
| 这张照片里的姿势像哪一式？ | 在问答中上传照片，询问相似动作 | 画面中可见的姿势、相似示例和相关教学资料 |
| 我练了哪些招式？ | 在评分工作台选择“自动识别太极招式并匹配示范”，或上传练习视频后问“识别招式并标出起止时间” | 练习原片时间、招式、识别置信度和可回看的区间 |
| 我的云手和示范差在哪？ | 在工作台自动匹配或指定示范，在问答中也可以请求评价 | 可比较的动作阶段、关节差异和对应的原片时间 |
| 再练一次有进步吗？ | 在报告中进入跟练，选择“再练这一式”并上传新录像 | 同一参考位置和部位的持续偏差，或两次都能测到的阶段分 |

### 系统架构

`python app.py` 启动两个本地服务。评分工作台负责管理示范、测量动作和生成报告。多模态问答负责理解问题、查找教学资料，也能通过本机 REST 接口读取评分结果。数值分数由评分算法计算，语言模型根据报告和检索证据解释结果。

```mermaid
flowchart TB
    U["练习者"] --> W["评分工作台 · 7860"]
    U --> C["多模态问答 · 7861"]
    W --> S["动作评分服务"]
    C --> A["LangGraph 任务路由"]
    A -->|请求测量或评分| S
    A -->|查询教学资料| K["课件图谱、文献与示范媒体"]
    V["版本化参考模板"] --> S
    S --> R["测量结果与评分报告"]
    R --> P["偏差时间轴与对照回放"]
    R -->|解释练习结果| Q["问答与跟练反馈"]
    K -->|提供教学依据| Q
```

同一段视频放到不同位置，会参与不同的处理。以下路径使用默认配置。

| 想做什么 | 从哪里添加 | 系统如何使用 | 保存位置 |
| --- | --- | --- | --- |
| 让问答能检索这段示范 | 资料库的“加入资料库”，或直接放进 `data/video/` | 抽帧、建索引，作为问答来源 | `data/uploads/` 或放入时的原路径 |
| 围绕自己的录像提问 | 聊天输入框的“＋” | 作为本轮和后续追问的附件，提出评分请求时再提交给评分服务 | `runtime/rag/uploads/` |
| 建立打分依据 | 工作台的“参考模板” | 记录动作、机位、方向和阶段，提取特征并分配版本 | `runtime/sma.sqlite` 和 `runtime/owners/` |
| 生成练习报告 | 工作台的“动作评估”，或在聊天里要求评分 | 自动匹配或指定参考版本，保存任务、原片和报告 | `runtime/owners/<owner>/`，新任务的 `<owner>` 为 `local` |

“公开资料”指这个本机资料库里可供检索的内容。把视频加入资料库不会创建评分模板。聊天中的视频送去评分后，评分工作区还会保存一份原件。删除对话只清除聊天记录和对应的服务端会话记忆，附件文件与评分任务有各自的存储位置。

### 按功能读代码

从 [app.py](app.py) 的 `main()` 开始。无参数时，`serve_all()` 检查工作区和端口，为缺少的服务选择解释器，分别运行 `python -m sma serve` 和 `python -m sma.rag serve`。两个服务各有 FastAPI 应用，聊天通过 HTTP 获取评分。下面的顺序适合跟着一次请求阅读源码。

| 要追踪的操作 | 从入口到结果 |
| --- | --- |
| 问“云手前后分别是哪一式” | [聊天页面](sma/rag/web/studio.js) → [问答接口](sma/rag/api.py) → [任务路由](sma/rag/agent.py) → [资料检索](sma/rag/library.py) → [课件图谱](sma/rag/course_graph.py)。图谱区分第九式和第十一式的两次单鞭，返回各自的课件页。 |
| 上传照片问“像哪一式” | [附件处理](sma/rag/attachment.py) 比较[图像向量](sma/rag/media_vectors.py)和[可见肢段](sma/rag/pose_match.py)，[视觉模型](sma/rag/qwen.py)核对候选画面，[回答生成](sma/rag/knowledge_answer.py)将教学说明与来源对应起来。 |
| 上传视频并自动识别 | [工作台](sma/frontend/studio.js) 或 [聊天评分客户端](sma/rag/scoring.py) → [评分接口](sma/api.py) → [任务队列](sma/services/jobs.py) → [筛选参考](sma/services/reference_match.py) → [识别时序](sma/algorithms/recognition.py)。选定示范版本后，[处理流水线](sma/services/pipeline.py)调用[太极评分](sma/algorithms/taichi.py)。 |
| 追查“这一帧为什么扣分” | 从报告里的阶段、偏差区间和原片时间出发，查看[招式要点](sma/algorithms/taichi_forms.py)、[分项和事件](sma/algorithms/scoring.py)及[对照帧生成](sma/services/frame_review.py)。[复练逻辑](sma/practice.py)负责再次定位同一阶段。 |
| 修改页面或增加测试 | 评分工作台在 [sma/frontend/](sma/frontend/)，聊天和资料库在 [sma/rag/web/](sma/rag/web/)。两处各有一个 `studio.js`。可按[测试文件](#测试文件)找到对应的回归用例。 |

## 在当前工作区运行

**从 GitHub 首次克隆**时，仓库包含代码、课件、配图、标注、测试、示例和演示成品。虚拟环境、模型权重、个人练习、历史会话、大型文献库和独立视频库保存在本地。只用课件问答时可以直接使用仓库中的 PPTX 与配图。要启用文献检索，请将兼容的数据库放到 `data/bge-m3.sqlite3`。要检索自己的视频，请创建 `data/video/` 并放入素材。补充资料后运行 `python app.py rag index`。首次评分还需要在工作台导入示范。

在已准备好依赖的项目根目录运行以下命令，同时启动评分工作台、评分 API 和多模态问答。新机器先准备[评分环境与姿态后端](#安装与后端选择)和[问答环境](#准备问答环境)。只用其中一项时，可以单独启动对应服务。

```powershell
python app.py
```

打开[多模态问答](http://127.0.0.1:7861/)可以上传图片或视频，查询课件和已接入的文献库。打开[评分工作台](http://127.0.0.1:7860/ui/)可以评估练习或管理参考模板。首次评分时，可在“参考模板”导入一段经教练确认的视频。检测到能连成骨架的关节后，版本可进入 `ready` 状态。若自动匹配仍找不到它，检查参考的 `quality.scoring_reason`、拍摄方向及模型版本。审核者还可以另行确认发布。

在已激活的 `machine_learning` 环境中可以直接运行。入口会分别选择评分和问答所需的 Python 环境。重复运行会复用同一工作区的服务。终端会显示启动和模型预热进度，按 `Ctrl+C` 可停止本次命令启动的服务。之前单独启动的服务由其原终端管理。

1. 在“动作评估”选择自动识别，或手动指定可用的参考版本。点击“上传练习视频”。指定参考时填写练习视频的实际动作、视角、左右方向和来源。起止时间的界面单位为秒。
2. 在“任务记录”查看进度、取消或重试。点击“查看报告”即可回放本次练习视频、查看分项评分并下载 JSON。点击偏差区间会跳到练习视频中对应的画面。
3. 在“参考模板”点击“查看视频”可回看指定版本的示范。使用“新建版本”更新参考，或“停用”停止接受新评估。“删除”会清理该任务的原件和报告。最后一个引用相同缓存的任务删除后，系统清理共享缓存。

工作台优先播放 H.264/MP4。浏览器缺少 H.264 解码器时，服务会在本机生成并缓存 WebM 回放副本。新建评分工作区的参考库初始为空。通用骨架分使用设计书的候选权重，上肢、下肢、躯干、轨迹及连贯性依次占 25%、25%、15%、25%、10%。太极综合分还会结合[阶段匹配分](#参考设置与评分依据)。

```powershell
python app.py doctor        # 检查 FFmpeg、FFprobe，执行数值回归及所选模型的真实推理
python app.py test          # 在各自的环境中运行评分和问答测试
python app.py benchmark     # 已执行任务的阶段耗时、吞吐及内存采样
python app.py serve         # 单独启动评分工作台
python app.py serve --port 7870  # 指定评分端口
python app.py --api-only    # 仅启动 REST 服务和接口文档
python app.py rag           # 单独启动问答和资料库
python app.py rag index     # 同步资料后退出
```

`python app.py` 只有在**无参数**时才同时启动两个服务。`.\start.ps1` 默认转发到 `serve`。如果分开启动并更换了端口，在问答进程中用 `SMA_SCORE_URL` 指定评分根地址，在评分进程中用 `SMA_RAG_URL` 指定聊天页面地址。

### 检查服务与示例

在另一个 PowerShell 窗口检查已启动的服务。只启动了其中一项时，执行对应的命令即可。

```powershell
Invoke-RestMethod http://127.0.0.1:7860/api/v1/status | Select-Object provider, skeleton_joints, config
Invoke-RestMethod http://127.0.0.1:7861/api/rag/status | ConvertTo-Json -Depth 5
```

- 评分返回使用中的姿态后端、关节数和配置编号。可以打开[评分接口文档](http://127.0.0.1:7860/docs)查看可调用的接口。
- 问答返回 `library`、`vectors`、`retrieval` 和 `captions` 等信息。用自带课件提问“云手前后分别是什么动作？”，可核对返回的第 22、27 页。若缺资料，先看 `index.skipped` 和[检索资料目录](#检索资料目录)。
- 没有摄像头或自己的录像时，可以直接打开[离线知识图谱](outputs/taichi-knowledge-graph.html)，也可以在装好评分依赖后用下面的命令核对[深蹲样例](#深蹲样例)。它只读取随附的标注和报告。

```powershell
.\.venv\Scripts\python.exe -m sma.squat_evaluation evaluate examples/squat/labels.json examples/squat/reports.json
```

随附的 7 段合成样例中，报告匹配到 4 次完整深蹲（`rep_tp=4`），另有 4 段拒评（`rejected_clips=4`）。这里统计的是动作次数和视频段数。样例没有真人教练打分，`reviewer_score_mae` 为 `null`。

## 检索资料目录

默认从项目根目录的 [data/](data/) 读取公开知识库。放入新图片或视频后，重启问答服务就会自动同步。需要提前建立索引时，可在项目根目录运行 `python app.py rag index`。

```text
data/
├── bge-m3.sqlite3                 可选的本地文献库，含原文段落和已有向量
├── 53b2aee02b57a408.pptx          二十四式教学课件和式序
├── TaiChi/media/                  课件原始配图、动图和拆帧
├── annotations/                   课件素材清单和参考标注
├── images/                        可检索的公开图片
├── video/                         可选的本地视频资料目录
└── uploads/                       从资料库上传的公开文件，首次添加时创建
```

- 问答服务递归扫描资料目录中的 JPG、JPEG、PNG、WebP 和 MP4、MOV、AVI、MKV、WebM、WMV。可以按招式新建子目录，例如 `data/images/云手/`。与课件对应的原图及其拆帧会跳过重复导入。GIF 和声音通过课件的媒体关系读取。
- 默认使用上表的 PPTX。若它不存在，系统会选用 `data/` 顶层唯一的 PPTX。要改用另一份课件，启动时用 `--courseware` 指定路径。
- 文献使用兼容现有导出格式的 `bge-m3.sqlite3`。直接放入 PDF、Word 或纯文本文件不会自动向量化。
- 个人练习通过聊天的练习附件入口上传。练习附件、会话记忆、SQLite 索引和文本 FAISS 缓存保存在 `runtime/rag/`。姿态模型和本地检索权重见[模型文件](#模型文件)，Qwen 由 Ollama 或配置的兼容服务提供。不要把私人练习录像放到公开资料目录。

## 太极多模态问答

`python app.py` 会把问答接到同一次启动的评分工作台。在问答中测量照片或评价练习视频时，会自动调用本机评分 API。只做评分时，安装下方的评分环境并运行 `python app.py serve` 即可。

### 从问题到证据

问“云手前后是哪两式”时，系统沿课件里的相邻式序查找。问“云手怎么转移重心”时，系统可以同时参考课件和文献。上传照片问“像哪一式”时，还要比较画面和姿态。一次提问可以使用多条检索路径。

```mermaid
flowchart TB
    I["问题、对话上下文与可选附件"] --> T{"需要哪类证据？"}
    T -->|式序与招式关联| G["遍历课件知识图谱"]
    T -->|教材与文献| H["FTS5 全文检索 + BGE-M3 向量检索"]
    T -->|图片与视频| M["OpenCLIP 检索与姿态匹配"]
    G -->|明确的相邻式序| D["直接返回招式和课件页"]
    G -->|需要动作细节| B["筛选课件页和文段，按需重排"]
    H --> F["RRF 合并两路排名"]
    F --> B
    M --> V["Qwen-VL 比对候选画面"]
    V -->|需要教学解释| B
    V -->|只找相似画面| X["返回图片或视频时点"]
    B --> Q["Qwen-VL 根据证据撰写回答"]
    Q --> J{"逐段核验依据"}
    J -->|有依据| A["展示回答和资料来源"]
    J -->|依据不足| N["尝试改写，仍无法核实时提示查看原文"]
```

### 准备问答环境

使用默认的本机模型时，先安装 Ollama，再在项目根目录准备问答环境。只运行 `rag index` 或接入已部署的兼容模型服务时，可以跳过 Ollama 安装。视频抽帧需要 PATH 中的 FFmpeg 和 FFprobe。

```powershell
py -3.12 -m venv .venv-rag
.\.venv-rag\Scripts\python.exe -m pip install -r requirements-rag.txt
```

如需单独启动问答，可在项目根目录运行以下命令。

```powershell
python app.py rag
```

问答启动时会连接本机 Ollama，必要时在后台启动 `ollama serve`。聊天服务在接受提问前用空请求预热 Qwen。预热、文字问答、看图和后台图片描述都使用 `keep_alive=-1`，空闲时模型继续驻留，可通过 `ollama ps` 查看。Ollama 在问答退出后继续运行，供下次启动复用。[Ollama 模型预热和驻留说明](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-make-it-unload-immediately)

本地视觉模型默认使用 `qwen3-vl:4b`。首次使用时，如果启动提示缺少模型，在另一个窗口执行以下命令。下载完成后即可在问答页面提问。如果已经通过 `ollama run qwen3-vl:4b` 下载过这个模型，可以直接使用。

```powershell
ollama pull qwen3-vl:4b
```

若使用 Clash Verge Rev 时下载报 `redirect target not allowed`，且 R2 域名解析到 `198.18.x.x`，可在当前订阅的「编辑扩展脚本」中加入真实 DNS 例外。项目提供适用于 Fake-IP 黑名单模式的[订阅脚本](config/clash-verge-ollama.js)。默认空脚本可直接替换，有自定义逻辑时将例外合入已有的 `main`。保存并重新应用订阅后，再运行上面的下载命令。

打开问答页后可以直接提问。按 Enter 发送，Shift+Enter 换行。侧栏可以新建、搜索、切换和删除对话，手机上点左上角展开侧栏。完整聊天记录保存在当前浏览器，本机问答服务也会按对话编号保存附件、简短问答、画面观察及评分报告编号。删除对话时会一起清除这份记忆。

**用图片提问**　复制图片或截图后，在对话里按 `Ctrl+V`（macOS 用 `⌘+V`），也可以点输入框左侧的图片按钮从本地选择 JPG、PNG 或 WebP。图片会直接显示为缩略图，已输入的问题会保留。每次可附一张图，再次选图会替换当前附件。点缩略图可查看大图，点“×”移除附件。

**把图片加入知识库**　在“资料库”页面粘贴图片或选择本地文件，可一次添加多张。点击“加入资料库”后才会建立公开索引。聊天附件只供当前对话使用。

例如，上传练习视频后问“这是在做什么？”，随后在同一聊天直接问“我的动作标准吗？”。评分会使用刚才那一份录像。如果后续资料匹配中断，也能接着使用已显示的抽帧观察。换视频后围绕新附件回答，点击“移除附件”会停止沿用它。刷新页面、切回旧对话或重启问答服务后，都能接着聊。较早版本留下的“请上传”回复，如果上文还保留附件，可以点“分析刚才的附件”继续。

调用 `/api/rag/ask` 或 `/api/rag/ask/stream` 时，首轮可同时传 `conversation_id` 和 `practice_id`。后续沿用同一个 `conversation_id` 即可找到原附件。为每条消息提供独立的 `turn_id`，重试时沿用该消息的编号。

| 输入 | 存储与用途 |
| --- | --- |
| `data/53b2aee02b57a408.pptx` 与 `data/TaiChi/media/original/` | 《24式太极拳详解教学》的 59 页知识。每页保存原文、所属招式或主题、PPT 页码，以及同页原始图片、动图或声音。跨页的分步动作与学练要点归入同一式。展开回答下方的“资料来源”可以核对原文、查看配图和播放 GIF。 |
| `data/images/`、`data/video/` 和“资料库 → 加入资料库” | RAG 的知识来源。递归索引图片和视频，可按资料描述与文件名检索。资料编号链接到实际图片或指定时间附近的视频帧。 |
| 在对话里粘贴图片、点击图片按钮选图，或通过“＋”上传视频 | 本对话的附件，可继续追问，也可从输入框移除或更换。问画面内容时由 Qwen 看图解释。要求评分时，照片可测量可见的肘、膝夹角，视频会自动匹配示范并展示带关节标注的原片对照图。 |
| 独立工作台的“参考模板” | 原评分算法使用的版本化示范。只有通过工作台正常导入的模板会出现在评分参考选择器中。 |

资料库上传默认支持每个文件 1000 MB，可通过 `SMA_RAG_LIBRARY_MAX_MB` 调整。“本次练习”沿用独立评分的 100 MB 上限。直接放在 `data/` 中的文件按原路径建立索引，无需再次上传。

在「资料库」选择「课件原文」可逐页浏览，也可以直接问「右蹬脚时脚尖朝哪里，双手怎样配合？」或「第 53 页对呼吸有什么要求？」。索引按 PPT 的实际页序读取文本框和媒体关系，核对 `data/TaiChi/media/original/` 中的同名文件内容，保留完整 GIF。追问「这是在做什么」或「讲详细一点」时，系统根据上一轮的课件页码或文献标题重新检索，结合相邻的同一招式步骤解释动作和自查方法。普通问答由 Qwen 根据本轮检索到的课件原文、资料描述和配图，用自己的话重新组织答案。系统按段核对依据，在“资料来源”中提供原文链接。明确询问出处时，正文也会给出引用。明确要求逐字查看时可直接读取课件原文。模型暂不可用时，聊天页保留资料入口并提示重试。同页多张图共同关联该页的文字，按文件名检索可以直接打开该图在原文中的位置。拆帧 PNG 所记录的动作顺序可在对应的原动图中查看。每次启动问答或运行 `python app.py rag index` 都会检查课件更新。可使用 `--courseware 文件路径` 或 `SMA_RAG_COURSEWARE` 指定其他课件。

问答按本轮提问决定是否评分。“给这段练习打个分”“我的动作规范吗？”或“解释我的评分结果”会进入评分流程。在聊天框上传图片或视频后，可以直接问“这个人在做什么？”或“像哪一式？”。Qwen 先观察照片或视频抽帧，再从资料库比对动作示例。连接了 `data/bge-m3.sqlite3` 时，系统还会查找描述可见姿势的文献。如果只有局部姿势与课件里的某一式相似，系统会按该式名称补查教学段落，再用自然语言直接说明姿势哪里像、这一式的手脚怎样配合。读者可展开“资料来源”查看原文和页码，也可以追问“去文本知识库里查找相关的内容”。在资料库上传或浏览独立图片、视频时，也可以选择“就这份资料提问”。普通知识问题如“云手怎么练？”或“评分标准是什么？”直接检索知识库。

上传练习视频后直接问“我的动作规范吗？”。系统从可用的太极示范中自动匹配参考，比较两段录像的动作顺序和姿态。在能够持续对齐的阶段，聊天最多展示两组“我的动作”和“标准示范”。每张图标出原片时间，并在同一侧关节上画出肢段和二维夹角。点击图片可放大。不同套路有相近片段时，可以局部对照。只有整段都满足评分条件才会显示整段匹配分。

上传视频时也可以在“示范设置”中指定版本。问“她这段云手做得规范吗？”时，聊天会说明标出的关节比示范弯得更多、伸得更直，或两者程度接近。完整测量记录可以从“查看评分报告”打开。

评分一就绪，聊天就显示“标准动作跟练”。骨架视频在后台导出。系统优先选择已匹配时段内的持续偏差，结合阶段分、参考覆盖率、偏差持续时间和关键点置信度排序。有对应画面时，“标准示范”和“我的动作”并排播放，可用“停在对照帧”暂停在同一动作位置，也可慢放、循环。完成评分后可从工作台点击“到聊天中跟练”回看。没有可定位的阶段时，播放器提供当次参考版本的完整示范。

对于已命名的招式，问答会按招式和部位检索 `data/bge-m3.sqlite3`，经 Qwen 改写并核对后，显示一句具体练法。“再练这一式”会沿用参考版本、阶段、机位和方向。即使套路中两次出现“单鞭”，复练也会定位到上一次选中的那一段。上传新的练习视频后，聊天比较同一参考位置和身体部位的持续偏差，或者两遍都完整测到的同一阶段分。重复上传同一文件会单独提示。遇到裁短或转码的视频，系统会核对评分时段的连续画面，识别出同一段练习时也会提示重新录制。

本项目这份背面《24式完整版》带有中英文招式字幕。导入同一原片时，程序按视频指纹识别 24 个字幕区间。手挥琵琶对应原片 83.350–93.093 秒，云手对应 183.717–202.702 秒。字幕时间用于跟练定位，动作过渡可能跨过字幕切换点。手动标记优先。已有报告继续使用原来的参考版本。

启动问答时会更新本地 SQLite 和 FAISS 索引。LangGraph 调用画面观察、资料检索与评分节点，Qwen 根据选中的真实画面和教学段落组织回答。照片按 EXIF 方向解码。资料视频保留原有的四个时间点。超过 8 秒的视频还会分时段比较画面变化，最多增加 60 帧，覆盖最后四分之一。核对视频候选时可查看命中时点前后约一秒的画面。练习视频提问仍只读取最多四个概览帧。后台会继续补充公共参考的姿态特征和 Qwen 画面描述。

```powershell
python app.py rag index             # 离线更新资料与视觉特征
python app.py rag index --captions  # 继续生成尚缺的 Qwen-VL 画面描述
python app.py rag --port 7871       # 自定义问答端口
```

### 课件图谱与本地重排

问答采用 **Advanced RAG + GraphRAG + Reranker**。服务从 SQLite 里的编号课件页构建 NetworkX 图谱，分别记录招式名、套路中的每一次出现、相邻式序、课件页和原文提及的术语。课件重新索引时同步更新。文献继续走全文与向量混合检索，图片和视频沿用多模态检索。

| 示例问题 | 自带课件的检索结果 |
| --- | --- |
| 云手前后分别是什么动作？ | 第九式单鞭和第十一式单鞭，分别对应第 22、27 页 |
| 第二次单鞭的下一式是什么？ | 第十二式高探马，第 28 页 |
| 云手之后的单鞭怎么做？ | 限定第十一式的第 27 页，避免混入其他套路 |
| 云手和单鞭的步型有什么区别？ | 分别保留云手和两次单鞭的课件证据 |
| 右蹬脚时脚尖怎么放，双手如何配合？ | 优先返回直接说明脚尖和手脚配合的第 30 页 |

式序查询沿同一课件的连续编号查找，返回原页和 `graph_relation`。术语连线表示原文提到该词，具体动作要求以原文为准。

文本检索保留 FTS5、BGE-M3、FAISS 和 RRF。已有权重时，常规文献查询在截取最终结果前取最多 24 条候选交给 `BAAI/bge-reranker-v2-m3` 评分，图谱候选页也可重排。运行时只使用本地权重，新机器可运行 `python app.py rag prepare-reranker` 下载并校验约 2.3 GB 的模型，或将 `SMA_RAG_RERANKER_WEIGHTS` 指向含 `model.safetensors` 的本地 Transformers 目录。缺少权重或重排失败时保留召回顺序。

`/api/rag/status` 的 `retrieval` 字段显示图谱规模与重排状态。`pending` 表示已找到权重，首次需要比较多个候选时才载入。重排设备由 `SMA_RAG_RERANKER` 控制，可选 `auto`（默认）、`cuda`、`cpu` 或 `off`。在启动前设置 `SMA_RAG_GRAPH=0` 和 `SMA_RAG_RERANKER=off` 可以对照原始混合检索。

**离线查看图谱**

用浏览器打开 [太极拳知识图谱](outputs/taichi-knowledge-graph.html)，无需联网或启动问答服务。在「招式关系」中点页码可读原文、放大配图。点「重心」等术语可在「套路全图」查看相关招式。搜索「单鞭」可以分别查看第九式和第十一式。

2026-12-13 导出的快照包含 24 个招式位置、45 页课件、20 个术语和 193 张配图预览，共 113 个节点、296 条关系。原始课件共有 59 页，图谱只纳入能归到编号招式的页面。上述示例用于核对检索行为，尚未评估整体准确率提升。

HTML 是独立快照。课件更新并重新索引后，在项目根目录运行以下命令重新导出。

```powershell
.\.venv-rag\Scripts\python.exe -m sma.rag.export_graph
```

自定义索引可加 `--database 目录\library.sqlite`，另存为其他文件可加 `--output 文件名.html`。导出的单文件内嵌编号招式页的原文与配图预览，不读取聊天记录或个人练习附件。

### 资料目录与模型配置

`SMA_RAG_CORPUS` 或 `--corpus` 指定公开资料目录，默认 `data/`。`SMA_RAG_DATA` 或 `--data` 指定运行目录，默认 `runtime/rag/`，包含索引、对话和练习附件。请将两个目录分开。`SMA_RAG_PYTHON` 可指定运行问答的解释器。`SMA_SCORE_URL` 指向评分服务根地址，默认 `http://127.0.0.1:7860`。`SMA_RAG_URL` 配置评分工作台中“太极问答”的链接。

使用项目自带资料目录时，问答只读连接 `data/bge-m3.sqlite3`，复用 `runtime/rag/text-search.faiss` 的 1024 维向量和 SQLite 全文索引。执行 `python app.py rag prepare-bge` 可一次性下载知识库记录版本的 BGE-M3 到项目模型缓存，并与原库向量做校验。已有离线 Transformers 权重时可设置 `SMA_RAG_BGE_WEIGHTS` 指向其目录。服务启动时预热编码器，优先在 CPU 上使用本地权重，也支持本机 Ollama 的 `bge-m3`。通过校验后直接编码问句，合并 FAISS 近邻与全文命中。缺少兼容模型时，使用最多四个关键词命中段落的已有向量扩展检索。界面和 `/api/rag/status` 会显示查询方式。

图搜图可以直接问“找一张和这个动作最像的照片”。服务使用本机 OpenCLIP ViT-B/32 为资料照片和视频抽帧生成 512 维向量，保存到媒体库。启动时加载编码器并用已保存的画面向量恢复 FAISS 索引。Qwen 直接看用户画面和候选原图，选出动作最接近的参考并说明相似处。可以指定找视频，结果会标出命中帧的时间。用中文描述画面找资料时，Qwen 同时生成英文画面检索词，OpenCLIP 用它对照图片与视频帧。练习附件仅作为查询，公共参考索引只纳入资料库里可检索的画面。

服务默认读取 `models/clip-vit-b-32-laion2b.safetensors`，也可通过 `SMA_RAG_CLIP_WEIGHTS` 指向同一检查点的本地文件。未配置 OpenCLIP 权重时，图搜图使用已有的颜色与边缘向量，文字找画面使用画面描述和文件名。访问 `/api/rag/status` 的 `vectors.media` 和 `vectors.text` 可查看实际编码器、维数、入索引数量和查询方式。[OpenCLIP 模型卡](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)

直接查文本库时，每轮最多取 8 段不同的文字。问到课件收录的具体招式时，会优先找该式的教学段落。看图时，系统最多查找 10 个动作示例，再把姿态和课件线索搜到的段落合并，最多比对 16 段。Qwen 用段落和句子编号挑选最多 4 条文本依据，程序从相应段落直接取回原句。已找到相似招式时，还可按招式名补查。读者同时问到手法、步型和重心时，回答会结合有依据的细节逐项说明。

自带课件按 `data/annotations/rag_annotations.jsonl` 素材清单、课件哈希、配图哈希及实际页码关联示范图。静态图和 GIF 的代表帧参与视觉检索，点开来源可回到对应配图。阶段草稿保留在标注文件中。可用 `SMA_RAG_COURSE_ANNOTATIONS` 指定同格式清单。RTMW 对公共画面的可见手臂和腿部方向建立缓存。照片里只有一个人，或读者明确指定可定位的人物时，姿态相似度参与排序。用户指定前、后、左、右的人时，Qwen 可给出裁剪框，检索和原图核对聚焦该人物。

普通动作问答与显式图搜图共用候选比对。候选超过三个时，Qwen 先比较整组缩略图，再核对入选原图。拼图无法选定时会比较各组结果。已经完成的本地结构化推理可复用。运行 `.\.venv-rag\Scripts\python.exe -m sma.rag.benchmark` 可离线比较 30 张真人课件定格检索独立模型动画的前三命中数。评测按课件招式统计，`--details` 显示每张图的实际候选。

要指定其他位置的同格式知识库，运行 `python app.py rag --text-library "E:\path\to\bge-m3.sqlite3"`，也可设置 `SMA_RAG_TEXT_LIBRARY`。可在 `/api/rag/status` 的 `library.text` 查看已连接的文本块数。

Qwen-VL 默认连接 `127.0.0.1:11434` 的本机 Ollama，通过 `/api/chat` 提交画面和结构化输出格式。使用其他本机 Ollama 端口时，可设置 `OLLAMA_HOST`，例如 `127.0.0.1:11500`。问答和 `index --captions` 会在这个地址检查并按需启动 Ollama。`index` 单独运行时可完全离线。使用自己部署的 OpenAI 兼容服务时，设置 `SMA_QWEN_BASE_URL`、`SMA_QWEN_MODEL` 和可选的 `SMA_QWEN_API_KEY`。指定远程地址后，问答会直接使用该服务，向其发送问题、抽取的画面及相关证据。[Qwen3-VL 4B 模型](https://ollama.com/library/qwen3-vl:4b) · [Ollama 聊天接口](https://docs.ollama.com/api/chat) · [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

### 接入问答接口

打开[问答接口文档](http://127.0.0.1:7861/docs)查看参数。下面的请求只需要问答服务和已索引的课件，可以用来检查引用页码。PowerShell 显式使用 UTF-8 发送中文。

```powershell
$rag = 'http://127.0.0.1:7861/api/rag'
$body = @{ question = '云手前后分别是什么动作？' } | ConvertTo-Json
$reply = Invoke-RestMethod -Method Post -Uri "$rag/ask" -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply.answer
$reply.sources | Select-Object title, page, url
```

1. 带附件时，先向 `POST /api/rag/media` 提交表单 `file` 和 `purpose`。个人练习用 `practice`，将返回的 `id` 填入 `practice_id`。公开资料用 `library`，提问时填入 `library_media_id`。一轮只能指定其中一个。
2. `POST /api/rag/ask` 的 JSON 请求包含 `question`，可附上附件编号、指定示范的 `comparison` 和最多四轮 `history`。响应的 `answer`、`sources`、`tools`、`assessment` 分别给出回答、来源、工具调用和测量结果。指定示范时，`comparison` 的字段见 [Comparison](sma/rag/contracts.py)。
3. 若 `assessment.status` 为 `pending`，用 `assessment.task_id` 查询 `GET /api/rag/tasks/{task_id}`。结果就绪后把 `task_id` 加入原提问再提交，可读回同一份评分报告。已有评分报告时，也可调用 `GET /api/rag/assessments/{assessment_id}/practice` 打开跟练。

聊天页面向 `POST /api/rag/ask/stream` 提交同样的请求。响应为逐行 JSON。按问题类型，可能先收到画面观察 `observation`、评分就绪 `assessment_ready` 或跟练建议 `practice_tip`。最终的 `result` 带有答案、来源和 `timings_ms`，其中 `first_answer` 和 `total` 分别记录首段与完整结果的服务端耗时。

运行问答集成测试时，安装测试依赖后执行以下命令。测试在临时工作区创建练习和参考模板，使用可复现的姿态输入及 Qwen HTTP 测试响应。

```powershell
.\.venv-rag\Scripts\python.exe -m pip install -r requirements-rag-test.txt
.\.venv-rag\Scripts\python.exe -m pytest -q tests/test_rag.py
```

## 太极拳综合评分与实时跟练

### 上传视频自动识别招式

工作台有可用的太极示范时，默认选择“自动识别太极招式并匹配示范”。点击“上传练习视频”，选取录像，按需填写原片起止秒数，提交后从“任务记录”打开报告。点击“招式识别”中的时间可以回到练习原片的相应位置。也可以在问答中上传练习视频，保持自动匹配，问“识别招式并标出起止时间”。手动选择示范时沿用指定版本，复练继续使用上次的阶段和版本。

逐式识别需要带招式名和分界点的连续示范。已有工作区中的背面《24式完整版》v3 是一份划分为 24 式的示例。新建工作区需要自行导入示范。其他整套示范可在“参考模板”中新建版本补充标记。没有招式名的整套参考只用于匹配和评分，系统不会按等长时间段推测招式名。单独的云手等已知单式可以沿用参考的动作名。拍摄时保持机位和示范方向一致，确保手脚入镜。

[时序识别模块](sma/algorithms/recognition.py) 对比连续的手臂、腿部方向、手脚相对位置和躯干朝向。它允许练习从中途开始、变速、跳过某一式或提前结束。参考版本中的招式顺序用于校验重复招式。例如在整套示范中，单独一段单鞭可能对应第 9 或 11 式。相邻的云手可帮助确定顺序，只有孤立片段时显示“式序待定”，具体式序和该次专项分留空。跟踪中断时同一式可能分为多个可见区间。

**识别置信度**表示连续姿态的匹配强度，受观测覆盖率和示范库范围影响。它未经概率校准，不能解读为动作正确率。**动作匹配分**另由关节、阶段和已有的招式要点计算。识别到某一式后，仍可能因关节证据不足而只有分项。

### 浅色画面和辅助评分

在明亮、低对比度画面中，RTMW 找不到人体时会增强亮度对比并重试。已检测到单人但关节不足时，系统在原框重试，保留支持更多可见关节的整组姿态。MediaPipe 的离线单人检测也可重试。原始录像和回放颜色保持不变。浅色衣服搭配深色背景、避免过曝仍有助于拍摄。

骨架没有可靠对齐，或可评分片段覆盖不足一半时，系统会尝试[画面运动比对](sma/algorithms/visual_motion.py)。方向与空间分布占 75%，相对运动节奏占 25%。这是实验性权重。该分数单独展示，不计入整套分，也不产生关节纠错。没有可靠人体证据时，运动可能来自其他物体。多人持续入镜、跟踪跳变、镜头移动、静止或缺乏连续对应等情况会使辅助分留空。复练只比较具备相同关节或阶段证据的结果。

用 REST 提交一次自动识别，只需上传一个文件。可选表单字段为 `start_ms`、`end_ms`、`source`、`consent`。示例沿用本机默认服务地址。

```powershell
curl.exe -F "file=@practice.mp4" http://127.0.0.1:7860/api/v1/taichi/recognize
```

请求返回 202 和 `task_id`。轮询 `GET /api/v1/tasks/{task_id}`，出现 `assessment_id` 后读取 `GET /api/v1/assessments/{assessment_id}`。若任务完成且 `score_status=no_match`，读取 `reason`，此时没有关联评分报告。没有可用示范时提交返回 422。

| 报告字段 | 含义 |
| --- | --- |
| `recognition.method` | `skeleton_sequence` 表示连续姿态匹配，`visual_motion` 表示只能比对画面运动 |
| `recognition.segments` | 每个区间包含 `name`、`phase`、`start_ms`、`end_ms`、`confidence`，时间以练习原片为准。式序不明确时 `phase` 为空，并列出 `candidate_phases` |
| `recognition.coverage` | 识别所用时间范围中，具备匹配证据的采样比例 |
| `visual_motion` | 触发辅助评估时提供 `score`、`trajectory_score`、`rhythm_score`、覆盖率及双方时间，无法比较时提供原因 |
| `score`、`taichi.phases` | 原有的整套评分和分阶段证据，保持原始评分尺度 |

### 从练习视频到评分报告

如果你只录了整套中的一段云手，系统会先找到它在示范中的位置。能对齐这一段，说明可以比较相应阶段。要计算整套分数，还需确认整套动作和各阶段都有足够的可见画面。

```mermaid
flowchart TB
    R["导入示范，保存参考版本和阶段标记"] --> T["参考骨架与阶段特征"]
    U["上传练习视频"] --> F["确定有效片段，提取二维关节与可见度"]
    T --> A["按姿态和动作顺序对齐练习与示范"]
    F --> A
    A --> C{"可比较的范围"}
    C -->|覆盖整套且阶段证据充分| S["计算骨架分、阶段匹配分和整套综合分"]
    C -->|仅部分阶段可测| P["报告可测阶段和片段分"]
    C -->|无法可靠对齐| N["说明原因，提示检查参考或录像"]
    S --> B["查看偏差时间轴，回放两段原片"]
    P --> B
    B --> L["选定同一参考位置，再练这一式"]
    L -->|上传新录像| U
```

### 参考设置与评分依据

在“参考模板 → 导入参考视频”选择“太极拳 · 分阶段评估”，单式或整套都可以作为示范。练习和示范使用相同视角与左右方向。可以按原视频填写阶段分界点和对应的招式名。例如，三段示范在第 4、8 秒换式，可在界面填写 `4, 8` 和 `起势，手挥琵琶，云手`。REST 上传元数据中对应的字段是 `phase_ms`（毫秒）和 `phase_names`。省略标记时，报告按参考进度分段。已有整套模板可以继续评分，需要按招式解读的参考可用“新建版本”补上标记。

上传练习后，系统按可见关节姿态和动作顺序定位它在示范中的起止位置。报告中的“练习帧匹配率”表示练习里有多少帧与示范姿态相符，“参考动作覆盖”表示这些观测能确认示范中多少时间的动作。覆盖整套且各阶段起始、中间和结尾都有足够证据时，系统才计算整套匹配分。只练中段或跳过一式时，可展开报告查看实际可评分的阶段、练习时间和片段分。选择整套参考时，也可以在练习的动作名称里填该参考标注的一式。

默认综合分由 **70% 骨架分和 30% 阶段匹配分**组成。“手挥琵琶”额外比对合手位置、双肘开合、双脚位置及跟步与合手时序。“云手”额外比对双手交替横移、横向开收步及换手与脚步的时序。可测的招式要点默认占该阶段匹配分的一半。手脚时差按各自阶段的时长换算，示范中有清楚的动作转换才评时序。权重是待教练校准的初值，可以在参考元数据中设置 `overrides.taichi_skeleton_weight` 和 `overrides.taichi_form_weight`。

展开报告的阶段明细，可以查看每个要点、持续差异最大的练习时间及关节可见情况。遮挡影响到的要点留空，可见部位仍可单独评价。点击时间可以回放，聊天也会读取同一报告的范围和要点。重开旧太极任务时，若原姿态与参考缓存齐全，系统从缓存生成新版报告并保留原始导出。缺少必要缓存时会提供现有报告。

打开“实时太极”，选择同一参考，从起始姿态开始练习。摄像头显示当前对应的参考阶段、参考时间和持续偏差提示；“仅查看骨架”可在没有参考时预览识别结果。点击“停止练习”释放摄像头。接口为 `POST /api/v1/live/taichi?reference_id=…&version=…`、`GET /api/v1/live/taichi/{session_id}?after=…` 和 `POST /api/v1/live/taichi/{session_id}/stop`。上传参考时使用 `exercise=taichi`。

### 用教练标注评估评分

从工作台导出默认太极分阶段评分报告。下面的 PowerShell 命令使用两份示例文件名，实际运行时换成自己的导出路径。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m sma.taichi_evaluation --template practice1.json practice2.json -o taichi-labels.json
.\.venv\Scripts\python.exe -X utf8 -m sma.taichi_evaluation taichi-labels.json
```

两条命令之间填写生成的 `taichi-labels.json`。为每段练习填写匿名练习者编号 `subject`，按人分为 `calibration` 和 `test`。至少两位教练分别填写 `reviewer`、是否完成整套 `complete` 和各阶段的百分制综合分 `phase_scores`。无法判断的阶段保留 `null`。偏差 `events` 用 `body_part`（如 `left_elbow`）和原练习视频毫秒区间 `start_ms`、`end_ms` 标注。已复核且没有偏差填 `[]`，尚未复核保留 `null`。

教练还可以独立填写 `priority_phase`，表示最值得先跟练的阶段编号。0 表示没有优先阶段，留空表示未评。评估命令在测试组统计教练一致的样本数、系统选中同一阶段的比例和教练意见不同的样本数。

评估结果列出测试组的片段误发整套分次数、完整练习漏评次数、阶段平均绝对误差、两位教练的分差，以及按部位和时间匹配的偏差查准率与召回率。有可用的调参数据时，工具会用调参组选择候选招式权重，再报告该权重在独立测试组的误差。是否采用候选权重由参考版本的配置决定。

## 侧面深蹲兼容接口

旧版深蹲实时计次可通过下方的 `/live/squat` 接口调用。摄像头固定在侧面，确保单人的肩、髋、膝、踝入镜。

需要深蹲匹配分时，在“参考模板 → 导入参考视频”选择“侧面深蹲”，上传至少包含一次完整动作的示范。确认过示范后，可在“动作评估”上传练习。

系统用拍摄侧可见的关节计算膝屈曲、髋屈曲及躯干相对竖直方向的倾角，使用真实时间戳平滑角度。下降、底部和起身各有五个进度点。每项按超出示范范围的程度和该项容差扣分，三项默认权重为 40%、35%、25%。报告列表可以跳到练习与参考的底部帧，查看每次得分、主要持续偏差及实际时长与参考时长之比。明显离开侧面、出现多人、持续遮挡或未完成起身时，报告会说明原因。可通过参考上传元数据的 `overrides.squat` 修改角度门槛、最短持续时间、分项容差和权重。评分沿用该参考版本的配置。

使用当前已安装的姿态后端即可运行。需要设计图中的 MediaPipe Pose Lite CPU 后端时，在能访问 Google 模型存储的机器上准备权重，并在已有 MediaPipe Tasks 的环境中启动。

```powershell
python app.py lite-model
python app.py --provider mediapipe_lite
```

下载后的权重为 `models/pose_landmarker_lite.task`，可以复制到离线机器。切换后端后，使用同一后端新建要比对的参考版本。[Google Pose Landmarker 模型说明](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker)

API 上传表单 `POST /api/v1/references/upload` 支持 `exercise=squat`、`view=side`。使用 JSON 元数据的上传接口也接受 `exercise`。练习沿用所选参考的评估方式。实时 API 在运行服务的机器上打开摄像头，顺序如下。

| 请求 | 用途 |
| --- | --- |
| `POST /api/v1/live/squat` | 开始计次，返回 `session_id`。可传查询参数 `reference_id` 和 `version` 开启参照评分，`camera_index` 选择本机设备。 |
| `GET /api/v1/live/squat/{session_id}?after=0` | 返回最新 JPEG 的 Base64 数据、阶段、计次、当前提示、最近一次结果和性能数据。后续请求用上一帧的 `seq` 作 `after`，可用 `shown` 确认已显示的帧。 |
| `POST /api/v1/live/squat/{session_id}/stop` | 停止实时练习并释放摄像头。 |

合成动作样片、标记和逐次报告位于 [examples/squat](examples/squat)。实测范围、复现命令和验收条件见 [验证记录](VALIDATION.md)。

## 安装与后端选择

应用环境使用 Python 3.12，FFmpeg 和 FFprobe 需要能从 PATH 调用。启动脚本会检查项目的 `.venv` 和已有 Conda 环境，优先检查 `SMA_PYTHON` 指向的解释器。使用 RTMW 需要两个 ONNX 权重，且同一个应用解释器能导入 `rtmlib` 和 `onnxruntime`。默认启动时若找不到这样的组合，脚本会尝试 MediaPipe CPU。显式指定 `--provider rtmw` 时会报告缺失的依赖。

本机的项目环境 `.venv` 继承了 `fourth_year` 的应用依赖和 GPU 版 ONNX Runtime，并单独安装了 `rtmlib==0.0.16`。在 `machine_learning` 终端运行 `python app.py` 即可启动。运行 `python app.py doctor --provider rtmw` 可查看实际推理设备。GPU 模式的输出包含 `"device": "cuda"` 和 `"execution_provider": "CUDAExecutionProvider"`。

### 新机器的应用环境

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.lock.txt
.\.venv\Scripts\python -m pip install pytest==8.3.4
```

`requirements.txt` 列出应用直接依赖，`requirements.lock.txt` 锁定本机验证过的 61 项应用依赖。模型运行时单独选择。

**MediaPipe CPU** 使用随 MediaPipe 0.10.21 分发的全身检测和姿态权重。工作进程与主应用通过本机匿名管道传递帧。这使两个环境可以独立选择 NumPy 与 Python 版本。

```powershell
py -3.11 -m venv .venv-pose
.\.venv-pose\Scripts\python -m pip install mediapipe==0.10.21
$env:SMA_MP_PYTHON = (Resolve-Path .\.venv-pose\Scripts\python.exe).Path
python app.py doctor --provider mediapipe
python app.py --provider mediapipe
```

**RTMW / ONNX Runtime** 使用 rtmlib Wholebody 的轻量模型组合，检测器为 416×416 的 YOLOX-tiny，姿态网络为 192×256 输入的 RTMW。下载命令从 OpenMMLab 发布的存档提取 ONNX 文件。也可离线提供相同的 `models/yolox_tiny.onnx` 和 `models/rtmw.onnx`。在使用具体权重前核对其许可。

```powershell
.\.venv\Scripts\python -m pip install onnxruntime-gpu==1.23.2
.\.venv\Scripts\python -m pip install --no-deps rtmlib==0.0.16
python app.py models
python app.py doctor --provider rtmw
python app.py --provider rtmw
```

CPU 安装可将第一行的包替换为 `onnxruntime==1.23.2`。rtmlib 的通用依赖包含 CPU 版 ORT，上述安装方式保留所选运行时。CUDA 环境需要与 ORT 匹配的驱动、CUDA 和 cuDNN。启动诊断分别执行一次检测和姿态网络，检查会话实际启用的提供器并记录模型哈希。配置中的 `device: auto` 允许 CUDA 初始化失败后尝试 CPU，`device: cuda` 要求 CUDA 会话验证成功。[rtmlib 模型与接口](https://github.com/Tau-J/rtmlib) · [ONNX Runtime CUDA 兼容表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## 视频与评分

- 上传参考或练习视频时，起止时间留空即可自动定位。系统按原视频时间寻找持续可见的单人全身，跳过片头片尾的无人体画面，并在出现明确动作时收短两端较长的静止等待。中途停顿和遮挡仍计入质量检查。审核页显示参考片段，练习报告的 `practice_segment` 和 `reference_segment` 给出双方在各自原片中的毫秒范围。全身出镜且一直在活动的讲解者可能被计入，可填写起止时间手动选段。参考阶段关键点也使用原片时间。
- 标准示范视频和练习视频均可上传 MP4、MOV、WebM、MKV 和 AVI。视频时长不限，每个文件最多 100 MB（100,000,000 字节，含边界），超出大小时接口返回 HTTP 413。系统校验文件头、可解码的视频流、帧时间戳和分辨率（最高 4K 像素数）。原件只读保留。在“参考模板”中点击“查看视频”即可播放任一版本，包括未检测到骨架的版本。已定位动作时播放所选片段，尚未定位时播放完整原视频。
- 在“任务记录”或“参考模板”点击“查看骨架”。全片按人物分别跟踪，青色表示检测，橙色表示估计。双耳和头颈连线显示头部倾斜，侧脸的箭头显示鼻尖在画面中的朝向。人物正背对镜头时隐藏被后脑遮住的五官，头部关键点全部缺失时可用肩髋估计头部大致位置，以橙色空心圈显示。同一人物的短时轨迹插值上限由 `sustained_ms` 指定，默认 650 毫秒。切镜或人物匹配有歧义时断开轨迹。
- 工作台按块上传，显示百分比和已发送大小，传输期间可以取消。服务器同时检查文件头、写入原件暂存文件并计算 SHA-256。索引位于文件开头的 MP4/MOV 可在接收期间解码帧时间戳；完整文件通过校验后进入骨架推理队列。同一工作区内再次上传内容完全相同的视频可复用已校验的时间轴。
- RTMW 和 MediaPipe 都输出 29 个二维关键点。原有双侧肩、肘、腕、髋、膝、踝、脚尖及鼻、眼、耳沿用原顺序，另加左右脚跟、拇指尖、食指尖、小指尖与嘴角。骨架回放、报告标注和实时跟练均支持此布局。评分继续使用各配置定义的特征与权重。旧多通道模板需在“参考模板”中新建版本后与新布局匹配。
- FFprobe 提取显示顺序和 PTS，FFmpeg 按旋转标记解码。NPZ 保存显示像素坐标、逐关节置信度、有效掩码、帧序号、相对首帧的毫秒时间、主体状态。源首帧的实际 PTS 单独保存在媒体元数据中。
- 以有效躯干长度的中位数进行定尺度归一化，保留髋中心移动、躯干倾斜和左右方向。短间隔进行带来源标记的插值；评分覆盖率取自真实观测。平滑和节奏特征均使用视频时间。
- DTW 采用共同有效特征的标准化距离、归一化进度窗口和连续步数约束。配置的阶段标记要求有序匹配，起止和持续偏差也参与完整性检查。对齐缓存保存双方帧索引及时间映射。
- 各分项基于用户帧聚合、按指标容差标准化并取截尾均值。全部分项满足质量条件后计算综合分，使用十进制半入方式保留一位小数。报告状态为 `scored`、`partial` 或 `not_scorable`。后两种的综合分为 JSON `null`。
- 每条偏差给出用户和参考的毫秒区间、关键帧、部位、观测值、参考值、单位、置信度、严重度及规则版本。数值单位 `torso` 为躯干尺度，`deg` 为二维投影角度，`ratio` 为无量纲值。标注保留原画面及原时间轴，可用时保留音频。

## REST 接入

普通启动和 `--api-only` 启动均提供同一套免登录接口。服务根路径为 `http://127.0.0.1:7860/api/v1`。交互文档位于 `/docs`，机器可读的接口定义位于 `/openapi.json`。在另一个 PowerShell 窗口可查询当前模型和可用参考模板。

```powershell
Invoke-RestMethod http://127.0.0.1:7860/api/v1/status
Invoke-RestMethod http://127.0.0.1:7860/api/v1/references
```

### 上传标准示范视频

工作台使用 `POST /api/v1/uploads/reference` 和 `POST /api/v1/uploads/assessment`。请求体直接发送视频字节，类型为 `application/octet-stream`。请求头 `X-Clip-Metadata` 填写 ASCII 编码的 JSON，中文使用 JSON Unicode 转义。练习请求还需在查询参数中指定 `reference_id` 和 `reference_version`。成功返回 HTTP 202，用返回的 `task_id` 查询任务。Python 接入示例：

```python
import json
from pathlib import Path
import requests

api = "http://127.0.0.1:7860/api/v1"
metadata = dict(action_id="野马分鬃", exercise="taichi", view="front", side="neutral",
                source="本人示范")
headers = {"Content-Type": "application/octet-stream", "X-Clip-Metadata": json.dumps(metadata)}
with Path("demo.mp4").open("rb") as video:
    submitted = requests.post(f"{api}/uploads/reference", headers=headers, data=video)
submitted.raise_for_status()
print(submitted.json())
```

启动 `python app.py` 后，在 `http://127.0.0.1:7860/docs` 展开“上传标准示范视频”，点击 **Try it out**，在 `file` 选择视频，填写动作名称、拍摄视角、动作侧别、来源，点击 **Execute**。也可以在另一个 PowerShell 窗口调用同一接口。将示例路径和动作信息替换为实际值。

```powershell
$api = 'http://127.0.0.1:7860/api/v1'
$video = 'E:\videos\demo.mp4'
$upload = curl.exe -sS -f -X POST "$api/references/upload" `
    -F "file=@$video" -F "action_id=野马分鬃" -F "view=front" `
    -F "side=left" -F "source=教练拍摄" | ConvertFrom-Json
$upload
Invoke-RestMethod "$api/tasks/$($upload.task_id)"
```

接口接受 `multipart/form-data`，成功入队返回 HTTP 202，以及 `task_id`、`reference_id`、`reference_version`。可重复查询任务进度。任务返回 `status=completed`、`review_status=ready` 后，即可使用该版本提交练习。需要记录人工审核时，核对片段后可执行以下命令。练习评分时使用同一组模板 ID 和版本号。

```powershell
Invoke-RestMethod -Method Post "$api/references/$($upload.reference_id)/publish?version=$($upload.reference_version)&confirmed=true"
```

`view` 可选 `front`（正面）、`side`（侧面）、`back`（背面）。`side` 可选 `left`、`right`、`neutral`。如需裁剪，传入毫秒字段 `start_ms` 和 `end_ms`。每个阶段标记单独传一个 `phase_ms` 字段。上传已有模板的新版本时附加 `reference_id`。

### 接口列表

以下路径均相对于 `/api/v1`。上传练习时，`reference_id` 和版本号一起选定示范。提交后用 `task_id` 查询进度，用 `assessment_id` 读取报告。任务返回 `score_ready=true` 且已有 `assessment_id` 时即可读取报告，此时后台可能还在导出标注视频。

| 方法和相对路径 | 用途 |
| --- | --- |
| GET /status | 查询当前配置、姿态后端、骨架布局及识别算法版本 |
| POST /uploads/reference 或 /uploads/assessment | 以二进制请求体提交示范或指定参考的练习，元数据放在 `X-Clip-Metadata` |
| POST /references/upload | 上传标准示范视频，使用独立的文件和表单字段 |
| POST /references | 提交文件和元数据，返回 202、任务 ID、参考 ID 和版本。在表单中附加已有 reference_id 即可创建下一版 |
| POST /references/{id}/publish?version=1&confirmed=true | 审核并发布已完成预处理的指定版本 |
| POST /references/{id}/disable?version=1 | 停用版本 |
| GET /references | 可直接使用的参考版本（ready、published）。使用 all_versions=true 查询所有状态 |
| POST /taichi/posture | 上传单张照片，返回 `angles_deg` 和可见性说明，`score` 为空 |
| POST /taichi/recognize | 上传练习录像，按完整时序选择示范版本、识别招式并评分，返回 202 和任务编号 |
| POST /taichi/match-reference | 用按原视频顺序排列的概览帧匹配可用的太极示范，返回候选参考版本供时序评分 |
| GET /references/{id}/media?version=1 | 播放指定版本的参考视频，支持拖动进度和 playback=webm |
| POST /assessments | 提交 file、metadata、reference_id、reference_version，返回 202 |
| GET /tasks | 列出工作区里的任务和进度 |
| GET /tasks/{id}/skeleton | 获取参考或练习原视频的全片骨架 MP4，首次显示时生成并缓存，支持 Range 和 playback=webm |
| GET /tasks/{id} | 查询阶段、进度、尝试次数、错误及完成后的资源 ID |
| POST /tasks/{id}/cancel 或 /retry | 请求取消或重试。导出失败可保留报告并重新导出 |
| GET /assessments/{id} | 读取报告，附加 `?include_demonstration=true` 获取可用的跟练和对照帧信息 |
| GET /assessments/{id}/media | 查看回放资源索引。同一报告下的 `/original`、`/reference`、`/annotated` 分别提供练习原片、参考和标注回放 |
| GET /assessments/{id}/frames/{index}/{side}.jpg | 获取带关节标注的对应原帧。index 对应 include_demonstration=true 返回的 frame_pairs 数组，side 取 practice 或 reference |
| DELETE /tasks/{id} | 删除本地工作区已结束的任务及相关数据 |
| GET /configs 或 /configs/{id} | 查看版本和完整的可编辑 JSON 快照 |
| POST /configs 或 /configs/{id}/rollback | 校验 Schema、运行黄金样本、验证模型后发布或回滚 |

`POST /references` 和 `POST /assessments` 同样使用 `multipart/form-data`，其中 `metadata` 字段接受 JSON 字符串，时间单位为毫秒。示例为参考上传的元数据，审核阶段标记可按招式填写。

```json
{"action_id":"野马分鬃","view":"front","side":"left","source":"教练拍摄","start_ms":500,"end_ms":8500,"phase_ms":[2500,5600]}
```

以下 Python 示例提交练习并等待结果。将模板 ID 和练习视频路径替换为本地实际值。

```python
import json, time
import httpx

with httpx.Client(base_url="http://127.0.0.1:7860/api/v1",
                  timeout=120, trust_env=False) as api:
    metadata = dict(action_id="野马分鬃", view="front", side="left", source="本人拍摄")
    with open("practice.mp4", "rb") as video:
        response = api.post("/assessments", files={"file": ("practice.mp4", video)},
                            data={"reference_id": "替换为参考ID", "reference_version": 1,
                                  "metadata": json.dumps(metadata, ensure_ascii=False)})
    response.raise_for_status()
    task_id = response.json()["task_id"]
    while True:
        task = api.get(f"/tasks/{task_id}").json()
        if task["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.5)
    if task["status"] == "completed":
        report = api.get("/assessments/" + task["assessment_id"]).json()
        print(report["score_status"], report["score"], report["reason"])
    else:
        print(task["error_code"], task["error"])
```

## 配置、缓存和运行边界

### 多通道试评

默认按 15 Hz 采样，使用 EMA。配置中的 `smoothing` 可选 `ema`、`one_euro`、`savgol` 或 `none`。One Euro 的截止频率和速度系数、Savitzky–Golay 的时间窗和阶数会写入特征包；变更已选滤波器的参数需要重建模板版本。

在「参考模板 → 导入参考视频」中选择「多通道试评 v1」，核对单人主体、固定机位、招式和方向，按原视频时间标记已知阶段。界面中的起止与阶段输入框使用秒，API 使用毫秒。发布此参考版本后上传练习。标准视频上传接口也接受表单字段 `motion_profile=multichannel_v1`，JSON 元数据接口使用 `overrides={"motion_profile":"multichannel_v1"}`。练习请求通过 `reference_id` 和 `reference_version` 继承配置。已建骨架模板可通过「新建版本」启用试评。

该配置将姿态几何、轨迹、人体区域光流、节奏分别按 40%、25%、15%、20% 计入总分。背景 LK 特征与 RANSAC 相似变换用于估计相机运动；人体分成四个区域提取运动速度、能量变化和方向直方图。实现以显示坐标系、固定躯干尺度和实际帧时间为基准。阶段占比来自两段视频的原始时间。滤波、ROI 变换、质量掩码与时间轴随模板缓存。数据缺失或阶段对齐失败时，查看报告的 `assessment_status`、`score`、`subscores`、`reason` 和 `motion.coverage`。已审核且四项齐全才返回该配置的整段分数。分数和覆盖率在报告中独立显示。

当前权重和容差用于实验。对独立人员测试集运行 `python -m sma.motion_evaluation labels.json` 可比较 A（几何）、B（加轨迹与节奏）、C（加光流）。工具输出分数 MAE、Spearman 相关、拒评率、偏差区间精确率/召回率，以及从缓存开始的对齐评分耗时。配对指标只比较各组都出分的样本。标签文件是 JSON 数组，每项给出 `id`、`subject`、`split`（测试取 `test`）、`reviewer_scores`、`report`（导出的多通道报告路径）、`practice` 和 `reference`（各自的特征缓存目录）。区间标注可通过 `events` 提供，每项含 `body_part`、`start_ms` 和 `end_ms`。报告中的视频哈希对应 `runtime/owners/<owner>/cache/<视频哈希>/`。标注与报告路径相对于标签文件。

可选 RGB 研究通道使用本地 Torch、Torchvision 和官方 KINETICS400_V1 权重。在同一环境运行 `python -m sma.rgb_features 原视频 特征包.motion.npz r3d_18-b3b3357e.pth 输出.npz` 可生成带时间范围的 512 维 R3D-18 向量。为所有测试样本补充 `practice_rgb`、`reference_rgb` 后，消融工具会增加 D 组，以 90% 的 C 组权重与 10% 的 RGB 余弦距离作离线比较。应用的数值评分使用 C 配置。

### 参考配置与资源限制

问答服务可通过 `SMA_EXPERT_RULES` 读取本地维护的专家规则 JSON 数组。每条已审核规则需要 `approved: true`、`reference_id`、`reference_version`、`action_id`、`phase_id`、`rule_id`、`source` 和 `advice`。仅在版本、招式、阶段与事件规则均匹配时显示来源及参考时刻。光流事件只说明区域运动差异。

`SMA_DATA` 指定存储根目录，默认是 `runtime/`；`SMA_MODELS` 指定 RTMW 权重目录。首次创建数据库时，`SMA_CONFIG` 可以指定一份 YAML 环境覆盖。已经发布的配置通过 REST 接口更新。参考的 `metadata.overrides` 可调整该招式的权重、容差和对齐阈值。每个任务冻结入队时的最终快照。评分容差与对齐尺度独立，每个指标都有单位、尺度、权重和最低覆盖率。

一个存储目录对应一个服务进程。SQLite 保存任务、租约、审核和删除记录。推理实例复用，CPU 对齐可并发，编码有单独容量。调度从保守容量启动，并依据 RAM、磁盘、任务内存采样和资源失败退避调节。队列饱和时返回 429，资源不足时返回 503。重启可恢复未完成任务。工作区按内容和处理配置复用缓存，文件通过临时文件原子提交。

算法注册位于 `sma/algorithms/catalog.py`。更换注册实现时递增其版本。模型、布局或预处理变化需要重建参考模板。仅改权重可复用已有对齐，仅改绘制线宽或高亮颜色可复用分数。服务监听本机回环地址。使用相同 `SMA_DATA` 启动后，旧版本保存的模板、任务和报告也可在此工作区直接使用。

验收矩阵、实测耗时、数据来源和待完成的专业校准见 [验收记录](VALIDATION.md)。

## 逐文件说明

所有路径均相对于项目根目录。点击表中的文件名可以打开对应源码、测试、配置或资料。课件素材按招式和图片编号查找。模型快照和任务输出按文件名规则查找，`<id>`、`<版本>` 和 `*` 代表随内容或运行变化的部分。

| 从哪个目录开始 | 去哪里查 |
| --- | --- |
| 根目录和 `config/` | [启动与依赖](#启动与依赖) · [项目文档与演示](#项目文档与演示) |
| `sma/` | [评分入口与公共工具](#评分入口与公共工具) · [离线评测工具](#离线评测工具) |
| `sma/services/`、`sma/algorithms/`、`sma/frontend/` | [任务与实时服务](#任务与实时服务) · [动作算法](#动作算法) · [评分工作台页面](#评分工作台页面) |
| `sma/rag/`、`sma/rag/web/` | [问答与会话](#问答与会话) · [课件与图谱](#课件与图谱) · [媒体与文献检索](#媒体与文献检索) · [聊天页面](#聊天页面) |
| `tests/`、`examples/` | [测试文件](#测试文件) · [深蹲样例](#深蹲样例) |
| `data/`、`models/`、`outputs/` | [素材与标注](#素材与标注) · [课件素材编号](#课件素材编号) · [模型文件](#模型文件) · [演示成品](#演示成品) |
| `runtime/` | [运行数据](#运行数据) · [报告与回放](#报告与回放) |

### 启动与依赖

| 文件 | 主要职责 |
| --- | --- |
| [`app.py`](app.py) | 统一启动器。`interpreters()` 查找 Python，`scoring_command()` 和 `rag_command()` 组装命令，`serve_all()` 检查已有服务，`supervise()` 管理本次启动的子进程。 |
| [`start.ps1`](start.ps1) | Windows 兼容入口。查找可用的启动解释器，把 `-Port`、`-Provider`、`-ApiOnly` 或诊断、测试、基准开关转交给 `app.py`。 |
| [`requirements.txt`](requirements.txt) | 评分应用的直接依赖，包括 FastAPI、Gradio、OpenCV、NumPy 和 Pydantic。姿态推理后端另行安装。 |
| [`requirements.lock.txt`](requirements.lock.txt) | Windows x64、Python 3.12 下验证过的评分依赖清单，包含间接依赖。适合在新环境复现应用层版本。 |
| [`requirements-test.txt`](requirements-test.txt) | 引入 `requirements.txt` 并增加 pytest，供评分和工作台测试使用。 |
| [`requirements-rag.txt`](requirements-rag.txt) | 独立问答环境的依赖，包括 LangGraph、NetworkX、FAISS、OpenCLIP、Transformers 和 CPU 版 ONNX Runtime。 |
| [`requirements-rag-test.txt`](requirements-rag-test.txt) | 引入问答依赖，加上 pytest、OpenCV、PyYAML 和 psutil，使问答测试能在同一进程中调用评分应用。 |
| [`pytest.ini`](pytest.ini) | 将默认测试目录设为 `tests/`，关闭 pytest 的缓存插件。 |
| [`.gitignore`](.gitignore) | 忽略虚拟环境、编辑器配置、模型、运行数据、密钥文件及缓存。`data/` 中的文献数据库、`video/` 和 `uploads/` 留在本地，课件、配图和标注随仓库分发。 |
| [`config/default.yaml`](config/default.yaml) | 评分初始值，包括采样频率、置信度、覆盖率、对齐窗口、分项权重和容差。由 `sma/settings.py` 展开并校验。 |
| [`config/clash-verge-ollama.js`](config/clash-verge-ollama.js) | 可选的 Clash Verge Rev 订阅扩展。仅在 Fake-IP 黑名单模式下为 Ollama 的下载域名补充 DNS 例外。应用启动时不会执行它。 |

### 项目文档与演示

| 文件 | 内容与阅读场景 |
| --- | --- |
| [`README.md`](README.md) | 项目的使用与开发入口，包含安装、操作、接口、评分依据和本文件索引。 |
| [`VALIDATION.md`](VALIDATION.md) | 本机验收记录，列出回归测试、真实模型与浏览器验证、耗时样本、复现方法及尚待验收的内容。 |
| [`test-report.md`](test-report.md) | 说明评分路径、姿态提取、时序对齐、扣分规则及验证结果。适合对照一份报告理解分数。 |
| [`evaluation of the cloud server.md`](evaluation%20of%20the%20cloud%20server.md) | 根据本机计时估算云端评分所需的 CPU、GPU、内存和存储，另有纯 CPU 样本。云端建议配置仍需实测。 |
| [`sports_motion_project_design_diagrams.docx`](sports_motion_project_design_diagrams.docx) | 英文设计图，以单人侧面深蹲为例说明摄像头、姿态推理、参考对比和实时反馈的关系。 |

### 评分入口与公共工具

| `sma/` 下的文件 | 主要职责 |
| --- | --- |
| [`__init__.py`](sma/__init__.py) | 声明 `sma` 包，说明其用途为本地二维骨架动作评估。 |
| [`__main__.py`](sma/__main__.py) | `python -m sma` 的入口。解析评分命令，准备姿态模型、执行 `doctor`、统计已有任务耗时或启动 Uvicorn。 |
| [`api.py`](sma/api.py) | `create_app()` 创建评分 FastAPI 应用。处理参考版本、视频上传、任务、实时会话、配置、报告与媒体回放，按需挂载工作台。 |
| [`http_limits.py`](sma/http_limits.py) | `UploadLimit` 统计请求字节，`receive_file()` 将二进制上传分块交给写盘逻辑，处理超限、长度不符和断连。 |
| [`images.py`](sma/images.py) | 两套服务共用的静态图解码器。`read_still()` 检查格式与像素上限，按 EXIF 转正并缩放为 RGB 图像。 |
| [`media.py`](sma/media.py) | 评分视频的输入输出。用 FFprobe 读取时间戳，用 FFmpeg 解码和编码，生成预览、标注及骨架回放，比较复练录像是否重复。 |
| [`settings.py`](sma/settings.py) | 用 `Settings`、`SquatSettings` 和 `Scale` 校验配置，按指标展开单位默认值。`Registry` 管理算法实现和版本，`digest()` 生成配置摘要。 |
| [`storage.py`](sma/storage.py) | `Store` 建立评分 SQLite 表，管理事务、原片、缓存和报告路径。另提供工作区签名、文件锁、暂存目录及原子写入。 |
| [`practice.py`](sma/practice.py) | 从报告中选择跟练阶段和偏差区间，用练习与示范各自的时间定位画面。`compare_repeat()` 比较前后两次可测的同一部位或阶段。 |
| [`verification.py`](sma/verification.py) | 构造固定的合成关键点序列。`golden()` 要求样本与自身对齐时距离接近零、各项及总分为 100，供诊断和配置发布使用。 |

### 离线评测工具

这些模块由命令行单独运行。应用中的 `python app.py benchmark` 读取已记录的性能数据，下面的工具则针对具体测量任务或数据集。

| `sma/` 下的文件 | 主要职责 |
| --- | --- |
| [`taichi_evaluation.py`](sma/taichi_evaluation.py) | 从太极报告生成教练标注模板，按人员划分调参集和测试集，评估整套判定、阶段误差、偏差事件和优先跟练阶段。 |
| [`squat_evaluation.py`](sma/squat_evaluation.py) | `fixtures` 生成合成深蹲视频、标注和报告。`evaluate` 对照标注统计计次、偏差识别、拒评率及可用的教练评分误差。 |
| [`squat_benchmark.py`](sma/squat_benchmark.py) | 把本地录像按摄像头节奏送入实时推理路径，测量实时处理表现，便于用同一录像比较不同后端。 |
| [`motion_evaluation.py`](sma/motion_evaluation.py) | 从标注、报告和缓存特征包比较几何、轨迹、节奏和光流的不同组合，可加入 RGB 特征做离线对照。 |
| [`rgb_features.py`](sma/rgb_features.py) | 用本地 R3D-18 权重按时间片提取 512 维视频特征，保存为 NPZ，供多通道离线评测使用。 |

### 任务与实时服务

| `sma/services/` 下的文件 | 主要职责 |
| --- | --- |
| [`__init__.py`](sma/services/__init__.py) | 声明参考模板和练习评估的服务包。 |
| [`jobs.py`](sma/services/jobs.py) | `Clip` 校验视频声明。`Jobs` 管理入队、配置快照、任务执行、取消、重试、审核、删除和重启恢复，并把报告状态写回数据库。 |
| [`pipeline.py`](sma/services/pipeline.py) | `Pipeline.run()` 读取姿态和缓存，定位动作、提取特征、建模板或执行对齐评分，先交付报告再导出回放。也负责从已有缓存读取或更新旧报告。 |
| [`reference_match.py`](sma/services/reference_match.py) | 筛选兼容的太极参考，对同一录像和区间的版本去重。`select_recording()` 比较连续动作并固定所选版本，`match_reference()` 处理概览帧匹配。 |
| [`posture.py`](sma/services/posture.py) | 使用当前评分后端测量单张图片。`measure_posture()` 报告可见的左右肘、膝夹角或无法测量的原因。 |
| [`frame_review.py`](sma/services/frame_review.py) | 按实际对齐关系选取练习和参考的成对原帧，核对关节可见性，绘制肢段和角度，缓存对照图与清单。 |
| [`live.py`](sma/services/live.py) | `CameraSession` 管理本机摄像头、读取线程和推理线程，跟踪太极进度或深蹲次数，向前端提供最新帧、提示和延迟信息。 |
| [`resources.py`](sma/services/resources.py) | `Adaptive` 根据可用内存、磁盘、显存和实测用量调节并发，分别控制推理及编码资源，并记录各阶段的性能。 |

### 动作算法

先看 `schema.py` 的数据结构，再沿 `pose.py → segments.py → features.py` 理解视频怎样变成带时间戳的特征。后续按参考模板选择评分路径。`exercise=auto` 会根据动作名判断太极或深蹲，指定 `generic` 可走通用路径。自动判断参考的运动类型与自动从多份示范中识别招式是两项独立功能。

| `sma/algorithms/` 下的文件 | 主要职责 |
| --- | --- |
| [`__init__.py`](sma/algorithms/__init__.py) | 声明姿态推理和数值算法包。 |
| [`schema.py`](sma/algorithms/schema.py) | 定义 29 点关节顺序、RTMW 与 MediaPipe 的索引映射、骨架连线、各项指标和单位。`Pose` 保存逐帧坐标、置信度、时间与跟踪状态，`Features` 保存特征和插值标记。 |
| [`catalog.py`](sma/algorithms/catalog.py) | `catalog()` 将配置中的算法名和版本绑定到具体实现。新增姿态后端、滤波器或通用评分策略时在这里注册。 |
| [`pose.py`](sma/algorithms/pose.py) | 封装 RTMW 和 MediaPipe，处理浅色画面重试、单人选择及跟踪中断。`extract_pose()` 把视频帧变为统一布局的姿态序列。 |
| [`mp_worker.py`](sma/algorithms/mp_worker.py) | 在独立 Python 进程中执行 MediaPipe 全身检测和姿态推理，通过管道接收帧并返回关键点。 |
| [`lite_worker.py`](sma/algorithms/lite_worker.py) | 使用相同管道格式调用 MediaPipe Tasks 的 Pose Landmarker Lite，读取 `pose_landmarker_lite.task`。 |
| [`skeleton.py`](sma/algorithms/skeleton.py) | 为全片骨架回放记录多人观测、关联相邻帧中的人物并估算短时缺失位置。评分使用的单人观测由 `pose.py` 维护。 |
| [`segments.py`](sma/algorithms/segments.py) | `action_slice()` 从原视频时间轴选取连续动作区间，处理片头、片尾等待和中途停顿。 |
| [`features.py`](sma/algorithms/features.py) | 按时间重采样，按躯干长度归一化，处理短缺口及滤波，提取关节角、位置、轨迹、速度与停顿等特征。 |
| [`limbs.py`](sma/algorithms/limbs.py) | 计算双侧上臂、前臂、大腿、小腿共八条肢段的方向和共同可见部分的相似度。招式识别与问答中的姿态检索都会调用。 |
| [`alignment.py`](sma/algorithms/alignment.py) | 通用动态时间规整（DTW）。在共同有效的特征上计算距离，按进度窗口、连续步数和阶段约束寻找帧对应路径。 |
| [`scoring.py`](sma/algorithms/scoring.py) | 将对齐后的误差按指标容差转换为分项和总分。`events()` 把持续超出阈值的偏差整理为带时间和部位的事件。 |
| [`recognition.py`](sma/algorithms/recognition.py) | `describe()` 构造动作序列，`classify()` 查找与有序示范匹配的连续片段，输出招式区间、置信度及重复招式的候选位置。 |
| [`taichi.py`](sma/algorithms/taichi.py) | 建立太极分阶段模板，按顺序定位练习，检查阶段覆盖和方向，融合骨架分与阶段分。`Follower` 为实时跟练更新示范进度。 |
| [`taichi_forms.py`](sma/algorithms/taichi_forms.py) | 针对“手挥琵琶”和“云手”比较可见的手位、步型及手脚配合时序，给出要点得分和偏差依据。 |
| [`taichi_chapters.py`](sma/algorithms/taichi_chapters.py) | 保存特定背面二十四式原片的指纹、字幕起点和招式名。`apply_titles()` 仅在视频和动作声明匹配且未手工分段时补充标记。 |
| [`squat.py`](sma/algorithms/squat.py) | 侧面深蹲的阶段状态机、计次、参考模板和逐次评分。`SquatTracker` 在录像分析与实时摄像头模式中共用。 |
| [`flow.py`](sma/algorithms/flow.py) | 跟踪人体区域与背景的稀疏光流，估计并补偿相机运动，提取分区运动特征，供多通道试评使用。 |
| [`motion.py`](sma/algorithms/motion.py) | 实现 `multichannel_v1`。组织姿态、轨迹、光流和节奏，计算各通道距离、可用范围及分数。 |
| [`visual_motion.py`](sma/algorithms/visual_motion.py) | 在关节证据不足时独立比较画面运动方向、空间分布和节奏，检查镜头移动等干扰。结果单列在 `visual_motion`。 |

### 评分工作台页面

| `sma/frontend/` 下的文件 | 主要职责 |
| --- | --- |
| [`__init__.py`](sma/frontend/__init__.py) | `mount()` 读取 HTML 和 CSS，注入视频大小上限，通过 Gradio 将页面挂载到 `/ui/` 并加载脚本。 |
| [`studio.html`](sma/frontend/studio.html) | 工作台页面结构，包含动作评估、模板管理、任务记录、实时练习、上传表单和回放区域。 |
| [`studio.js`](sma/frontend/studio.js) | 与 `/api/v1` 通信，处理上传进度、参考版本、任务操作、识别结果、偏差时间轴、回放跳转及实时画面。 |
| [`studio.css`](sma/frontend/studio.css) | 工作台的布局和样式，控制视频区域、表单、分数条、时间轴、弹窗及窄屏显示。 |

### 问答与会话

`sma/rag/` 中的 `api.py` 服务于聊天页面，`scoring.py` 通过 HTTP 调用评分服务。修改分数计算时看 [sma/algorithms/scoring.py](sma/algorithms/scoring.py) 或对应专项算法，修改聊天里对报告的解释时看本节。

| `sma/rag/` 下的文件 | 主要职责 |
| --- | --- |
| [`__init__.py`](sma/rag/__init__.py) | 声明太极资料检索和视觉问答包。 |
| [`__main__.py`](sma/rag/__main__.py) | `python -m sma.rag` 入口。执行服务启动、资料同步、生成画面描述、准备并校验 BGE 编码器或重排模型。 |
| [`config.py`](sma/rag/config.py) | 统一解析资料根目录、课件、文本库、标注清单、索引目录和端口，供外层启动器与问答进程共享。 |
| [`api.py`](sma/rag/api.py) | 创建问答 FastAPI 应用。启动时同步索引、预热模型，提供上传、资料浏览、会话、同步与流式问答、任务查询和静态页面。 |
| [`contracts.py`](sma/rag/contracts.py) | 定义 Pydantic 请求和模型输出结构，包括 `Question`、`Comparison`、历史消息、画面观察、检索决策与练习建议，校验附件和报告参数组合。 |
| [`conversation.py`](sma/rag/conversation.py) | `ConversationMemory` 按对话和消息编号保存最近问答、所选附件、画面观察、来源与报告编号，使刷新和重试能接续上下文。 |
| [`intent.py`](sma/rag/intent.py) | 根据本轮提问区分查相似资料、解释附件、识别招式和请求评分，避免历史消息误触发新评分。 |
| [`agent.py`](sma/rag/agent.py) | `build_agent()` 构建 LangGraph。`route` 判断请求，`plan` 选择后续步骤，`inspect`、`retrieve`、`score_tool` 分别看图、检索和请求评分，`finish` 汇总答案。 |
| [`attachment.py`](sma/rag/attachment.py) | 准备附件与候选图，筛选相似示范、比对原图，再按可见姿态和招式补充教学段落，保留选中原句。 |
| [`knowledge_answer.py`](sma/rag/knowledge_answer.py) | 依据课件和文献撰写回答，检查段落、引用和数值是否有来源，补充遗漏的动作要点，也生成有出处的跟练提示。 |
| [`scoring.py`](sma/rag/scoring.py) | 评分服务客户端。传送练习照片或视频，查询或复用任务，取回报告、专家规则和对照帧链接，转换成聊天可用的数据。 |
| [`feedback.py`](sma/rag/feedback.py) | 提取报告中实测的关节、偏差时间和参考信息，检查反馈文字，剔除没有测量依据的数字或判断。 |
| [`qwen.py`](sma/rag/qwen.py) | `QwenVL` 封装本机 Ollama 或兼容服务的调用，处理预热、图片拼接、结构化输出、上下文限制、重试和画面描述。 |
| [`ollama.py`](sma/rag/ollama.py) | 判断是否使用本机 Ollama，检查守护进程与已安装的模型，按需启动 `ollama serve` 并提示缺失的模型。 |

### 课件与图谱

| `sma/rag/` 下的文件 | 主要职责 |
| --- | --- |
| [`courseware.py`](sma/rag/courseware.py) | 按 PPTX 实际放映顺序解析文本框、标题、图片、动图和声音关系。`Courseware.sync()` 更新数据库，`CoursePage` 提供带页码的引用信息。 |
| [`course_gallery.py`](sma/rag/course_gallery.py) | 核对课件指纹、配图内容和页码，把允许参与动作检索的定格与 GIF 代表帧加入索引。阶段文字需要通过复核才能作为说明使用。 |
| [`course_graph.py`](sma/rag/course_graph.py) | 用 NetworkX 把招式名称、每次出现的位置、课件页和术语关联起来。回答前后式序、同名招式定位及术语查询。 |
| [`course_reader.py`](sma/rag/course_reader.py) | 把指定页的原文与关联媒体渲染成 HTML，供聊天来源和资料库的“课件原文”链接打开。 |
| [`export_graph.py`](sma/rag/export_graph.py) | 从已索引的课件库读取节点、关系、原文与配图预览，写入 HTML 模板，默认导出到 `outputs/taichi-knowledge-graph.html`。 |
| [`graph_template.html`](sma/rag/graph_template.html) | 独立图谱页面的模板，包含搜索、关系视图、全图、页码和图片交互。调整导出页面后需重新运行导出命令。 |

### 媒体与文献检索

| `sma/rag/` 下的文件 | 主要职责 |
| --- | --- |
| [`library.py`](sma/rag/library.py) | `Library` 统一管理公开资料和练习附件，增量同步文件，协调课件、文字、图片、视频和姿态检索，并返回能追溯到原资料的结果。 |
| [`indexing.py`](sma/rag/indexing.py) | 后台 `CaptionWorker` 补充公共画面的姿态记录和 Qwen 描述，提供进度查询、唤醒和停止操作。 |
| [`media.py`](sma/rag/media.py) | 问答专用的图片缩放、人物裁剪、候选拼图、视频抽帧及相邻画面读取，也计算颜色和边缘特征。评分视频编解码在上一层的 `sma/media.py`。 |
| [`media_vectors.py`](sma/rag/media_vectors.py) | 使用 OpenCLIP 编码参考图片、视频帧和英文检索词，持久化帧向量并建立内存索引。模型缺失时使用基础视觉特征。 |
| [`pose_match.py`](sma/rag/pose_match.py) | 用 CPU 版 RTMW 提取候选人物的可见肢段方向，补充图像相似度排序。缺失姿态权重时可跳过这一路比对。 |
| [`retrieval.py`](sma/rag/retrieval.py) | 处理中文和英文检索词、招式别名、中文序数、课件页码、原文请求和上下文追问，确定相关课件页。 |
| [`text_library.py`](sma/rag/text_library.py) | 以只读方式连接 BGE-M3 导出库，建立 FTS5 全文索引，结合向量近邻与倒数排名融合（RRF）召回文段，保留原文和出处。 |
| [`bge.py`](sma/rag/bge.py) | 查找或下载与文本库版本匹配的 BGE-M3，用本地权重编码问题并检查和归一化 1024 维向量。 |
| [`vector_index.py`](sma/rag/vector_index.py) | 封装 FAISS 余弦相似度检索。`FrameIndex` 在内存中查公共画面，`text_index()` 缓存文献向量并保留原库行号。 |
| [`reranker.py`](sma/rag/reranker.py) | 用本地交叉编码器对问题和候选段落或课件页重新评分。处理设备选择、懒加载与失败回退。 |
| [`benchmark.py`](sma/rag/benchmark.py) | 离线用真人课件定格检索独立模型动画，比较仅使用图像向量和加入肢段相似度后的前几名命中情况。 |

### 聊天页面

| `sma/rag/web/` 下的文件 | 主要职责 |
| --- | --- |
| [`index.html`](sma/rag/web/index.html) | 定义对话侧栏、消息区域、输入框、资料库、附件选择和预览对话框。 |
| [`studio.js`](sma/rag/web/studio.js) | 聊天主入口，协调切换会话、发送问题、接收流式事件、轮询评分任务，以及从工作台打开已有报告。 |
| [`conversations.js`](sma/rag/web/conversations.js) | 管理浏览器本地聊天记录、当前会话和跨标签页同步，为追问整理上下文及上一份附件。 |
| [`media.js`](sma/rag/web/media.js) | 处理粘贴与上传图片、视频附件、参考设置、资料浏览及“就这份资料提问”。 |
| [`messages.js`](sma/rag/web/messages.js) | 渲染用户消息、回答、引用来源、评分卡、对照帧和跟练播放器。 |
| [`ui.js`](sma/rag/web/ui.js) | 提供 DOM、图标、预览链接及 HTTP 请求工具，`streamAnswer()` 按行解析问答事件。 |
| [`style.css`](sma/rag/web/style.css) | 控制会话列表、消息、资料卡、输入区、媒体预览和移动端布局。 |

### 测试文件

`python app.py test` 在评分解释器里运行评分测试，再在问答解释器里运行 `test_courseware.py`、`test_qwen.py` 和 `test_rag*.py`。两组都读取 `conftest.py`。安装[评分测试依赖](requirements-test.txt)和[问答测试依赖](requirements-rag-test.txt)后，修改某个模块时也可以单独运行对应文件。

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_recognition.py tests/test_taichi.py
.\.venv-rag\Scripts\python.exe -m pytest -q tests/test_courseware.py tests/test_rag_graph.py
```

2026-12-19 在本机运行统一测试命令，评分侧 99 项、问答侧 116 项通过。测试中使用的合成姿态和模拟模型响应适合核对处理流程。真实推理、浏览器回放及人工校准的范围见[验收记录](VALIDATION.md)。

| `tests/` 下的文件 | 主要验证内容 |
| --- | --- |
| [`conftest.py`](tests/conftest.py) | 提供共用的临时工作区、固定姿态后端、任务管理器和 FFmpeg 合成视频。大部分流程可用已知输入复现。 |
| [`test_launcher.py`](tests/test_launcher.py) | 检查解释器和后端选择，验证端口占用、工作区识别、预热期间的重复启动、子进程退出和分组测试。 |
| [`test_algorithms.py`](tests/test_algorithms.py) | 检查帧序、角度、尺度和速度变化、自比、阶段约束、遮挡、身份跳变、动作截取及无效配置。 |
| [`test_media.py`](tests/test_media.py) | 验证可变帧率、旋转、音频、大小与时间边界、流式解码，以及裁剪或转码后重复录像的识别。 |
| [`test_preview.py`](tests/test_preview.py) | 核对原片与预览片段的起止时间、无法定位时的原片回放及浏览器编码兼容处理。 |
| [`test_skeleton.py`](tests/test_skeleton.py) | 覆盖关键点布局、旧缓存兼容、头部方向、遮挡推算、多人跟踪、切镜和骨架回放。 |
| [`test_recognition.py`](tests/test_recognition.py) | 验证变速、跳式、重复招式的定位与歧义、低对比度重试、画面运动干扰，以及自动识别接口的匹配结果。 |
| [`test_taichi.py`](tests/test_taichi.py) | 验证整套与片段分、覆盖率、专项要点、实时跟踪、字幕分段、成对原帧及同式复练。 |
| [`test_taichi_evaluation.py`](tests/test_taichi_evaluation.py) | 检查权重选择只使用调参组人员，并统计测试组中片段被误判为整套的情况。 |
| [`test_squat.py`](tests/test_squat.py) | 覆盖计次、节奏、拒评、遮挡恢复、模板参数、实时摄像头资源释放和人工标注缺失。 |
| [`test_motion.py`](tests/test_motion.py) | 验证滤波与跟踪缺口、光流补偿、长序列对齐约束和多通道模板到报告的完整流程。 |
| [`test_recovery.py`](tests/test_recovery.py) | 验证导出失败后的重试、执行中取消和多项评估并发处理。 |
| [`test_system.py`](tests/test_system.py) | 从评分 HTTP 接口检查上传、断连回滚、任务生命周期、旧工作区访问、队列压力与服务重启恢复。 |
| [`test_courseware.py`](tests/test_courseware.py) | 检查默认路径、公开资料和练习附件的隔离、替换课件、实际页序、配图校验与标注更新。 |
| [`test_qwen.py`](tests/test_qwen.py) | 模拟模型响应，检查视觉上下文超限、截断重试、成功结果复用、双语描述和结构化输出。 |
| [`test_rag.py`](tests/test_rag.py) | 集成验证问答与评分接口、LangGraph 路由、图文检索、来源核验、流式结果、会话恢复和跟练反馈。 |
| [`test_rag_graph.py`](tests/test_rag_graph.py) | 验证相邻式序、重复名称、跨课件边界、重排顺序与失败回退，以及离线图谱导出范围和转义。 |
| [`test_rag_ollama.py`](tests/test_rag_ollama.py) | 检查本地模型服务的启动、复用、预热、缺失提示，以及离线建索引和自定义服务地址的处理。 |

### 深蹲样例

[sma/squat_evaluation.py](sma/squat_evaluation.py) 用合成关节轨迹生成下面的样片和报告。评分直接使用生成时的关节轨迹。样片用于观察测试条件，不能据此推断真人视频的姿态识别精度。[检查服务与示例](#检查服务与示例)给出了读取这批结果的命令。

| `examples/squat/` 下的文件 | 文件内容 |
| --- | --- |
| [`labels.json`](examples/squat/labels.json) | 预期结果，按样片 ID 标出动作次数、起止毫秒和已知偏差。 |
| [`reports.json`](examples/squat/reports.json) | 对同批合成关节进行评估的输出，按 ID 与标注对应，含逐次结果或拒评原因。 |
| [`two_reps.mp4`](examples/squat/two_reps.mp4) | 连续两次完整深蹲，检查动作分隔和重复计数。 |
| [`slow.mp4`](examples/squat/slow.mp4) | 单次慢速深蹲，动作持续时间为基础样例的 1.5 倍。 |
| [`trunk_lean.mp4`](examples/squat/trunk_lean.mp4) | 一次完整动作，增大躯干前倾幅度，预期偏差为 `trunk:high`。 |
| [`partial.mp4`](examples/squat/partial.mp4) | 下蹲深度不足，没有完整计次。 |
| [`off_angle.mp4`](examples/squat/off_angle.mp4) | 增大左右关节的投影间距，模拟偏离侧面机位的情况。 |
| [`occluded.mp4`](examples/squat/occluded.mp4) | 在一段连续帧中隐藏关键点，检查遮挡导致的拒评。 |
| [`still.mp4`](examples/squat/still.mp4) | 保持静止，检查系统能否避免把站立识别为一次深蹲。 |

### 素材与标注

| `data/` 下的文件 | 内容与用途 |
| --- | --- |
| [`53b2aee02b57a408.pptx`](data/53b2aee02b57a408.pptx) | 《24式太极拳详解教学》原始课件，共 59 页。页序、标题、正文和媒体关联是课件问答与图谱的来源。 |
| `bge-m3.sqlite3`（本地可选） | 只读文献导出库。`progress` 保存模型配置，`chunks` 保存原文块，`vectors` 保存摘录及向量。原工作区的样本库有 185,078 个文本块和 189,757 条向量记录，两者的统计单位不同。 |
| [`annotations/rag_annotations.jsonl`](data/annotations/rag_annotations.jsonl) | 每行记录一份课件媒体，包含文件路径、指纹、页码、所属招式、检索开关和复核状态。可按 `asset_id` 查某张图的来源。 |
| [`annotations/scoring_reference_annotations.jsonl`](data/annotations/scoring_reference_annotations.jsonl) | 预备势和二十四式共 25 组评分选材草稿，记录候选素材、观察重点与复核字段。当前均待教练复核，评分服务不会据此自动发布模板。 |
| [`annotations/太极素材标注工作簿.xlsx`](data/annotations/太极素材标注工作簿.xlsx) | 供人工整理与复核，含首批复核、问答标注、评分选材、评分要点、练习评分和拆帧索引。问答导入时读取 JSONL。 |

[独立图片](data/images/)和本地 `data/video/` 目录按文件扫描。这些文件可用于检索，文件名本身不能证明人物身份、招式或示范质量。

| `data/` 下的文件 | 检索用途 |
| --- | --- |
| [`images/Tai Chi in a park.JPG`](data/images/Tai%20Chi%20in%20a%20park.JPG) | 以公园太极练习命名的独立照片，用作图片检索候选。 |
| [`images/'TAI-CHI' exercises performed early mornings in Malacca(25-10-07 Thursday).JPG`](data/images/'TAI-CHI'%20exercises%20performed%20early%20mornings%20in%20Malacca%2825-10-07%20Thursday%29.JPG) | 以马六甲晨练命名的独立照片，可按文件名或图像内容查找。 |
| [`images/2007-05-12 Banyan tree in the campus of National Cheng Kung University.jpg`](data/images/2007-05-12%20Banyan%20tree%20in%20the%20campus%20of%20National%20Cheng%20Kung%20University.jpg) | 以校园榕树场景命名的素材，与课件中的招式定格分开索引。 |
| [`images/Alex Mieza.jpg`](data/images/Alex%20Mieza.jpg) | 独立 JPG 素材，保留原文件名参与图片检索。 |
| `video/*.mp4` | 本地 MP4 样片，索引抽帧及对应时间，命中后可跳转到原视频。 |
| `video/*.wmv` | 资料目录中的 WMV 文件。问答抽帧支持该格式，练习评分接口不接受 WMV。 |

[images/previews/](data/images/previews/) 下还有 86 张 JPG 预览图。三组文件名为 `Image result for Tai Chi-<编号>.jpg`（27 张）、`Image result for 太极拳-<编号>.jpg`（30 张）和 `太极拳-<编号>.jpg`（29 张）。每个编号区分一张独立图片，扫描资料目录时也会包含这个子目录。

### 课件素材编号

[原始媒体](data/TaiChi/media/original/)共有 199 个文件。标注清单中有 167 张真人定格、2 个真人分步动图和 25 个多视角模型动画可参与动作检索。下表中的数字是文件名里的 `N`，点击可打开 `imageN.png`、`imageN.jpeg` 或 `imageN.GIF`。页码表示原始媒体出现的课件页。动图 9 和 10 是真人分步演示，其余表内动图为模型动画。

[拆帧目录](data/TaiChi/media/frames/)按 `imageN/frame_0000.png` 起连续编号，共 27 个子目录、698 帧。点击表中的帧数即可进入对应目录。例如，第十式云手的 [image110.GIF](data/TaiChi/media/original/image110.GIF) 在第 26 页，对应 `image110/frame_0000.png` 至 `image110/frame_0033.png`。帧号表示动图中的顺序，练习报告使用的时间则来自各自的原视频。

| 式序 | 招式 | 课件页 | 真人定格编号 | 动图编号与拆帧 |
| --- | --- | --- | --- | --- |
| — | 预备势 | 4 | [4](data/TaiChi/media/original/image4.png) | — |
| 1 | 起势 | 5 | [5](data/TaiChi/media/original/image5.jpeg)、[6](data/TaiChi/media/original/image6.jpeg)、[7](data/TaiChi/media/original/image7.jpeg) | [8](data/TaiChi/media/original/image8.GIF)（[22 帧](data/TaiChi/media/frames/image8/)） |
| 2 | 左右野马分鬃 | 6–7 | [11](data/TaiChi/media/original/image11.jpeg)、[12](data/TaiChi/media/original/image12.jpeg)、[13](data/TaiChi/media/original/image13.jpeg)、[14](data/TaiChi/media/original/image14.jpeg)、[15](data/TaiChi/media/original/image15.jpeg)、[16](data/TaiChi/media/original/image16.jpeg)、[17](data/TaiChi/media/original/image17.jpeg)、[18](data/TaiChi/media/original/image18.jpeg) | [9](data/TaiChi/media/original/image9.GIF)（[4 帧](data/TaiChi/media/frames/image9/)）、[10](data/TaiChi/media/original/image10.GIF)（[3 帧](data/TaiChi/media/frames/image10/)）、[19](data/TaiChi/media/original/image19.GIF)（[30 帧](data/TaiChi/media/frames/image19/)） |
| 3 | 白鹤亮翅 | 8 | [20](data/TaiChi/media/original/image20.jpeg)、[22](data/TaiChi/media/original/image22.jpeg)、[23](data/TaiChi/media/original/image23.jpeg) | [21](data/TaiChi/media/original/image21.GIF)（[18 帧](data/TaiChi/media/frames/image21/)） |
| 4 | 左右搂膝拗步 | 9–11 | [24](data/TaiChi/media/original/image24.jpeg)、[25](data/TaiChi/media/original/image25.jpeg)、[26](data/TaiChi/media/original/image26.jpeg)、[27](data/TaiChi/media/original/image27.png)、[28](data/TaiChi/media/original/image28.png)、[29](data/TaiChi/media/original/image29.png)、[30](data/TaiChi/media/original/image30.png)、[31](data/TaiChi/media/original/image31.png)、[32](data/TaiChi/media/original/image32.png)、[33](data/TaiChi/media/original/image33.png)、[34](data/TaiChi/media/original/image34.png)、[35](data/TaiChi/media/original/image35.png)、[36](data/TaiChi/media/original/image36.png)、[37](data/TaiChi/media/original/image37.png)、[38](data/TaiChi/media/original/image38.png) | [39](data/TaiChi/media/original/image39.GIF)（[31 帧](data/TaiChi/media/frames/image39/)）、[40](data/TaiChi/media/original/image40.GIF)（[24 帧](data/TaiChi/media/frames/image40/)） |
| 5 | 手挥琵琶 | 12 | [41](data/TaiChi/media/original/image41.jpeg)、[42](data/TaiChi/media/original/image42.png)、[43](data/TaiChi/media/original/image43.png) | [44](data/TaiChi/media/original/image44.GIF)（[10 帧](data/TaiChi/media/frames/image44/)） |
| 6 | 左右倒卷肱 | 13–15 | [45](data/TaiChi/media/original/image45.png)、[46](data/TaiChi/media/original/image46.png)、[47](data/TaiChi/media/original/image47.png)、[48](data/TaiChi/media/original/image48.png)、[49](data/TaiChi/media/original/image49.png)、[50](data/TaiChi/media/original/image50.png)、[51](data/TaiChi/media/original/image51.png)、[52](data/TaiChi/media/original/image52.png)、[53](data/TaiChi/media/original/image53.png)、[54](data/TaiChi/media/original/image54.png)、[55](data/TaiChi/media/original/image55.png)、[56](data/TaiChi/media/original/image56.png)、[57](data/TaiChi/media/original/image57.png)、[58](data/TaiChi/media/original/image58.jpeg) | [59](data/TaiChi/media/original/image59.GIF)（[23 帧](data/TaiChi/media/frames/image59/)） |
| 7 | 左揽雀尾 | 16–18 | [60](data/TaiChi/media/original/image60.png)、[61](data/TaiChi/media/original/image61.png)、[62](data/TaiChi/media/original/image62.png)、[63](data/TaiChi/media/original/image63.png)、[64](data/TaiChi/media/original/image64.png)、[65](data/TaiChi/media/original/image65.png)、[66](data/TaiChi/media/original/image66.png)、[67](data/TaiChi/media/original/image67.png)、[68](data/TaiChi/media/original/image68.png)、[69](data/TaiChi/media/original/image69.png)、[70](data/TaiChi/media/original/image70.png)、[71](data/TaiChi/media/original/image71.jpeg)、[72](data/TaiChi/media/original/image72.jpeg) | [73](data/TaiChi/media/original/image73.GIF)（[67 帧](data/TaiChi/media/frames/image73/)） |
| 8 | 右揽雀尾 | 19–21 | [74](data/TaiChi/media/original/image74.jpeg)、[75](data/TaiChi/media/original/image75.jpeg)、[76](data/TaiChi/media/original/image76.jpeg)、[77](data/TaiChi/media/original/image77.jpeg)、[78](data/TaiChi/media/original/image78.png)、[79](data/TaiChi/media/original/image79.png)、[80](data/TaiChi/media/original/image80.png)、[81](data/TaiChi/media/original/image81.png)、[82](data/TaiChi/media/original/image82.png)、[83](data/TaiChi/media/original/image83.png)、[84](data/TaiChi/media/original/image84.png)、[85](data/TaiChi/media/original/image85.png)、[86](data/TaiChi/media/original/image86.png)、[87](data/TaiChi/media/original/image87.png) | [88](data/TaiChi/media/original/image88.GIF)（[50 帧](data/TaiChi/media/frames/image88/)） |
| 9 | 单鞭 | 22–23 | [89](data/TaiChi/media/original/image89.png)、[90](data/TaiChi/media/original/image90.png)、[91](data/TaiChi/media/original/image91.png)、[92](data/TaiChi/media/original/image92.png)、[93](data/TaiChi/media/original/image93.jpeg) | [94](data/TaiChi/media/original/image94.GIF)（[31 帧](data/TaiChi/media/frames/image94/)） |
| 10 | 云手 | 24–26 | [95](data/TaiChi/media/original/image95.png)、[96](data/TaiChi/media/original/image96.png)、[97](data/TaiChi/media/original/image97.png)、[98](data/TaiChi/media/original/image98.png)、[99](data/TaiChi/media/original/image99.png)、[100](data/TaiChi/media/original/image100.png)、[101](data/TaiChi/media/original/image101.png)、[102](data/TaiChi/media/original/image102.png)、[103](data/TaiChi/media/original/image103.png)、[104](data/TaiChi/media/original/image104.png)、[105](data/TaiChi/media/original/image105.png)、[106](data/TaiChi/media/original/image106.png)、[107](data/TaiChi/media/original/image107.png)、[108](data/TaiChi/media/original/image108.png)、[109](data/TaiChi/media/original/image109.png) | [110](data/TaiChi/media/original/image110.GIF)（[34 帧](data/TaiChi/media/frames/image110/)） |
| 11 | 单鞭 | 27 | [111](data/TaiChi/media/original/image111.png)、[112](data/TaiChi/media/original/image112.png)、[113](data/TaiChi/media/original/image113.png)、[114](data/TaiChi/media/original/image114.png) | — |
| 12 | 高探马 | 28 | [115](data/TaiChi/media/original/image115.png)、[116](data/TaiChi/media/original/image116.png) | [117](data/TaiChi/media/original/image117.GIF)（[17 帧](data/TaiChi/media/frames/image117/)） |
| 13 | 右蹬脚 | 29–30 | [118](data/TaiChi/media/original/image118.png)、[119](data/TaiChi/media/original/image119.png)、[120](data/TaiChi/media/original/image120.png)、[121](data/TaiChi/media/original/image121.png)、[122](data/TaiChi/media/original/image122.png)、[123](data/TaiChi/media/original/image123.png) | [124](data/TaiChi/media/original/image124.GIF)（[33 帧](data/TaiChi/media/frames/image124/)） |
| 14 | 双峰贯耳 | 31 | [125](data/TaiChi/media/original/image125.png)、[126](data/TaiChi/media/original/image126.png)、[127](data/TaiChi/media/original/image127.png)、[128](data/TaiChi/media/original/image128.png) | [129](data/TaiChi/media/original/image129.GIF)（[29 帧](data/TaiChi/media/frames/image129/)） |
| 15 | 转身左蹬脚 | 32–33 | [130](data/TaiChi/media/original/image130.png)、[131](data/TaiChi/media/original/image131.png)、[132](data/TaiChi/media/original/image132.png)、[133](data/TaiChi/media/original/image133.png)、[134](data/TaiChi/media/original/image134.png)、[135](data/TaiChi/media/original/image135.png)、[136](data/TaiChi/media/original/image136.png) | [137](data/TaiChi/media/original/image137.GIF)（[23 帧](data/TaiChi/media/frames/image137/)） |
| 16 | 左下势独立 | 34–35 | [138](data/TaiChi/media/original/image138.png)、[139](data/TaiChi/media/original/image139.png)、[140](data/TaiChi/media/original/image140.png)、[141](data/TaiChi/media/original/image141.png)、[142](data/TaiChi/media/original/image142.png)、[143](data/TaiChi/media/original/image143.png) | [144](data/TaiChi/media/original/image144.GIF)（[33 帧](data/TaiChi/media/frames/image144/)） |
| 17 | 右下势独立 | 36–37 | [145](data/TaiChi/media/original/image145.png)、[146](data/TaiChi/media/original/image146.png)、[147](data/TaiChi/media/original/image147.png)、[148](data/TaiChi/media/original/image148.png)、[149](data/TaiChi/media/original/image149.png)、[150](data/TaiChi/media/original/image150.png)、[151](data/TaiChi/media/original/image151.png) | [152](data/TaiChi/media/original/image152.GIF)（[33 帧](data/TaiChi/media/frames/image152/)） |
| 18 | 左右穿梭 | 38–39 | [153](data/TaiChi/media/original/image153.png)、[154](data/TaiChi/media/original/image154.png)、[155](data/TaiChi/media/original/image155.png)、[156](data/TaiChi/media/original/image156.png)、[157](data/TaiChi/media/original/image157.png)、[158](data/TaiChi/media/original/image158.png)、[160](data/TaiChi/media/original/image160.png)、[161](data/TaiChi/media/original/image161.png)、[162](data/TaiChi/media/original/image162.png) | [159](data/TaiChi/media/original/image159.GIF)（[23 帧](data/TaiChi/media/frames/image159/)）、[163](data/TaiChi/media/original/image163.GIF)（[15 帧](data/TaiChi/media/frames/image163/)） |
| 19 | 海底针 | 40 | [164](data/TaiChi/media/original/image164.png)、[165](data/TaiChi/media/original/image165.png)、[166](data/TaiChi/media/original/image166.png) | [167](data/TaiChi/media/original/image167.GIF)（[30 帧](data/TaiChi/media/frames/image167/)） |
| 20 | 闪通臂 | 41 | [168](data/TaiChi/media/original/image168.png)、[169](data/TaiChi/media/original/image169.png)、[170](data/TaiChi/media/original/image170.png) | [171](data/TaiChi/media/original/image171.GIF)（[17 帧](data/TaiChi/media/frames/image171/)） |
| 21 | 转身搬拦捶 | 42–44 | [172](data/TaiChi/media/original/image172.png)、[173](data/TaiChi/media/original/image173.png)、[174](data/TaiChi/media/original/image174.png)、[175](data/TaiChi/media/original/image175.png)、[176](data/TaiChi/media/original/image176.png)、[177](data/TaiChi/media/original/image177.png)、[178](data/TaiChi/media/original/image178.png)、[179](data/TaiChi/media/original/image179.png)、[180](data/TaiChi/media/original/image180.png) | [181](data/TaiChi/media/original/image181.GIF)（[41 帧](data/TaiChi/media/frames/image181/)） |
| 22 | 如封似闭 | 45–46 | [182](data/TaiChi/media/original/image182.png)、[183](data/TaiChi/media/original/image183.png)、[184](data/TaiChi/media/original/image184.png)、[185](data/TaiChi/media/original/image185.png)、[186](data/TaiChi/media/original/image186.png)、[187](data/TaiChi/media/original/image187.png) | [188](data/TaiChi/media/original/image188.GIF)（[17 帧](data/TaiChi/media/frames/image188/)） |
| 23 | 十字手 | 47–48 | [189](data/TaiChi/media/original/image189.jpeg)、[190](data/TaiChi/media/original/image190.png)、[191](data/TaiChi/media/original/image191.jpeg)、[192](data/TaiChi/media/original/image192.jpeg) | [193](data/TaiChi/media/original/image193.GIF)（[25 帧](data/TaiChi/media/frames/image193/)） |
| 24 | 收势 | 49 | [194](data/TaiChi/media/original/image194.png)、[195](data/TaiChi/media/original/image195.png)、[196](data/TaiChi/media/original/image196.png) | [197](data/TaiChi/media/original/image197.GIF)（[15 帧](data/TaiChi/media/frames/image197/)） |

另外 5 个文件是课件背景、封面、影视片段、图案和音频，标注清单已将它们排除在动作检索之外。

要核对某一张图的用途，可以把下面的 `image110` 换成任意素材编号。`source.media_pages` 表示实际使用页，`course_section` 表示所属招式，未复核的 `phase_draft` 仅供整理素材时参考。

```powershell
$asset = Get-Content -LiteralPath data/annotations/rag_annotations.jsonl -Encoding UTF8 |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Where-Object { $_.asset_id -eq 'image110' }
$asset | Select-Object path, media_role, course_section, review_status
$asset.source.media_pages
```

### 模型文件

评分需要选择一种姿态后端。问答可以单独运行，各检索模型只影响对应的检索步骤。下表使用默认项目路径。Ollama 自行管理 `qwen3-vl:4b`，它的文件位置由 Ollama 决定。

| 模型文件 | 谁在用 | 缺少时如何处理 |
| --- | --- | --- |
| `models/yolox_tiny.onnx` | RTMW 推理前的人体检测器，找出人所在的边界框 | 与下一项一起由 `python app.py models` 准备 |
| `models/rtmw.onnx` | 在人体框内预测关节，供评分和问答姿态匹配使用 | 自动选择评分后端时可退到已安装的 MediaPipe。问答跳过 RTMW 肢段比对 |
| `models/pose_landmarker_lite.task` | 选用 `mediapipe_lite` 时的可选模型包 | `python app.py lite-model` 下载，常规 MediaPipe 路径无需此文件 |
| `models/clip-vit-b-32-laion2b.safetensors` | OpenCLIP 把图片、视频帧与检索词编码到同一向量空间 | 可用 `SMA_RAG_CLIP_WEIGHTS` 指定本地文件。缺少时按画面基础特征、描述或文件名检索 |
| `models/hub/models--BAAI--bge-m3/snapshots/<版本>/pytorch_model.bin` | BGE-M3 对问题编码，配合文献库的已有向量做近邻检索 | `python app.py rag prepare-bge` 按文本库中记录的版本准备并校验 |
| `models/hub/models--BAAI--bge-reranker-v2-m3/snapshots/<版本>/model.safetensors` | 给问题与候选课件页或文段的相关性打分 | `python app.py rag prepare-reranker` 准备。缺少时保留原检索顺序 |

两个 `snapshots/<版本>/` 目录各自配有 `config.json`（网络结构）、`tokenizer.json`（分词器）、`tokenizer_config.json`（分词参数）、`sentencepiece.bpe.model`（子词模型）和 `special_tokens_map.json`（特殊符号映射）。复制离线权重时应保留同一版本的配套文件。`SMA_MODELS` 控制姿态模型目录，文本和图像检索权重的路径见[资料目录与模型配置](#资料目录与模型配置)。

### 演示成品

以下成品可独立查看。正常启动、索引和评分都从源码与工作区读取所需数据。重新索引后如需分享最新的图谱，按[课件图谱与本地重排](#课件图谱与本地重排)重新导出 HTML。

| `outputs/` 下的文件 | 内容 |
| --- | --- |
| [`taichi-knowledge-graph.html`](outputs/taichi-knowledge-graph.html) | 可离线搜索和浏览的图谱快照，内嵌编号招式、课件原文和配图预览。 |
| [`单鞭与云手-骨架演示.mp4`](outputs/单鞭与云手-骨架演示.mp4) | 展示单鞭、云手等连续动作的骨架回放，适合演示招式衔接。 |
| [`忽雷太极拳25式-动作定格对照.jpg`](outputs/忽雷太极拳25式-动作定格对照.jpg) | 忽雷太极拳二十五式的定格对照图。它与二十四式教学课件属于不同的资料。 |
| [`太极拳智能辅助训练系统-项目介绍.pptx`](outputs/太极拳智能辅助训练系统-项目介绍.pptx) | 13 页训练系统介绍，可编辑，侧重姿态识别、评分与跟练。 |
| [`太极拳智能辅助训练系统-项目介绍.pdf`](outputs/太极拳智能辅助训练系统-项目介绍.pdf) | 上述介绍的固定版式阅读稿。 |
| [`多模态RAG与动作评估系统-完整项目介绍.pptx`](outputs/多模态RAG与动作评估系统-完整项目介绍.pptx) | 23 页完整项目介绍，可编辑，覆盖问答检索、图谱和动作评估。 |
| [`多模态RAG与动作评估系统-完整项目介绍.pdf`](outputs/多模态RAG与动作评估系统-完整项目介绍.pdf) | 完整项目介绍的固定版式阅读稿。 |
| [`多模态RAG与动作评估系统-项目演示资料包.zip`](outputs/多模态RAG与动作评估系统-项目演示资料包.zip) | 含完整介绍的 PPTX 与 PDF、单鞭与云手骨架演示 MP4 和离线图谱 HTML。 |

### 运行数据

默认的 `runtime/` 同时保存评分和问答状态。**其中有上传原件、参考模板、会话和历史报告。** 需要迁移时，先停止服务，再一起备份原始资料、数据库和关联文件。原有模板可能记录本机文件路径，换目录后应核对参考是否可用。

| 默认路径 | 由谁读写，保存什么 |
| --- | --- |
| `runtime/sma.sqlite` | `Store` 与 `Jobs` 保存评分配置、视频元数据、任务、参考版本、报告关联、审核记录和性能采样。`benchmark` 从这里统计已有任务。 |
| `runtime/owners/<owner>/originals/<媒体ID>` | 评分服务保留的原始视频，使用内部编号作文件名。数据库记录其内容摘要、视频信息和来源。 |
| `runtime/owners/<owner>/assessments/<报告ID>/` | 一次练习的报告、对照图与索引。通过任务返回的 `assessment_id` 定位。 |
| `runtime/owners/<owner>/cache/<视频哈希>/` | 相同视频可共享的姿态、模板、对齐、评分和播放文件。参考版本也会引用这里的特征包。 |
| `runtime/rag/library.sqlite` | `Library` 保存媒体、帧、描述、图像向量、肢段方向和课件页。`ConversationMemory` 保存会话记忆，评分客户端记录已提交的任务。 |
| `runtime/rag/text-search.sqlite` | 文献 FTS5 全文检索表和源库版本信息。原文仍在 `data/bge-m3.sqlite3`。 |
| `runtime/rag/text-search.faiss` | 以原库行号为标识的文献向量近邻索引。图片向量从 `library.sqlite` 读入内存构建索引。 |
| `runtime/rag/uploads/<id>.<扩展名>` | 默认工作区的聊天附件。若指定了自定义 `--corpus`，资料库上传的文件也会保存在问答运行目录的 `uploads/` 下，由数据库的 `scope` 区分用途。 |
| `runtime/service.log`、`runtime/rag/ollama.log` | 前者记录评分任务的执行与异常，后者记录问答服务代为启动的本机 Ollama 进程输出。 |

### 报告与回放

例如，查“这次云手为什么只有片段分”时，先从 `GET /api/v1/tasks/{task_id}` 取得 `assessment_id`，再读 `GET /api/v1/assessments/{assessment_id}`。先看 `score_status` 和 `reason`，然后核对 `taichi.phases`、参考动作覆盖及偏差区间。自动识别返回 `no_match` 时，原因在任务响应中。

| 所在目录 | 文件 | 核对内容 |
| --- | --- | --- |
| 报告目录 | `report.json` | 评分状态、分项、事件、参考版本、配置和导出状态。`score=null` 表示没有可发布的整段分，不能按零分解读。 |
| 报告目录 | `paired-frames-*/pairs.json`、`<序号>-practice.jpg`、`<序号>-reference.jpg` | 首次请求对照时按需生成。清单记录同一关节对应的两段原片时间，两张图分别是练习和参考。 |
| 视频缓存目录 | `pose-*.npz`、`pose-*.json` | 前者保存坐标、有效性、置信度和时间轴，后者记录模型、关节顺序、坐标系和旋转信息。 |
| 视频缓存目录 | `people-*.npz`、`skeleton-*.mp4` | 多人观测序列和全片骨架回放，便于排查遮挡与跟踪中断。 |
| 视频缓存目录 | `features-*.npz`、`taichi-*.npz`、`squat-*.json` | 通用特征、太极分阶段模板、深蹲参考范围。实际生成的类型由动作和配置决定。 |
| 视频缓存目录 | `features-*.motion.npz`、`visual-*.npz` | 前者供多通道试评使用，后者供独立的画面运动辅助比对使用。 |
| 视频缓存目录 | `alignment-*.npz`、`baseline-alignment-*.npz`、`score-*.json` | 可复用的帧对应路径、试评中的基线对齐和数值评分结果。 |
| 视频缓存目录 | `preview-*.mp4`、`render-*.mp4`、`*.webm` | 审核或回放片段、带标注的练习视频，以及按需生成的 WebM 兼容副本。 |

[返回项目概览](#项目概览) · [返回逐文件说明](#逐文件说明)
