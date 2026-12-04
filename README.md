git# FIM 维修手册助手

基于 Streamlit、RAGAnything 和 LightRAG 的维修手册检索与问答应用。系统解析 PDF 手册，抽取实体和关系并建立知识图谱，用于故障查询、维修流程检索与参考资料管理。

主要功能：

- 智能问答：结合文档内容与知识图谱回答维修问题。
- 知识图谱：查看手册中的实体、关系及关联信息。
- 知识库管理：上传 PDF、执行解析和知识抽取、管理已有知识库。
- 视频参考管理：管理维修参考视频并关联故障编号。
- 中英文界面及模型服务配置。

## 1. 在当前服务器启动

当前项目目录为 `/mnt/data/LRJ/raganything`，已有 Python 环境位于 `/mnt/data/LRJ/fim`。在终端依次执行：

```bash
cd /mnt/data/LRJ/raganything
/mnt/data/LRJ/fim/bin/python -m streamlit run app.py --server.port 8512 --server.address 0.0.0.0
```

浏览器访问：

- 本机：`http://localhost:8512`
- 远程：`http://服务器IP:8512`（服务器需允许访问 8512 端口）

终端保持运行；按 `Ctrl+C` 停止应用。

以上命令启动网页界面。文档抽取和智能问答还需要可用的语言模型与向量模型服务，配置见下文。

## 2. 在新机器安装

需要 Python 3.10 或以上版本。以下命令以 Linux / Bash 为例：

```bash
git clone https://github.com/Roglic-SWQ/fim.git
cd fim
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install streamlit pyvis networkx python-dotenv openai
```

从项目根目录直接运行入口，无需先安装项目自身：

```bash
python -m streamlit run app.py --server.port 8512 --server.address 0.0.0.0
```

仓库只包含源码及必要配置，不包含模型权重、PDF 手册、已建立的知识库、视频和本地 `.env`。新机器需要另行准备这些资源。依赖目前没有锁定版本，上述安装流程尚未在全新环境验证。

## 3. 配置模型服务

系统使用 OpenAI 兼容接口，需要两个服务：

| 用途 | 默认模型名 | 默认服务地址 | 其他配置 |
| --- | --- | --- | --- |
| 语言模型 | `qwen2-vl-2b` | `http://127.0.0.1:8100/v1` | 用于知识抽取和回答生成 |
| 向量模型 | `bge-m3` | `http://127.0.0.1:8001/v1` | 默认向量维度为 `1024` |

进入应用工作区后，在侧边栏展开“系统设置”，填写 API Base URL、API Key、LLM 模型、Embedding Base URL、Embedding 模型及维度。模型名必须与服务端公布的名称一致，向量维度必须与模型实际输出一致。当前界面使用同一个 API Key 调用两类服务。

也可以在项目根目录创建 `.env`，预设接口地址和密钥：

```dotenv
CUSTOM_API_BASE_URL=http://127.0.0.1:8100/v1
CUSTOM_EMBEDDING_API_BASE_URL=http://127.0.0.1:8001/v1
CUSTOM_API_KEY=local
```

`local` 适用于按该密钥配置的本地服务；使用其他服务时填写其实际密钥。模型名称和向量维度在界面设置；当前入口没有从 `.env` 读取这些字段。修改 `.env` 后重启应用，不要将真实密钥提交到仓库。

### 使用现有服务器的本地模型

项目提供双 GPU 的 vLLM 启动脚本：

```bash
cd /mnt/data/LRJ/raganything
bash scripts/start_local_models.sh
```

脚本默认使用 GPU 0 部署 Qwen2-VL、GPU 1 部署 BGE-M3，并使用以下本机路径：

```text
Python 环境：/mnt/data/LRJ/fim/bin/activate
语言模型：/mnt/data/LRJ/Knowledge-Bridger-main/Qwen2-VL-2B-Instruct
向量模型：/mnt/data/LRJ/AgenticRAG-RL/models/bge-m3
```

运行前需确保模型已下载、环境中已安装与 GPU / CUDA 匹配的 vLLM，且端口未被其他服务占用。服务已经运行时，无需重复启动。

换机器部署时，可通过 `VENV`、`LLM_MODEL_PATH`、`EMBED_MODEL_PATH` 环境变量指定路径；脚本中的 `LD_LIBRARY_PATH` 也包含本机路径，需要按实际环境调整。启动后查看 `output/local_models/llm.log` 和 `output/local_models/embedding.log`，确认服务就绪再执行问答。

## 4. 导入手册并使用

1. 启动模型服务和 Streamlit 应用，进入工作区。
2. 在“系统设置”中确认模型接口、模型名与向量维度。
3. 在“知识库管理”中上传 PDF，设置解析页码、设备等参数并启动抽取。
4. 等待解析和入库完成，再选择该文档，进入“智能问答”或“知识图谱”。

PDF 解析使用 MinerU。首次解析前，需要准备其所需模型和运行环境；仅安装 Python 依赖并不代表解析模型已就绪。解析和抽取耗时取决于文档页数、设备及模型服务速度。

上传的手册保存在 `docs/uploads/`，处理结果保存在 `output/<文档名>/`，其中 `rag_storage/` 保存检索和图谱数据。已有知识库应使用与建库时一致的向量模型和维度；更换后应重新建立对应索引。

视频可以通过“视频参考管理”另行上传；没有视频不影响启动网页。

## 5. 常见问题

- **提示缺少 `streamlit` 或 `pyvis`**：使用启动应用的同一个 Python 执行 `python -m pip install streamlit pyvis`。当前服务器对应 `/mnt/data/LRJ/fim/bin/python -m pip install streamlit pyvis`。
- **模型连接失败**：确认模型服务已启动，接口地址、端口和密钥正确。`127.0.0.1` 指运行 Streamlit 的机器。
- **界面没有可选文档**：源码仓库不包含知识库，需要先上传 PDF 并完成抽取。
- **PDF 解析失败**：检查 MinerU 模型、设备设置、显存及页面显示的错误日志。
- **8512 端口被占用**：将启动命令中的 `--server.port 8512` 改为其他空闲端口。
- **远程打不开页面**：确认 Streamlit 正在运行，并检查服务器防火墙、安全组和端口转发配置。

## 6. 代码结构

```text
app.py                 Streamlit 主入口
app_i18n.py            界面翻译
app_evidence.py        故障证据与图谱问答逻辑
app_library.py         知识库与文件管理
app_management.py      管理界面
app_videos.py          视频参考与故障编号匹配
raganything/           文档解析、多模态处理及检索核心
examples/              文档处理示例与 FIM 抽取入口
scripts/               本地模型启动和图谱辅助脚本
tests/                 功能测试
requirements.txt       核心依赖
```

本项目基于 RAGAnything 和 LightRAG 开发，许可证见 `LICENSE`。
