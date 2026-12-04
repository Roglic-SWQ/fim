"""Chinese/English UI strings. Internal routes and document text stay unchanged."""
from __future__ import annotations

import streamlit as st

EN = {
    'FIM维修手册助手': 'FIM Maintenance Manual Assistant',
    '选择工作空间，开始探索维修手册。': 'Choose a workspace to explore your maintenance manuals.',
    '知识图谱': 'Knowledge Graph',
    '文本chunk': 'Text Chunks',
    '智能问答、知识图谱与手册管理': 'Intelligent Q&A, knowledge graphs and manual management',
    '文本chunk手册管理': 'Text chunks and manual management',
    '返回入口': 'Back to Home',
    '文本片段工作空间': 'Text chunk workspace',
    '文本chunk功能待接入。你可以返回入口，进入知识图谱工作台。': 'The text chunk workspace is coming soon. Return home to open the knowledge graph workspace.',
    '面向飞机维修手册的检索、排故与图谱分析工作台。': 'Search, troubleshooting and graph analysis for aircraft maintenance manuals.',
    '工作区': 'Workspace',
    '工作区导航': 'Workspace navigation',
    '智能问答': 'Intelligent Q&A',
    '上传与抽取': 'Upload & Extract',
    '配置信息': 'Configuration',
    '系统设置': 'System Settings',
    '模型服务': 'Model services',
    'LLM 模型': 'LLM model',
    'Embedding 模型': 'Embedding model',
    'Embedding 维度': 'Embedding dimensions',
    '知识库与检索': 'Knowledge base & retrieval',
    '当前问答文档': 'Active manual',
    '提取 Profile': 'Extraction profile',
    '当前仓库未包含 FIM 专用 prompt，已仅开放 default。': 'FIM-specific prompts are unavailable in this repository. Only the default profile is enabled.',
    '查询模式': 'Query mode',
    '回答速度': 'Response detail',
    '快速': 'Quick', '标准': 'Standard', '详细': 'Detailed',
    '图谱显示': 'Graph display',
    '图谱展示模式': 'Graph display mode',
    '关闭': 'Off', '证据子图': 'Evidence Subgraph', '全文图谱': 'Full Graph',
    '图高度 (px)': 'Graph height (px)',
    '最大显示节点数': 'Maximum displayed nodes',
    '节点基础大小': 'Base node size',
    '正在初始化 RAGAnything …': 'Initializing RAGAnything …',
    '加载图谱 …': 'Loading graph …',
    '当前手册：{0}': 'Current manual: {0}',
    '切换知识库 · {0}': 'Switch knowledge base · {0}',
    '选择问答知识库': 'Select a knowledge base',
    '请输入故障查询，例如：BCS Left Input Comparison Fault 的隔离流程是什么？': 'Ask about a fault, e.g. What is the isolation procedure for BCS Left Input Comparison Fault?',
    '🔍 检索证据子图': '🔍 Retrieved Evidence Subgraph',
    '🕸️ 图谱可视化': '🕸️ Graph Visualization',
    '快速图谱路径：未调用 LLM/API': 'Graph lookup: no LLM/API call required',
    '命中实体（金色）: {0} 个 | 含 1-hop 邻居展开': 'Matched entities (gold): {0} | Including 1-hop neighbors',
    '当前文档：{0}': 'Current document: {0}',
    '未能从图谱中定位证据节点': 'No evidence nodes were found in the graph.',
    '请在侧边栏填写 API Key': 'Enter an API key in the sidebar.',
    '正在检索知识库并生成回答 …': 'Searching the knowledge base and generating an answer …',
    '_（未检索到相关内容）_': '_(No relevant content found.)_',
    '（未检索到相关内容）': '(No relevant content found.)',
    '查询出错：{0}': 'Query failed: {0}',
    '错误详情': 'Error details',
    '清空对话': 'Clear Conversation',
    '未找到图谱文件：{0}/graph_chunk_entity_relation.graphml': 'Graph file not found: {0}/graph_chunk_entity_relation.graphml',
    '总节点数': 'Total nodes', '总边数': 'Total edges', '有向图': 'Directed graph',
    '是': 'Yes', '否': 'No',
    '当前图谱没有可展示的有效节点；旧的占位符节点已被过滤。': 'No valid nodes to display. Legacy placeholder nodes have been filtered out.',
    '按实体类型过滤（不选则显示全部）': 'Filter by entity type (leave empty to show all)',
    '搜索节点名（高亮显示）': 'Search node names (highlight matches)',
    '找到 {0} 个匹配节点（金色高亮）': 'Found {0} matching nodes (highlighted in gold)',
    '渲染图谱 …': 'Rendering graph …',
    '**颜色图例：**': '**Color legend:**',
    '步骤': 'Step', '故障': 'Fault', '组件': 'Component', '程序': 'Procedure', '结果': 'Result',
    '📊 度数最高的 20 个节点': '📊 Top 20 Nodes by Degree',
    '节点名': 'Node', '类型': 'Type', '度数': 'Degree',
    '上传、解析并管理 FIM 维修手册。': 'Upload, parse and manage FIM maintenance manuals.',
    '抽取结果会保存到 output/<文档名>/，不会覆盖已有 FIM-B 图谱。': 'Results are saved to output/<document-name>/ without overwriting the existing FIM-B graph.',
    '选择 PDF 文件': 'Choose a PDF file',
    '文档名称（用于输出目录和切换问答）': 'Document name (output folder and manual selection)',
    '建议使用英文、数字、下划线或短横线。': 'Use letters, numbers, underscores or hyphens.',
    '已存在知识图谱：{0} ({1} bytes)': 'Existing knowledge graph: {0} ({1} bytes)',
    '已存在 graphml，但 doc_status={0}，可能是失败时留下的半成品。': 'A GraphML file exists, but doc_status={0}. It may be an incomplete extraction.',
    ' 错误：{0}': ' Error: {0}',
    '建议先在终端使用 --resume-text-only 续跑入库；如果要从 PDF 重新解析，再勾选下面的强制重新抽取。': 'First try resuming ingestion with --resume-text-only in the terminal. To reparse the PDF, select forced re-extraction below.',
    '强制重新抽取到同名输出目录': 'Force re-extraction into the same output folder',
    '仅当已有 graphml 且 doc_status=processed 时，不勾选才会直接使用已有图谱。': 'The existing graph is reused only when GraphML exists, doc_status=processed and this option is unchecked.',
    '文档共 {0} 页（页码范围：0–{1}）': 'Document has {0} pages (page range: 0–{1})',
    '无法读取 PDF 页数：{0}': 'Unable to read the PDF page count: {0}',
    'MinerU 解析设备': 'MinerU parsing device',
    '两张 GPU 已分别运行 Qwen 和 BGE 时，建议使用 CPU 避免显存争用。': 'Use CPU parsing when Qwen and BGE already occupy the GPUs to avoid competing for GPU memory.',
    '起始页（从 0 开始）': 'Start page (0-based)',
    '结束页（包含该页）': 'End page (inclusive)',
    '开始抽取并建立知识图谱': 'Extract & Build Knowledge Graph',
    '请填写有效的文档名称。': 'Enter a valid document name.',
    '起始页不能大于结束页。': 'The start page must not exceed the end page.',
    '已存在知识图谱，未重复抽取：{0}': 'Existing graph reused without re-extraction: {0}',
    '请在左侧‘当前问答文档’中选择该文档，然后切换到‘智能问答’或‘知识图谱’。': 'Select this document under Active manual in the sidebar, then open Intelligent Q&A or Knowledge Graph.',
    '已有 graphml 但 doc_status={0}，这不是可用的完成图谱。请勾选强制重新抽取，或在终端执行 --resume-text-only 续跑入库。': 'GraphML exists but doc_status={0}; the graph is incomplete. Force re-extraction or resume ingestion with --resume-text-only in the terminal.',
    '正在抽取 {0}，模型处理可能需要几分钟 …': 'Extracting {0}. Model processing may take a few minutes …',
    '抽取完成：{0}': 'Extraction complete: {0}', '处理完成': 'Processing complete',
    '抽取失败，请查看下方日志。': 'Extraction failed. See the logs below.',
    '**RAGAnythingConfig 参数**': '**RAGAnythingConfig parameters**',
    '**可用 Prompt Keys**': '**Available prompt keys**',
    '**FIM 实体类型**': '**FIM entity types**',
    '**Profile 说明**': '**Extraction profiles**',
    '**已加载图谱** `{0}` - {1} 节点 / {2} 边': '**Loaded graph** `{0}` - {1} nodes / {2} edges',
    '实体类型分布': 'Entity Type Distribution', '实体类型': 'Entity type', '数量': 'Count',
    '图谱里没有可展示的有效节点': 'No valid graph nodes to display',
    '  ★ 命中': '  ★ Match',
    '视频参考：暂无与该故障码匹配的本地视频。': 'Video references: no local videos match this fault code.',
    '#### 视频参考': '#### Video References',
    '相关部件操作演示；具体适用机型和范围见视频说明。': 'Component operation demonstrations. See each video description for aircraft compatibility and scope.',
    '该视频文件已移除或不可访问。': 'This video file has been removed or is unavailable.',
    '暂时无法读取该视频文件。': 'This video file cannot be read at the moment.',
    '[查看视频来源]({0})': '[View video source]({0})',
}

EN.update({
    '### FIM维修手册助手': '### FIM Maintenance Manual Assistant',
    '故障查询、知识库与视频参考管理': 'Fault search, knowledge bases and reference videos',
    '智能问答、知识图谱、知识库与视频参考管理': 'Q&A, knowledge graphs, knowledge bases and reference videos',
    '\n| Profile | 实体类型 | 图方向 | 适用场景 |\n|---------|---------|--------|---------|\n| `default` | organization / person / geo / event / category | 无向 | 通用文档 |\n| `fim` | fault / step / component / procedure / ... | **有向** | 航空故障隔离手册 |\n        ':
        '\n| Profile | Entity types | Graph direction | Use case |\n|---------|---------|--------|---------|\n| `default` | organization / person / geo / event / category | Undirected | General documents |\n| `fim` | fault / step / component / procedure / ... | **Directed** | Aircraft fault isolation manuals |\n',
    '**边颜色：** <span style="color:#27ae60">■ YES</span>  <span style="color:#e74c3c">■ NO</span>  <span style="color:#2980b9">■ next</span>  <span style="color:#9b59b6">■ start</span>  <span style="color:#95a5a6">■ 其他</span>':
        '**Edge colors:** <span style="color:#27ae60">■ YES</span>  <span style="color:#e74c3c">■ NO</span>  <span style="color:#2980b9">■ next</span>  <span style="color:#9b59b6">■ start</span>  <span style="color:#95a5a6">■ Other</span>',
    '模拟机环境中的座椅位置调节操作参考，不是该故障码的维修教程。':
        'Seat positioning in a simulator. An operation reference, not a repair tutorial for this fault code.',
    '737-400来源的Weber座椅安装于模拟机后的操作参考；与手册中的737NG存在机型差异。':
        'Operation of a 737-400 Weber seat installed in a simulator. The aircraft variant differs from the 737NG covered by the manual.',
    '737 Space Bins装载与开合操作参考；属于特定行李架配置，不是锁扣故障诊断或维修教程。':
        '737 Space Bins loading and opening/closing demonstration. Applies to a specific bin configuration; not a latch troubleshooting or repair tutorial.',
})

EN.update({
    '用户查询': 'User Search', '维护人员': 'Maintenance', '维护管理': 'Maintenance',
    '返回角色选择': 'Back to Role Selection', '返回工作空间': 'Back to Workspaces',
    '当前身份：{0}': 'Current role: {0}',
    '知识库、知识图谱与视频参考管理': 'Manage knowledge bases, graphs and reference videos',
    '故障码检索与视频参考': 'Fault code search and reference videos',
    '文本chunk工作空间': 'Text chunk workspace',
    '文本chunk功能待接入。你可以返回工作空间，进入知识图谱。': 'The text chunk workspace is coming soon. Return to workspaces and open Knowledge Graph.',
    '### 维护管理': '### Maintenance',
    '选择入口，开始查询或维护知识库。': 'Choose an entry to search or manage knowledge bases.',
    '选择知识库，输入故障码，查看回答与视频参考': 'Select a knowledge base and enter a fault code to see answers and videos',
    '上传文档构建知识库，管理知识库与视频参考': 'Build knowledge bases from documents and manage reference videos',
    '知识库、文档和视频参考管理': 'Manage knowledge bases, documents and reference videos',
    '知识库管理': 'Knowledge Bases', '视频参考管理': 'Reference Videos',
    '故障码查询': 'Fault Code Search',
    '选择知识库并输入故障码，查看相关说明和视频参考。': 'Select a knowledge base and enter a fault code to view details and reference videos.',
    '暂无可检索的知识库，请联系维护人员上传文档并完成构建。': 'No searchable knowledge bases are available. Ask maintenance to upload and process a document.',
    '请输入故障码，例如：251-020-31': 'Enter a fault code, e.g. 251-020-31',
    '请输入有效的故障码，例如 251-020-31 或 710 010 51。': 'Enter a valid fault code, e.g. 251-020-31 or 710 010 51.',
    '模型服务尚未配置，请联系维护人员。': 'The model service is not configured. Contact maintenance.',
    '暂时无法完成查询，请稍后重试或联系维护人员。': 'The search could not be completed. Try again later or contact maintenance.',
    '上传文档构建知识库，或管理已有知识库。': 'Build a knowledge base from a document or manage existing knowledge bases.',
    '上传文档并构建知识库': 'Upload a Document & Build a Knowledge Base',
    '知识库': 'Knowledge base', '状态': 'Status', '可检索': 'Searchable', '待完成构建': 'Build incomplete',
    '暂无知识库，请在下方上传文档构建。': 'No knowledge bases yet. Upload a document below to build one.',
    '删除知识库': 'Delete Knowledge Base', '选择要删除的知识库': 'Select a knowledge base to delete',
    '确认删除所选知识库': 'Confirm deletion of the selected knowledge base',
    '删除后将从检索列表移除。关联视频保留，可在视频参考管理中单独删除。': 'Deletion removes the knowledge base from search. Associated videos remain available for separate deletion in Reference Videos.',
    '知识库已删除。': 'Knowledge base deleted.',
    '知识库构建完成，可切换到智能问答查询。': 'Knowledge base built. Open Intelligent Q&A to query it.',
    '将视频关联到知识库和故障码，用户查询时会显示对应参考。': 'Link each video to a knowledge base and fault code so it appears in matching searches.',
    '选择视频文件': 'Choose a video file', '关联知识库': 'Knowledge base', '关联故障码': 'Fault code',
    '视频标题': 'Video title', '适用范围与说明（选填）': 'Applicability and description (optional)',
    '来源链接（选填）': 'Source URL (optional)', '上传视频参考': 'Upload Reference Video',
    '请先选择视频文件。': 'Choose a video file first.', '请选择知识库。': 'Select a knowledge base.',
    '视频已上传并关联故障码。': 'Video uploaded and linked to the fault code.',
    '请先构建知识库，再关联视频。': 'Build a knowledge base before linking videos.',
    '已有视频参考': 'Reference Video Library', '暂无视频参考。': 'No reference videos yet.',
    '通用参考': 'General reference', '故障码': 'Fault code', '大小（MB）': 'Size (MB)',
    '选择视频': 'Select a video', '预览视频': 'Preview Video',
    '确认删除所选视频': 'Confirm deletion of the selected video', '删除视频参考': 'Delete Reference Video',
    '视频已删除。': 'Video deleted.', '操作失败：{0}': 'Operation failed: {0}',
    '无效的资源名称。': 'Invalid resource name.', '资源路径不在允许的目录中。': 'The resource is outside the managed directory.',
    '知识库不存在。': 'Knowledge base does not exist.', '视频元数据格式错误，请先检查 sources.json。': 'Video metadata is invalid. Check sources.json.',
    '不支持的视频格式。': 'Unsupported video format.', '请输入有效的故障码。': 'Enter a valid fault code.',
    '视频文件不能为空。': 'The video file must not be empty.', '来源链接须以 http:// 或 https:// 开头。': 'The source URL must start with http:// or https://.',
    '视频文件不存在。': 'Video file does not exist.',
})

_HTML_PARTS = ('FIM维修手册助手', '选择入口，开始查询或维护知识库。', '选择工作空间，开始探索维修手册。',
    '面向飞机维修手册的检索、排故与图谱分析工作台。', '文本chunk', '文本片段工作空间', '工作区')


def initialize_language() -> None:
    if st.session_state.get('ui_language') not in ('zh', 'en'):
        selected = st.query_params.get('lang', 'zh')
        st.session_state['ui_language'] = selected if selected in ('zh', 'en') else 'zh'


def get_language() -> str:
    return st.session_state.get('ui_language', 'zh')


def translate(text: str, language: str | None = None) -> str:
    if (language or get_language()) != 'en' or not isinstance(text, str):
        return text
    if text in EN:
        return EN[text]
    # HTML fragments contain only trusted static UI strings. Never translate document content.
    if '<div class="fim-' in text:
        for part in _HTML_PARTS:
            text = text.replace(part, EN[part])
    return text


def translated_options():
    language = get_language()
    return lambda text: translate(text, language=language)


def _change_language() -> None:
    st.session_state['ui_language'] = st.session_state['language_picker']
    st.query_params['lang'] = st.session_state['ui_language']


def render_language_selector() -> None:
    with st.container(key='language_switcher'):
        with st.popover('语言 / Language', icon=':material/translate:'):
            st.radio(
                '语言 / Language', ['zh', 'en'],
                index=0 if get_language() == 'zh' else 1,
                format_func=lambda code: {'zh': '中文', 'en': 'English'}[code],
                key='language_picker', on_change=_change_language,
                label_visibility='collapsed',
            )
