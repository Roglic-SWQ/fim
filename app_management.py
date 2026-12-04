"""Streamlit screens available from the maintenance entry."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from app_i18n import get_language, translate as _t
from app_library import delete_knowledge_base, delete_video, list_knowledge_bases, list_videos, save_video
from app_videos import video_library_dir


def _flash() -> None:
    message = st.session_state.pop('management_notice', None)
    if message:
        st.success(_t(message))


def render_knowledge_catalog(root: Path, on_change) -> None:
    _flash()
    items = list_knowledge_bases(root / 'output')
    if not items:
        st.info(_t('暂无知识库，请在下方上传文档构建。'))
        return
    st.dataframe([
        {_t('知识库'): item['name'], _t('状态'): _t('可检索' if item['ready'] else '待完成构建')}
        for item in items
    ], hide_index=True, width='stretch')
    with st.expander(_t('删除知识库')):
        name = st.selectbox(_t('选择要删除的知识库'), [v['name'] for v in items], key='delete_kb_name')
        st.caption(_t('删除后将从检索列表移除。关联视频保留，可在视频参考管理中单独删除。'))
        confirmed = st.checkbox(_t('确认删除所选知识库'), key='confirm_delete_kb_' + name)
        if st.button(_t('删除知识库'), key='delete_kb', disabled=not confirmed):
            try:
                delete_knowledge_base(root / 'output', root / 'docs/uploads', name)
                on_change()
                st.session_state['management_notice'] = '知识库已删除。'
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(_t('操作失败：{0}').format(_t(str(exc))))


def render_video_management(document_names: list[str]) -> None:
    _flash()
    directory = video_library_dir()
    st.caption(_t('将视频关联到知识库和故障码，用户查询时会显示对应参考。'))
    with st.form('video_upload_form', clear_on_submit=False):
        file = st.file_uploader(_t('选择视频文件'), type=['mp4', 'webm', 'mov', 'm4v'], key='video_uploader')
        knowledge_base = st.selectbox(_t('关联知识库'), document_names, key='video_kb', disabled=not document_names)
        fault_code = st.text_input(_t('关联故障码'), placeholder='251-020-31', key='video_code')
        title = st.text_input(_t('视频标题'), key='video_title')
        scope = st.text_area(_t('适用范围与说明（选填）'), key='video_scope')
        source = st.text_input(_t('来源链接（选填）'), key='video_source')
        submitted = st.form_submit_button(_t('上传视频参考'), type='primary', disabled=not document_names)
        if submitted:
            if file is None:
                st.error(_t('请先选择视频文件。'))
            elif knowledge_base not in document_names:
                st.error(_t('请选择知识库。'))
            else:
                try:
                    save_video(directory, original_name=file.name, content=file.getvalue(),
                               knowledge_base=knowledge_base, fault_code=fault_code, title=title,
                               scope=scope, source_page=source)
                    st.session_state['management_notice'] = '视频已上传并关联故障码。'
                    st.rerun()
                except (OSError, ValueError) as exc:
                    st.error(_t('操作失败：{0}').format(_t(str(exc))))
    if not document_names:
        st.info(_t('请先构建知识库，再关联视频。'))

    st.subheader(_t('已有视频参考'))
    try:
        items = list_videos(directory)
    except (OSError, ValueError) as exc:
        st.error(_t('操作失败：{0}').format(_t(str(exc))))
        return
    if not items:
        st.info(_t('暂无视频参考。'))
        return
    st.dataframe([
        {_t('视频标题'): item.get('title_zh' if get_language() == 'zh' else 'title') or item.get('title') or item['filename'],
         _t('知识库'): item.get('knowledge_base') or _t('通用参考'),
         _t('故障码'): ', '.join(item.get('fault_codes') or [item.get('fault_code', '')]),
         _t('大小（MB）'): round(item['size_bytes'] / 1024**2, 2)}
        for item in items
    ], hide_index=True, width='stretch')
    names = [v['filename'] for v in items]
    selected = st.selectbox(_t('选择视频'), names, key='managed_video')
    item = next(v for v in items if v['filename'] == selected)
    with st.expander(_t('预览视频')):
        st.video(str(directory / selected))
        if item.get('scope'):
            st.caption(_t(item['scope']))
    confirm_key = 'confirm_delete_video_' + selected
    confirmed = st.checkbox(_t('确认删除所选视频'), key=confirm_key)
    if st.button(_t('删除视频参考'), key='delete_video', disabled=not confirmed):
        try:
            delete_video(directory, selected)
            st.session_state['management_notice'] = '视频已删除。'
            st.rerun()
        except (OSError, ValueError) as exc:
            st.error(_t('操作失败：{0}').format(_t(str(exc))))
