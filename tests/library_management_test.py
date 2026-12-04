from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app_library import (delete_knowledge_base, delete_video, list_knowledge_bases,
                         list_videos, save_document_upload, save_video)
from app_videos import search_video_references

CHAPTER25 = 'Chapter_25_EquipmentFurnishings_layout'
CHAPTER71 = 'Chapter_71_Power_Plant'
ORIGINAL = Path('/mnt/data/LRJ/raganything')


class FileBytes(io.BytesIO):
    def __init__(self, content, name):
        super().__init__(content)
        self.name = name


class LibraryManagementTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / 'videos'

    def upload(self, knowledge_base=CHAPTER25):
        return save_video(self.library, original_name='seat.mp4', content=b'video-fixture',
                          knowledge_base=knowledge_base, fault_code='251 020 31', title='座椅演示')

    def test_video_upload_is_searchable_only_in_associated_knowledge_base(self):
        record = self.upload()
        with patch.dict(os.environ, {'FIM_VIDEO_LIBRARY_DIR': str(self.library)}):
            result = search_video_references('251-020-31', CHAPTER25)
            self.assertEqual([v['filename'] for v in result['videos']], [record['filename']])
            self.assertEqual(search_video_references('251-020-31', CHAPTER71)['videos'], [])
        self.assertEqual(list_videos(self.library)[0]['knowledge_base'], CHAPTER25)
        self.assertEqual((self.library / record['filename']).read_bytes(), b'video-fixture')

    def test_duplicate_uploads_preserve_both_files_and_old_metadata(self):
        first = self.upload()
        second = self.upload()
        self.assertNotEqual(first['filename'], second['filename'])
        self.assertEqual(len(list_videos(self.library)), 2)
        self.assertEqual(len(json.loads((self.library / 'sources.json').read_text())), 2)

    def test_delete_video_removes_match_and_metadata_but_preserves_other_video(self):
        first, second = self.upload(), self.upload()
        archive = delete_video(self.library, first['filename'])
        self.assertTrue((archive / first['filename']).is_file())
        self.assertFalse((self.library / first['filename']).exists())
        self.assertEqual([v['filename'] for v in list_videos(self.library)], [second['filename']])
        self.assertEqual([v['filename'] for v in json.loads((self.library / 'sources.json').read_text())], [second['filename']])

    def test_invalid_uploads_and_traversal_have_no_side_effects(self):
        for content, filename, code in [(b'', 'x.mp4', '251-020-31'), (b'x', 'x.txt', '251-020-31'), (b'x', 'x.mp4', 'bad')]:
            with self.assertRaises(ValueError):
                save_video(self.library, original_name=filename, content=content,
                           knowledge_base=CHAPTER25, fault_code=code, title='x')
        for name in ['../outside.mp4', '/outside.mp4', '.trash', '..\\outside.mp4']:
            with self.assertRaises(ValueError):
                delete_video(self.library, name)
        outside = self.root / 'outside.mp4'
        outside.write_bytes(b'outside')
        self.library.mkdir()
        (self.library / 'link.mp4').symlink_to(outside)
        self.assertEqual(list_videos(self.library), [])
        with self.assertRaises(ValueError):
            delete_video(self.library, 'link.mp4')
        self.assertTrue(outside.exists())

    def test_delete_knowledge_base_updates_catalog_and_keeps_other_resources(self):
        for name in ['manual', 'other']:
            storage = self.root / 'output' / name / 'rag_storage'
            storage.mkdir(parents=True)
            (storage / 'graph_chunk_entity_relation.graphml').write_text('fixture')
        uploads = self.root / 'docs/uploads'
        uploads.mkdir(parents=True)
        (uploads / 'manual.pdf').write_bytes(b'pdf-fixture')
        self.upload('manual')
        archive = delete_knowledge_base(self.root / 'output', uploads, 'manual')
        self.assertTrue((archive / 'manual.pdf').exists())
        self.assertEqual([v['name'] for v in list_knowledge_bases(self.root / 'output')], ['other'])
        self.assertEqual(len(list_videos(self.library)), 1)
        with self.assertRaises(ValueError):
            delete_knowledge_base(self.root / 'output', uploads, '../other')

    def test_upload_document_rejects_existing_symlink_before_writing(self):
        (self.root / 'output').mkdir()
        outside = self.root / 'outside'
        outside.mkdir()
        (self.root / 'output/manual').symlink_to(outside)
        with self.assertRaises(ValueError):
            save_document_upload(self.root, 'manual', b'%PDF')
        self.assertEqual(list(outside.iterdir()), [])

    def test_failed_build_is_managed_but_not_offered_for_user_queries(self):
        storage = self.root / 'output/failed/rag_storage'
        storage.mkdir(parents=True)
        (storage / 'graph_chunk_entity_relation.graphml').write_text('partial')
        (storage / 'kv_store_doc_status.json').write_text(json.dumps({'doc': {'status': 'failed'}}))
        self.assertEqual(list_knowledge_bases(self.root / 'output', ready_only=True), [])
        self.assertEqual(list_knowledge_bases(self.root / 'output')[0]['ready'], False)


class UnifiedWorkspaceUITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copy2(ROOT / 'app.py', self.root / 'app.py')
        from scripts.seed_chapter25_graph_qa import SOURCE_MARKDOWN, seed_chapter25_faults
        for name in [CHAPTER25, CHAPTER71]:
            original = ORIGINAL / 'output' / name
            directory = self.root / 'output' / name / 'rag_storage'
            directory.mkdir(parents=True)
            graph = nx.read_graphml(original / 'rag_storage/graph_chunk_entity_relation.graphml')
            if name == CHAPTER25:
                seed_chapter25_faults(graph, (original / SOURCE_MARKDOWN).read_text())
            nx.write_graphml(graph, directory / 'graph_chunk_entity_relation.graphml')
            chunks = original / 'rag_storage/kv_store_text_chunks.json'
            if chunks.exists():
                shutil.copy2(chunks, directory / chunks.name)
        self.library = self.root / 'videos'
        save_video(self.library, original_name='demo.mp4', content=b'fixture',
                   knowledge_base=CHAPTER25, fault_code='251-020-31', title='座椅操作演示')
        self.env = patch.dict(os.environ, {'FIM_VIDEO_LIBRARY_DIR': str(self.library)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def app(self, page='智能问答', language='zh'):
        from streamlit.testing.v1 import AppTest
        ui = AppTest.from_file(self.root / 'app.py', default_timeout=40)
        ui.query_params['lang'] = language
        ui.query_params['workspace'] = 'graph'
        ui.session_state['active_page'] = page
        ui.run()
        self.healthy(ui)
        return ui

    def healthy(self, ui):
        self.assertFalse(ui.exception, [v.message for v in ui.exception])

    def test_select_knowledge_base_and_query_then_access_management(self):
        ui = self.app()
        self.assertEqual(ui.selectbox(key='qa_document_selector').options, [CHAPTER25, CHAPTER71])
        self.assertTrue(ui.text_input)
        self.assertEqual(ui.radio(key='active_page').options, ['智能问答', '知识图谱', '知识库管理', '视频参考管理', '配置信息'])
        self.assertFalse(ui.get('file_uploader'))
        ui.chat_input[0].set_value('251-020-31').run()
        self.healthy(ui)
        self.assertIn('机长座椅水平调节异常', ui.session_state['messages'][-1]['content'])
        self.assertEqual(len(ui.get('video')), 1)
        ui.selectbox(key='qa_document_selector').set_value(CHAPTER71).run()
        self.assertEqual(ui.session_state['messages'], [])
        ui.chat_input[0].set_value('710 010 51').run()
        self.healthy(ui)
        self.assertIn('71-05 TASK 801', ui.session_state['messages'][-1]['content'])
        self.assertEqual(len(ui.get('video')), 0)
        ui.radio(key='active_page').set_value('知识库管理').run()
        self.assertTrue(ui.get('file_uploader'))
        self.assertEqual(ui.session_state['active_page'], '知识库管理')

    def test_invalid_code_does_not_call_model(self):
        ui = self.app()
        with patch('lightrag.LightRAG') as model:
            ui.chat_input[0].set_value('你好').run()
            self.healthy(ui)
            model.assert_not_called()
            self.assertTrue(any('有效的故障码' in v.value for v in ui.warning))

    def test_delete_is_confirmed_then_disappears_from_query_selector(self):
        ui = self.app('知识库管理')
        self.assertTrue(ui.button(key='delete_kb').disabled)
        ui.checkbox(key='confirm_delete_kb_' + CHAPTER25).check().run()
        ui.button(key='delete_kb').click().run()
        self.healthy(ui)
        self.assertFalse((self.root / 'output' / CHAPTER25).exists())
        self.assertTrue((self.root / 'output/.trash').is_dir())
        ui.button(key='graph_back_to_home').click().run()
        ui.button(key='enter_graph_workspace').click().run()
        self.assertEqual(ui.selectbox(key='qa_document_selector').options, [CHAPTER71])

    def test_empty_library_has_no_fake_entry_and_management_still_works(self):
        shutil.rmtree(self.root / 'output')
        ui = self.app()
        self.assertFalse(any(s.key == 'qa_document_selector' for s in ui.selectbox))
        self.assertEqual(ui.selectbox(key='sidebar_document_selector').options, [])
        self.assertTrue(any('暂无可检索' in i.value for i in ui.info))
        ui.button(key='graph_back_to_home').click().run()
        ui.button(key='enter_graph_workspace').click().run()
        ui.radio(key='active_page').set_value('知识库管理').run()
        self.healthy(ui)
        self.assertTrue(ui.get('file_uploader'))
        ui.radio(key='active_page').set_value('视频参考管理').run()
        self.healthy(ui)
        self.assertTrue(any('请先构建知识库' in i.value for i in ui.info))

    def test_maintenance_upload_video_is_visible_then_deletable(self):
        ui = self.app('知识库管理')
        ui.radio(key='active_page').set_value('视频参考管理').run()
        ui.text_input(key='video_code').set_value('710-010-51')
        ui.text_input(key='video_title').set_value('孔探检查演示')
        ui.selectbox(key='video_kb').set_value(CHAPTER71)
        file = FileBytes(b'video-fixture', 'inspect.mp4')
        with patch('streamlit.file_uploader', return_value=file):
            next(b for b in ui.button if b.label == '上传视频参考').click().run()
        self.healthy(ui)
        videos = list_videos(self.library)
        uploaded = next(v for v in videos if v.get('title') == '孔探检查演示')
        self.assertEqual(uploaded['knowledge_base'], CHAPTER71)
        self.assertEqual(uploaded['fault_codes'], ['710-010-51'])
        ui.selectbox(key='managed_video').set_value(uploaded['filename']).run()
        self.assertTrue(ui.button(key='delete_video').disabled)
        ui.checkbox(key='confirm_delete_video_' + uploaded['filename']).check().run()
        ui.button(key='delete_video').click().run()
        self.healthy(ui)
        self.assertFalse((self.library / uploaded['filename']).exists())
        self.assertEqual(len(list_videos(self.library)), 1)

    def test_document_upload_invokes_existing_pipeline_and_registers_new_graph(self):
        from pypdf import PdfWriter
        pdf = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(pdf)
        upload = FileBytes(pdf.getvalue(), 'new_manual.pdf')
        ui = self.app('知识库管理')
        with patch('streamlit.file_uploader', return_value=upload):
            ui.run()
            self.healthy(ui)
            def extract(command, **kwargs):
                self.assertIn('--output-root', command)
                output = Path(command[command.index('--output-root') + 1]) / 'rag_storage'
                output.mkdir(parents=True)
                nx.write_graphml(nx.DiGraph(), output / 'graph_chunk_entity_relation.graphml')
                self.assertEqual(kwargs['env']['LLM_MODEL'], 'qwen2-vl-2b')
                return SimpleNamespace(returncode=0, stdout='done', stderr='')
            with patch('subprocess.run', side_effect=extract) as process:
                next(b for b in ui.button if b.label == '开始抽取并建立知识图谱').click().run()
                self.assertEqual(process.call_count, 1)
        self.healthy(ui)
        self.assertTrue((self.root / 'docs/uploads/new_manual.pdf').is_file())
        ui.button(key='graph_back_to_home').click().run()
        ui.button(key='enter_graph_workspace').click().run()
        self.assertIn('new_manual', ui.selectbox(key='qa_document_selector').options)


if __name__ == '__main__':
    unittest.main()
