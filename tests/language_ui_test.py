from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'app_evidence.py').exists():
    sys.path.insert(0, '/mnt/data/LRJ/raganything')
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest


class LanguageUITest(unittest.TestCase):
    def app(self, language=None):
        ui = AppTest.from_file(ROOT / 'app.py', default_timeout=30)
        if language:
            ui.query_params['lang'] = language
        ui.run()
        self.assertFalse(ui.exception)
        return ui

    def assert_healthy(self, ui):
        self.assertFalse(ui.exception, [item.message for item in ui.exception])

    def test_home_switches_both_directions_and_updates_url(self):
        ui = self.app()
        self.assertEqual(ui.button(key='enter_graph_workspace').label, '知识图谱')
        ui.radio(key='language_picker').set_value('en').run()
        self.assert_healthy(ui)
        self.assertEqual(ui.button(key='enter_graph_workspace').label, 'Knowledge Graph')
        self.assertEqual(ui.button(key='enter_chunk_workspace').label, 'Text Chunks')
        self.assertTrue(any('FIM Maintenance Manual Assistant' in item.value for item in ui.markdown))
        self.assertEqual(ui.query_params['lang'], ['en'])
        ui.radio(key='language_picker').set_value('zh').run()
        self.assertEqual(ui.button(key='enter_graph_workspace').label, '知识图谱')
        self.assertEqual(ui.query_params['lang'], ['zh'])

    def test_language_survives_workspaces_and_return_home(self):
        ui = self.app('en')
        ui.button(key='enter_graph_workspace').click().run()
        self.assert_healthy(ui)
        self.assertEqual(ui.session_state['active_page'], '智能问答')
        self.assertEqual(ui.radio(key='active_page').options,
                         ['Intelligent Q&A', 'Knowledge Graph', 'Knowledge Bases', 'Reference Videos', 'Configuration'])
        ui.button(key='graph_back_to_home').click().run()
        self.assertEqual(ui.radio(key='language_picker').value, 'en')
        ui.button(key='enter_chunk_workspace').click().run()
        self.assert_healthy(ui)
        self.assertTrue(any('coming soon' in i.value for i in ui.info))
        ui.button(key='chunks_back_to_home').click().run()
        self.assertEqual(ui.button(key='enter_graph_workspace').label, 'Knowledge Graph')

    def test_refresh_restores_language_from_url_and_rejects_unknown_language(self):
        ui = self.app('en')
        self.assertEqual(ui.session_state['ui_language'], 'en')
        ui = self.app('invalid')
        self.assertEqual(ui.session_state['ui_language'], 'zh')
        self.assertEqual(ui.button(key='enter_graph_workspace').label, '知识图谱')

    def test_all_work_pages_and_settings_use_english_with_stable_routes(self):
        ui = self.app('en')
        ui.button(key='enter_graph_workspace').click().run()
        self.assertIn('Quick', next(r for r in ui.radio if r.label == 'Response detail').options)
        self.assertIn('Off', next(r for r in ui.radio if r.label == 'Graph display mode').options)
        self.assertTrue(any(getattr(item, 'label', None) == 'System Settings' for item in ui.sidebar))
        ui.radio(key='active_page').set_value('知识图谱').run()
        self.assert_healthy(ui)
        self.assertTrue(any('Knowledge Graph' in m.value for m in ui.markdown))
        ui.radio(key='active_page').set_value('知识库管理').run()
        self.assert_healthy(ui)
        self.assertTrue(any(b.label == 'Extract & Build Knowledge Graph' for b in ui.button))
        self.assertTrue(any(t.label.startswith('Document name') for t in ui.text_input))
        self.assertTrue(any(s.label == 'MinerU parsing device' for s in ui.selectbox))
        ui.radio(key='active_page').set_value('配置信息').run()
        self.assert_healthy(ui)
        table = next(m.value for m in ui.markdown if '| Profile |' in m.value)
        self.assertIn('Graph direction', table)
        self.assertNotIn('实体类型', table)

    def test_answer_and_user_content_preserved_and_video_ui_translated(self):
        from app_evidence import FastPathResult
        library = Path('/mnt/data/LRJ/raganything/videos')
        with patch.dict(os.environ, {'FIM_VIDEO_LIBRARY_DIR': str(library)}), patch(
            'app_evidence.try_text_fault_code_answer',
            return_value=FastPathResult('手册内容保持原样，251 020 31。', set()),
        ):
            ui = self.app('en')
            ui.button(key='enter_graph_workspace').click().run()
            ui.chat_input[0].set_value('251 020 31 怎么排故？').run()
            self.assert_healthy(ui)
            self.assertEqual(len(ui.get('video')), 2)
            self.assertEqual(ui.session_state['messages'][-1]['content'], '手册内容保持原样，251 020 31。')
            self.assertIn('#### Video References', [item.value for item in ui.markdown])
            self.assertTrue(any('View video source' in item.value for item in ui.markdown))
            self.assertFalse(any('模拟机' in item.value for item in ui.caption))
            ui.run()
            self.assertEqual(len(ui.get('video')), 2)
            ui.button(key='graph_back_to_home').click().run()
            ui.radio(key='language_picker').set_value('zh').run()
            ui.button(key='enter_graph_workspace').click().run()
            self.assert_healthy(ui)
            self.assertEqual(len(ui.get('video')), 2)
            self.assertIn('#### 视频参考', [item.value for item in ui.markdown])
            self.assertEqual(ui.session_state['messages'][-1]['content'], '手册内容保持原样，251 020 31。')

    def test_dictionary_handles_runtime_values_without_translating_document_text(self):
        from app_i18n import translate, EN
        with patch('app_i18n.get_language', return_value='en'):
            self.assertEqual(translate('未找到图谱文件：{0}/graph_chunk_entity_relation.graphml').format('manual_A'),
                             'Graph file not found: manual_A/graph_chunk_entity_relation.graphml')
            self.assertEqual(translate('手册原文 251-020-31'), '手册原文 251-020-31')
            self.assertEqual(translate('智能问答'), 'Intelligent Q&A')
            for key in ['快速', '标准', '详细', '关闭', '证据子图', '全文图谱', '实体类型分布']:
                self.assertIn(key, EN)


if __name__ == '__main__':
    unittest.main()
