from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest


class WorkspaceNavigationTest(unittest.TestCase):
    def app(self, **params):
        ui = AppTest.from_file(ROOT / 'app.py', default_timeout=40)
        ui.query_params.update(params)
        return ui.run()

    def healthy(self, ui):
        self.assertFalse(ui.exception, [e.message for e in ui.exception])

    def assert_no_role_controls(self, ui):
        keys = {b.key for b in ui.button}
        self.assertTrue({'enter_user_workspace', 'enter_maintenance_workspace', 'back_to_roles'}.isdisjoint(keys))
        self.assertFalse(any('当前身份' in c.value for c in ui.caption))
        self.assertNotIn('role', ui.query_params)

    def test_home_displays_both_workspaces_without_role_selection(self):
        ui = self.app()
        self.healthy(ui)
        self.assertEqual(ui.button(key='enter_graph_workspace').label, '知识图谱')
        self.assertEqual(ui.button(key='enter_chunk_workspace').label, '文本chunk')
        self.assertTrue(any('选择工作空间，开始探索维修手册。' in m.value for m in ui.markdown))
        self.assertFalse(ui.chat_input)
        self.assertFalse(ui.get('file_uploader'))
        self.assert_no_role_controls(ui)

    def test_graph_entry_offers_query_and_all_management_pages(self):
        ui = self.app()
        ui.button(key='enter_graph_workspace').click().run()
        self.healthy(ui)
        self.assertEqual(ui.query_params['workspace'], ['graph'])
        self.assertTrue(ui.chat_input)
        self.assertEqual(ui.radio(key='active_page').options,
                         ['智能问答', '知识图谱', '知识库管理', '视频参考管理', '配置信息'])
        self.assert_no_role_controls(ui)
        for page in ['知识库管理', '视频参考管理']:
            ui.radio(key='active_page').set_value(page).run()
            self.healthy(ui)
            self.assertTrue(ui.get('file_uploader'))
        ui.radio(key='active_page').set_value('配置信息').run()
        self.healthy(ui)
        self.assertTrue(any('Profile' in m.value for m in ui.markdown))

    def test_chunk_entry_and_back_preserve_language(self):
        ui = self.app(lang='en')
        self.assertEqual(ui.button(key='enter_graph_workspace').label, 'Knowledge Graph')
        self.assertEqual(ui.button(key='enter_chunk_workspace').label, 'Text Chunks')
        ui.button(key='enter_chunk_workspace').click().run()
        self.healthy(ui)
        self.assertEqual(ui.query_params['workspace'], ['chunks'])
        self.assertTrue(any('coming soon' in i.value for i in ui.info))
        ui.button(key='chunks_back_to_home').click().run()
        self.healthy(ui)
        self.assertNotIn('workspace', ui.query_params)
        self.assertEqual(ui.button(key='enter_graph_workspace').label, 'Knowledge Graph')
        self.assertEqual(ui.radio(key='language_picker').value, 'en')
        self.assert_no_role_controls(ui)

    def test_graph_back_returns_directly_to_workspace_home(self):
        ui = self.app(workspace='graph')
        self.healthy(ui)
        ui.button(key='graph_back_to_home').click().run()
        self.healthy(ui)
        self.assertNotIn('workspace', ui.query_params)
        self.assertTrue(ui.button(key='enter_graph_workspace'))
        self.assertTrue(ui.button(key='enter_chunk_workspace'))
        self.assertFalse(ui.chat_input)
        self.assert_no_role_controls(ui)

    def test_legacy_role_links_use_unified_interface(self):
        cases = [
            ({'role': 'user'}, None),
            ({'role': 'maintenance', 'workspace': 'graph'}, 'graph'),
            ({'role': 'user', 'workspace': 'graph'}, 'graph'),
            ({'role': 'maintenance', 'workspace': 'chunks'}, 'chunks'),
            ({'workspace': 'user'}, 'graph'),
            ({'workspace': 'maintenance'}, 'graph'),
            ({'workspace': 'invalid'}, None),
        ]
        for params, workspace in cases:
            with self.subTest(params=params):
                ui = self.app(**params)
                self.healthy(ui)
                self.assert_no_role_controls(ui)
                if workspace:
                    self.assertEqual(ui.query_params['workspace'], [workspace])
                    if workspace == 'graph':
                        self.assertTrue(ui.chat_input)
                        self.assertIn('知识库管理', ui.radio(key='active_page').options)
                else:
                    self.assertTrue(ui.button(key='enter_graph_workspace'))


if __name__ == '__main__':
    unittest.main()
