from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app_evidence import try_graph_fast_answer, try_text_fault_code_answer
from scripts.seed_chapter25_graph_qa import SOURCE_MARKDOWN, seed_chapter25_faults, seed_graph

APP_ROOT = ROOT
DOCUMENT = APP_ROOT / 'output/Chapter_25_EquipmentFurnishings_layout'
STORAGE = DOCUMENT / 'rag_storage'
GRAPH = STORAGE / 'graph_chunk_entity_relation.graphml'


class Chapter25GraphQATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (DOCUMENT / SOURCE_MARKDOWN).read_text(encoding='utf-8')

    def graph(self):
        graph = nx.read_graphml(GRAPH)
        seed_chapter25_faults(graph, self.source)
        return graph

    def test_answers_exact_screenshot_question_from_graph(self):
        graph = self.graph()
        for question, code, meaning, task in [
            ('251-020-31是什么故障', '251-020-31', '机长座椅水平调节异常', '25-99 TASK 801'),
            ('252-401-00是什么故障', '252-401-00', '客舱头顶行李架无法正确关闭', '25-24 TASK 801'),
        ]:
            with self.subTest(question=question):
                result = try_graph_fast_answer(graph, question)
                self.assertIsNotNone(result)
                self.assertIn(meaning, result.answer)
                self.assertIn(task, result.answer)
                self.assertIn(code, result.evidence_nodes)
                self.assertIn(task, result.evidence_nodes)
                self.assertTrue(graph.has_edge(code, task))
                self.assertIn('graph_chunk_entity_relation.graphml', result.answer)

    def test_code_variants_match_with_chinese_neighbors(self):
        graph = self.graph()
        for code in ['251-020-31', '251 020 31', '25102031', '251_020_31', '251—020—31']:
            with self.subTest(code=code):
                result = try_graph_fast_answer(graph, f'故障码{code}是什么故障？')
                self.assertIsNotNone(result)
                self.assertIn('机长座椅水平调节异常', result.answer)

    def test_multiple_codes_return_both_answers_and_evidence(self):
        result = try_graph_fast_answer(self.graph(), '252-401-00和251-020-31分别是什么故障')
        self.assertIn('客舱头顶行李架无法正确关闭', result.answer)
        self.assertIn('机长座椅水平调节异常', result.answer)
        self.assertLess(result.answer.index('252-401-00'), result.answer.index('251-020-31'))
        self.assertTrue({'251-020-31', '252-401-00'} <= result.evidence_nodes)

    def test_source_validation_and_idempotent_persistence_preserve_existing_graph(self):
        original = nx.read_graphml(GRAPH)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'graph.graphml'
            nx.write_graphml(original, path)
            first_counts = seed_graph(path, DOCUMENT / SOURCE_MARKDOWN)
            second_counts = seed_graph(path, DOCUMENT / SOURCE_MARKDOWN)
            self.assertEqual(first_counts, second_counts)
            graph = nx.read_graphml(path)
            for node, data in original.nodes(data=True):
                for key, value in data.items():
                    self.assertEqual(graph.nodes[node][key], value)
            for src, tgt, data in original.edges(data=True):
                self.assertEqual(graph.edges[src, tgt], data)
            self.assertTrue(graph.is_directed())
        with self.assertRaises(ValueError):
            seed_chapter25_faults(nx.DiGraph(), self.source.replace('251 020 31', '251 020 32'))

    def test_answers_respect_handbook_scope_and_seat_task(self):
        graph = self.graph()
        seat = try_graph_fast_answer(graph, '251-020-31').answer
        bin_answer = try_graph_fast_answer(graph, '252-401-00').answer
        self.assertIn('航空公司的标准方法', seat)
        self.assertNotIn('25-22-00', seat)
        self.assertIn('未安装 Boeing Sky Interior', bin_answer)
        self.assertIn('25-24-36-820-802', bin_answer)
        self.assertIn('25-24-36-000-803', bin_answer)
        self.assertIn('25-24-36-400-804', bin_answer)
        self.assertTrue(all(graph.nodes[n].get('source_file') == SOURCE_MARKDOWN
                            for n in ['251-020-31', '252-401-00']))

    def test_other_codes_and_chapter71_curated_flow_stay_separate(self):
        graph = self.graph()
        self.assertIsNone(try_graph_fast_answer(graph, '251-020-32是什么故障'))
        for question in ['1251-020-31', '251-020-310', 'X251-020-31']:
            self.assertIsNone(try_graph_fast_answer(graph, question))
        graph.add_node('原有鸟击主题', curated_qa='true', qa_role='topic', qa_group='birdstrike',
                       query_keywords='鸟击|fod', min_keyword_hits=2, qa_answer='原有鸟击回答')
        self.assertEqual(try_graph_fast_answer(graph, '鸟击FOD').answer, '原有鸟击回答')

    def test_text_lookup_recognizes_chinese_neighbors_without_matching_other_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kv_store_text_chunks.json'
            row = '<table><tr><td>251 020 31</td><td>Seat: horizontal adjustment problem - captain.</td><td>25-99 TASK 801</td></tr></table>'
            path.write_text(json.dumps({'source-chunk': {'content': row}}), encoding='utf-8')
            self.assertIsNotNone(try_text_fault_code_answer(directory, '251-020-31是什么故障'))
            for question in ['1251-020-31', '251-020-310', 'X251-020-31']:
                self.assertIsNone(try_text_fault_code_answer(directory, question))


class Chapter25UITest(unittest.TestCase):
    def test_question_displays_answer_evidence_and_existing_videos(self):
        from streamlit.testing.v1 import AppTest
        graph = nx.read_graphml(GRAPH)
        source = (DOCUMENT / SOURCE_MARKDOWN).read_text(encoding='utf-8')
        seed_chapter25_faults(graph, source)
        with patch('networkx.read_graphml', return_value=graph), patch(
            'app_evidence.try_text_fault_code_answer', return_value=None
        ):
            ui = AppTest.from_file(APP_ROOT / 'app.py', default_timeout=40).run()
            ui.button(key='enter_graph_workspace').click().run()
            ui.selectbox(key='qa_document_selector').set_value(DOCUMENT.name).run()
            for question, meaning, video_count in [
                ('251-020-31是什么故障', '机长座椅水平调节异常', 2),
                ('252-401-00是什么故障', '客舱头顶行李架无法正确关闭', 3),
            ]:
                ui.chat_input[0].set_value(question).run()
                self.assertFalse(ui.exception, [item.message for item in ui.exception])
                self.assertIn(meaning, ui.session_state['messages'][-1]['content'])
                self.assertIsNotNone(ui.session_state['evidence_graphs'][-1])
                self.assertEqual(len(ui.get('video')), video_count)
                self.assertFalse(any('未能从图谱中定位证据节点' in i.value for i in ui.info))


if __name__ == '__main__':
    unittest.main()
