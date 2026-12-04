from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app_videos import extract_fault_codes, search_video_references, video_library_dir


class VideoReferencesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name)
        self.env = patch.dict(os.environ, {
            "FIM_VIDEO_LIBRARY_DIR": str(self.library), "FIM_VIDEO_TOP_N": "5",
        })
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_normalizes_codes_next_to_chinese_and_rejects_partial_codes(self):
        self.assertEqual(extract_fault_codes("故障251 020 31、251_020_31、25102031和c01288"),
                         ["251-020-31", "C01288"])
        self.assertEqual(extract_fault_codes("1251-020-31 251-020-310 XC01288"), [])

    def test_matches_files_once_with_full_codes_and_browser_formats(self):
        for name in ["251_020_31_演示.MP4", "251-020-310_wrong.mp4", "251-020-31_notes.txt"]:
            (self.library / name).write_bytes(b"fixture")
        result = search_video_references("故障码251-020-31怎么处理？")
        self.assertEqual([v["filename"] for v in result["videos"]], ["251_020_31_演示.MP4"])
        self.assertEqual(result["fault_codes"], ["251-020-31"])

    def test_matches_multiple_codes_and_fault_names(self):
        (self.library / "251-020-31_252-401-00_demo.mp4").touch()
        (self.library / "BCS_Left_Input_Comparison_Fault.webm").touch()
        self.assertEqual(len(search_video_references("25102031、25240100")["videos"]), 1)
        self.assertEqual(len(search_video_references("BCS Left Input Comparison Fault的流程")["videos"]), 1)
        self.assertEqual(search_video_references("BCS Left Input Comparison Faulty")["videos"], [])

    def test_missing_library_and_no_matches_do_not_interrupt_answering(self):
        self.assertEqual(search_video_references("251-020-31")["videos"], [])
        with patch.dict(os.environ, {"FIM_VIDEO_LIBRARY_DIR": str(self.library / "missing")}):
            self.assertEqual(search_video_references("251-020-31")["videos"], [])

    def test_limits_results_and_ignores_subdirectories_and_outside_symlinks(self):
        for name in ["C01288_b.mp4", "C01288_a.mp4"]:
            (self.library / name).touch()
        (self.library / "nested").mkdir()
        (self.library / "nested/C01288_nested.mp4").touch()
        (self.library / "C01288_external.mp4").symlink_to(Path(__file__))
        with patch.dict(os.environ, {"FIM_VIDEO_TOP_N": "1"}):
            self.assertEqual([v["filename"] for v in search_video_references("C01288")["videos"]], ["C01288_a.mp4"])
        self.assertEqual(len(search_video_references("C01288")["videos"]), 2)

    def test_relative_library_is_based_on_project_directory(self):
        with patch.dict(os.environ, {"FIM_VIDEO_LIBRARY_DIR": "videos"}):
            self.assertEqual(video_library_dir(), (ROOT / "videos").resolve())


class VideoRenderingTest(unittest.TestCase):
    def test_missing_metadata_file_and_deleted_video_are_handled(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as temp:
            library = Path(temp)
            (library / "demo.mp4").write_bytes(b"fixture")
            script = """
import streamlit as st
from app_videos import render_video_references
render_video_references({'videos': [{'title': '演示', 'filename': 'demo.mp4'}]})
"""
            with patch.dict(os.environ, {"FIM_VIDEO_LIBRARY_DIR": temp}):
                ui = AppTest.from_string(script).run()
                self.assertFalse(ui.exception)
                self.assertEqual(len(ui.get("video")), 1)
                (library / "demo.mp4").unlink()
                ui.run()
                self.assertFalse(ui.exception)
                self.assertTrue(any("已移除" in c.value for c in ui.caption))


if __name__ == "__main__":
    unittest.main()
