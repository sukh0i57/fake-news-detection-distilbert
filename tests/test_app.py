import os
import unittest

from unittest.mock import MagicMock, patch

import app


class TestServerConfiguration(unittest.TestCase):

    def test_local_defaults(self):

        with patch.dict(os.environ, {}, clear=True):
            configuration = app.get_server_configuration()

        self.assertEqual(configuration, {
            "environment": "Local",
            "server_name": "127.0.0.1",
            "server_port": 7860
        })

    def test_space_defaults_and_explicit_override(self):

        with patch.dict(os.environ, {"SPACE_ID": "owner/space"}, clear=True):
            configuration = app.get_server_configuration()
        self.assertEqual(configuration["environment"], "Hugging Face Spaces")
        self.assertEqual(configuration["server_name"], "0.0.0.0")

        environment = {
            "SPACE_ID": "owner/space",
            "GRADIO_SERVER_NAME": "127.0.0.1",
            "GRADIO_SERVER_PORT": "8080"
        }
        with patch.dict(os.environ, environment, clear=True):
            configuration = app.get_server_configuration()
        self.assertEqual(configuration["server_name"], "127.0.0.1")
        self.assertEqual(configuration["server_port"], 8080)

    def test_invalid_ports_are_rejected(self):

        for port in ("invalid", "0", "65536"):
            with self.subTest(port=port):
                with patch.dict(
                    os.environ,
                    {"GRADIO_SERVER_PORT": port},
                    clear=True
                ):
                    with self.assertRaises(ValueError):
                        app.get_server_configuration()

    def test_ui_disables_gradio_analytics(self):
        from src.ui import build_ui

        demo = build_ui()

        self.assertFalse(demo.analytics_enabled)

    def test_main_uses_hardened_launch_configuration(self):

        demo = MagicMock()
        configuration = {
            "environment": "Local",
            "server_name": "127.0.0.1",
            "server_port": 7860
        }

        with (
            patch.object(app, "get_server_configuration", return_value=configuration),
            patch.object(app, "build_ui", return_value=demo),
            patch.object(app, "load_css", return_value="body {}"),
            patch.object(app.gr.themes, "Base", return_value="theme")
        ):
            app.main()

        demo.queue.assert_called_once_with(
            max_size=16,
            default_concurrency_limit=1
        )
        demo.launch.assert_called_once_with(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            show_error=False,
            allowed_paths=[],
            blocked_paths=[os.getcwd()],
            enable_monitoring=False,
            strict_cors=True,
            css="body {}",
            theme="theme"
        )


if __name__ == "__main__":
    unittest.main()
