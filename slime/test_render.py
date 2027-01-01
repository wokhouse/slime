"""Unit tests for slime.render (optional local/networked GPU 3D catalog plumbing)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from slime.pipeline import plan_board
from slime.render import (
    RenderArtifacts,
    _copy_sidecars,
    _replace_dir_atomically,
    preset_fingerprint,
    render_kicad_catalog,
)
from slime.test_fixtures import make_two_onion_board


class RenderUnitTests(unittest.TestCase):
    def test_preset_fingerprint_hashes_installed_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "pcb-catalog"
            assets = root / "assets"
            transport = root / "sexyrendr-pair"
            assets.mkdir()
            launcher.write_text("#!/bin/sh\necho ok\n")
            transport.write_text("#!/bin/sh\necho ok\n")
            (assets / "catalog.py").write_text("# catalog\n")
            (assets / "quarter-face.png").write_bytes(b"\x89PNG\r\n")
            env = {
                "SLIME_CATALOG_LAUNCHER": str(launcher),
                "SLIME_CATALOG_ASSETS": str(assets),
                "SLIME_RENDER_TRANSPORT": str(transport),
            }
            with mock.patch.dict("os.environ", env):
                fp = preset_fingerprint()
            self.assertEqual(len(fp["launcher"]), 64)
            self.assertEqual(len(fp["transport"]), 64)
            self.assertIn("catalog.py", fp["assets"])
            self.assertIn("quarter-face.png", fp["assets"])

    def test_copy_sidecars_handles_placed_stem_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            out = root / "out"
            proj = root / "proj"
            src.mkdir()
            out.mkdir()
            proj.mkdir()
            (src / "demo.kicad_pro").write_text("{}\n")
            (src / "demo.fab.json").write_text('{"kind":"pcb"}\n')
            (src / "Shapes").mkdir()
            (src / "Shapes/part.step").write_text("ISO-10303-21;\n")
            placed = out / "demo.placed.kicad_pcb"
            placed.write_text("(kicad_pcb)\n")

            _copy_sidecars(placed, proj, src)
            self.assertTrue((proj / "demo.placed.kicad_pro").is_file())
            self.assertTrue((proj / "demo.placed.fab.json").is_file())
            self.assertTrue((proj / "Shapes/part.step").is_file())

    def test_replace_dir_atomically_overwrites_existing_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "render"
            dest.mkdir()
            (dest / "preview.png").write_bytes(b"old")
            staged = root / "staged"
            staged.mkdir()
            (staged / "preview.png").write_bytes(b"new")

            _replace_dir_atomically(staged, dest)
            self.assertEqual((dest / "preview.png").read_bytes(), b"new")
            self.assertFalse(staged.exists())

    def test_render_rejects_bad_samples_and_in_memory_spec(self):
        with self.assertRaises(ValueError):
            render_kicad_catalog("/nonexistent.kicad_pcb", "/tmp/out", samples=0)
        spec = make_two_onion_board()
        with self.assertRaises(ValueError):
            plan_board(spec, render=True, remote_url="local")

    def test_plan_board_wires_render_flags_into_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_render = RenderArtifacts(
                render_dir=root / "out/render",
                preview_png=root / "out/render/preview.png",
                catalog_png=root / "out/render/catalog.png",
                catalog_blend=root / "out/render/catalog.blend",
                manifest_json=root / "out/render/render_manifest.json",
                quarter=True,
                samples=64,
                shadows=False,
                board_size_mm=[40.0, 20.0],
                standins=[],
                runtime_s=3.2,
                optix_line="GPU ONLY: [('NVIDIA GeForce RTX 4090', 'OPTIX')]",
                preset_sha256={"launcher": "abc"},
            )
            pcb = Path(__file__).resolve().parents[1] / "private/results/control/order.kicad_pcb"
            if not pcb.exists():
                self.skipTest("private control board not present in this checkout")
            with mock.patch("slime.pipeline.render_kicad_catalog", return_value=fake_render) as m_rend:
                art = plan_board(
                    pcb,
                    out_dir=root / "out",
                    remote_url="local",
                    render=True,
                    render_quarter=True,
                    render_samples=64,
                    render_shadows=False,
                )
            self.assertIs(art.render, fake_render)
            self.assertEqual(art.report["render"]["samples"], 64)
            self.assertTrue(art.report["render"]["quarter"])
            m_rend.assert_called_once()

    def test_render_refuses_placeholder_standins_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcb = root / "demo.kicad_pcb"
            pcb.write_text("(kicad_pcb)\n")
            launcher = root / "pcb-catalog"
            assets = root / "assets"
            transport = root / "sexyrendr-pair"
            bundle = root / "bundle"
            kicad_cli = root / "kicad-cli"
            assets.mkdir()
            bundle.mkdir()
            for p in (launcher, transport, kicad_cli):
                p.write_text("#!/bin/sh\nexit 0\n")
            (assets / "catalog.py").write_text("# ok\n")

            def fake_run(cmd, **kwargs):
                if "prepare" in cmd:
                    # Write a dummy scene.json inside the bwrap workdir
                    work_idx = cmd.index("--bind") + 1
                    work_dir = Path(cmd[work_idx])
                    sj = work_dir / "scene.json"
                    sj.write_text("{}\n")
                    return mock.Mock(
                        returncode=0,
                        stdout=f'{{"scene_json": "{sj}", "standins": ["U1", "J1"], "board_size_mm": [54, 54]}}',
                        stderr="",
                    )
                return mock.Mock(returncode=0, stdout="", stderr="")

            env = {
                "SLIME_CATALOG_LAUNCHER": str(launcher),
                "SLIME_CATALOG_ASSETS": str(assets),
                "SLIME_RENDER_TRANSPORT": str(transport),
                "SLIME_SEXYRENDR_BUNDLE": str(bundle),
                "SLIME_KICAD_CLI": str(kicad_cli),
            }
            with (
                mock.patch.dict("os.environ", env),
                mock.patch("shutil.which", return_value="/usr/bin/bwrap"),
                mock.patch("subprocess.run", side_effect=fake_run) as m_run,
            ):
                with self.assertRaisesRegex(RuntimeError, "placeholder stand-in 3D model"):
                    render_kicad_catalog(pcb, root / "out")
            # Must fail before invoking catalog_launcher (only glb init + prepare ran)
            self.assertEqual(m_run.call_count, 2)



if __name__ == "__main__":
    unittest.main()
