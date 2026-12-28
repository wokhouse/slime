"""RouteFlow plugin and planning integration tests. All writes go to private scratch."""
import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

from cloister import plugins, routeflow
from cloister.model import NetSpec
from cloister.routeflow import RouteFlowConfig
from cloister.test_onion import make_two_onion_board

try:
    import pcbnew
except ImportError:
    pcbnew = None


class ScratchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def hook(self, filename, code):
        path = self.root / filename
        path.write_text(dedent(code), encoding='utf-8')
        return path


class PluginTests(ScratchTest):
    def test_module_hook_loading_and_reload(self):
        from cloister.plugins import HookContext, RouteFlowPlugin, load_plugin

        path = self.hook('tweak.py', '''
            NAME = 'board_tweak'
            DESCRIPTION = 'Board-specific priority'
            def rank_key(spec, result):
                return (7,)
        ''')
        spec, config, ctx = make_two_onion_board(), RouteFlowConfig(), HookContext()
        hook = load_plugin(path)
        self.assertIsInstance(hook, RouteFlowPlugin)
        self.assertEqual((hook.name, hook.description), ('board_tweak', 'Board-specific priority'))
        self.assertEqual(hook.pre_condition(spec, config, ctx), (spec, config))
        self.assertEqual(hook.rank_key(spec, None), (7,))
        # Rewriting a same-length, same-second hook must not reuse cached bytecode.
        path.write_text(path.read_text().replace('(7,)', '(8,)'))
        self.assertEqual(load_plugin(str(path)).rank_key(spec, None), (8,))

    def test_class_plugin(self):
        from cloister.plugins import HookContext, load_plugin

        path = self.hook('custom.py', '''
            from cloister.plugins import RouteFlowPlugin
            class Custom(RouteFlowPlugin):
                name = 'custom'
                description = 'A class hook'
                def pre_condition(self, spec, config, ctx):
                    ctx.notes.append(spec.name)
                    return spec, config
        ''')
        ctx = HookContext()
        hook = load_plugin(path)
        hook.pre_condition(make_two_onion_board(), RouteFlowConfig(), ctx)
        self.assertEqual(ctx.notes, ['two_onion'])
        self.assertEqual(HookContext().notes, [])
        self.assertIsNone(hook.rank_key(None, None))

    def test_rf_guard_is_selective_and_preserves_stronger_weights(self):
        hook = plugins.load_plugin('rf_keepout_guard')
        spec, ctx = make_two_onion_board(), plugins.HookContext()
        names = ['/radio/Ant_feed', 'RF1', 'XTAL_IN', 'OSC', 'CLK_32K', 'GRANT', 'INTERFACE', 'DATA']
        spec.nets = [NetSpec(n, 3, 30. if n == 'RF1' else 4., []) for n in names]
        config = RouteFlowConfig()
        tuned, cfg = hook.pre_condition(spec, config, ctx)
        self.assertIs(cfg, config)
        for old, new in zip(spec.nets[:-3], tuned.nets[:-3], strict=True):
            self.assertEqual(old.tier, 3)
            self.assertEqual(new.tier, 1)
            self.assertGreaterEqual(new.weight, max(20., old.weight))
        self.assertEqual(tuned.nets[-3:], spec.nets[-3:])


LOCAL = RouteFlowConfig(seeds=(7,), remote_url='local', num_threads=1, enable_cg_alns=False)


@unittest.skipUnless(routeflow._LIBRARY.is_file(), 'requires librouteflow.so')
class PolishTests(unittest.TestCase):
    def setUp(self):
        self.spec = make_two_onion_board()
        self.ctx = plugins.HookContext()
        self.ctx.config = LOCAL
        self.result = routeflow.solve_routeflow_portfolio(self.spec, LOCAL)
        self.branch = self.result.detour_results['auto:0:1:0']  # U1 to fixed J1
        self.hook = plugins.load_plugin('bus_corridor_polish')

    def test_triggers_one_bounded_repair_on_movable_endpoints(self):
        for found, overlap, ratio in [(False, 0, 1.), (True, 1, 1.), (True, 0, 1.26)]:
            branch = replace(self.branch, found=found, detour_ratio=ratio)
            summary = replace(self.result.route_summary, results=[branch], overlap_cells=overlap,
                              unroutable_count=int(not found), worst_detour_ratio=ratio)
            troubled = replace(self.result, route_summary=summary)
            with self.subTest(found=found, overlap=overlap, ratio=ratio), patch.object(
                    routeflow, 'solve_routeflow_incremental', wraps=routeflow.solve_routeflow_incremental) as solve:
                repaired = self.hook.post_solve(self.spec, troubled, self.ctx)
                solve.assert_called_once()
                options = solve.call_args.kwargs
                self.assertEqual(list(options['dirty_parts']), ['U1'])
                self.assertIs(options['warm_poses'], troubled.poses)
                cfg = options['config']
                self.assertEqual(cfg.remote_url, 'local')
                self.assertEqual(len(cfg.seeds), 1)
                self.assertLessEqual(cfg.alns_budget_ms, 45.)
                self.assertTrue(repaired.hard_ok)
                self.assertEqual(repaired.poses['J1'], troubled.poses['J1'])

    def test_named_branch_targets_match_diagnostics(self):
        branch = replace(self.branch, branch_id='IN_SIG', found=False)
        summary = replace(self.result.route_summary, results=[branch], unroutable_count=1)
        with patch.object(routeflow, 'solve_routeflow_incremental', return_value=self.result) as solve:
            self.hook.post_solve(self.spec, replace(self.result, route_summary=summary), self.ctx)
            solve.assert_called_once()
            self.assertEqual(tuple(solve.call_args.kwargs['dirty_parts']), ('U1',))

    def test_repair_requires_strict_rank_improvement_and_hard_ok(self):
        summary = replace(self.result.route_summary, results=[self.branch], overlap_cells=1)
        troubled = replace(self.result, route_summary=summary)
        for candidate in (replace(troubled), replace(self.result, hard_ok=False),
                          replace(troubled, crossings=troubled.crossings + 1), self.result):
            with patch.object(routeflow, 'solve_routeflow_incremental', return_value=candidate):
                out = self.hook.post_solve(self.spec, troubled, self.ctx)
                self.assertIs(out, self.result if candidate is self.result else troubled)

    def test_no_repair_at_threshold_or_outside_dirty_set(self):
        with patch.object(routeflow, 'solve_routeflow_incremental') as solve:
            for ratio, dirty in [(1.25, ()), (2., ('C1',))]:
                self.ctx.config = replace(LOCAL, dirty_parts=dirty)
                branch = replace(self.branch, detour_ratio=ratio)
                summary = replace(self.result.route_summary, results=[branch], overlap_cells=0)
                original = replace(self.result, route_summary=summary)
                self.assertIs(self.hook.post_solve(self.spec, original, self.ctx), original)
            solve.assert_not_called()


class RegistryTests(ScratchTest):
    def setUp(self):
        super().setUp()
        self.directory = self.root / 'plugins'
        self.directory.mkdir()
        self.enterContext(patch.object(plugins, '_PLUGIN_DIR', self.directory))
        self.defaults = self.directory / 'defaults.json'
        self.src = self.hook('candidate.py', '''
            NAME = 'candidate'
            DESCRIPTION = 'Test rank'
            def rank_key(spec, result):
                return (42,)
        ''')

    def test_registry_keeps_default_order_and_loads_paths(self):
        for name in ('alpha', 'beta'):
            (self.directory / f'{name}.py').write_bytes(self.src.read_bytes())
        self.assertEqual(plugins.set_default_plugins(['beta', 'beta']), ['beta'])
        self.assertEqual(json.loads(self.defaults.read_text()), {'enabled': ['beta']})
        self.assertEqual([(p['name'], p['enabled']) for p in plugins.list_plugins()],
                         [('alpha', False), ('beta', True)])
        hooks = plugins.load_active_plugins(['alpha', 'beta', str(self.src)])
        self.assertEqual([p.name for p in hooks], ['beta', 'alpha', 'candidate'])
        self.assertEqual(plugins.load_active_plugins(include_defaults=False), [])
        with self.assertRaises(ValueError):
            plugins.set_default_plugins([str(self.src)])
        self.assertEqual(json.loads(self.defaults.read_text()), {'enabled': ['beta']})

    def test_promote_and_enable(self):
        info = plugins.promote_plugin(self.src, name='installed', enable_default=True,
                                      run_selftest=False)
        self.assertEqual(info['name'], 'installed')
        self.assertTrue(info['enabled'])
        self.assertEqual(Path(info['path']).read_bytes(), self.src.read_bytes())
        hook, = plugins.load_active_plugins([info['path']])
        self.assertEqual(hook.name, 'installed')
        self.assertEqual(hook.rank_key(None, None), (42,))
        self.assertEqual(sorted(p.name for p in self.directory.iterdir()),
                         ['defaults.json', 'installed.py'])

    def test_promote_rejects_invalid_source_or_name_before_writing(self):
        for name in ('../escape', '__init__', 'not-valid', '', 'class'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                plugins.promote_plugin(self.src, name=name, run_selftest=False)
        for code in ('NAME = "empty"', 'def post_solve(', 'def rank_key(): return ()',
                     'pre_condition = None'):
            with self.subTest(code=code), self.assertRaises((SyntaxError, ValueError)):
                plugins.promote_plugin(self.hook('broken.py', code), run_selftest=False)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_promote_rolls_back_broken_hook_and_defaults(self):
        # Exercise the installed code in the isolated registry instead of
        # recursively invoking the very suite that contains this test.
        def check_installed():
            hook, = plugins.load_active_plugins()
            hook.rank_key(make_two_onion_board(), None)

        broken = self.hook('broken.py', '''
            def rank_key(spec, result):
                raise RuntimeError('broken rank hook')
        ''')
        with patch.object(plugins, '_run_selftest', check_installed):
            for existing in (False, True):
                if existing:
                    (self.directory / 'candidate.py').write_bytes(self.src.read_bytes())
                    self.defaults.write_bytes(b'{ "enabled" : [] }\n')
                before = {p.name: p.read_bytes() for p in self.directory.iterdir()}
                with self.subTest(existing=existing), self.assertRaisesRegex(RuntimeError, 'broken rank hook'):
                    plugins.promote_plugin(broken, name='candidate', enable_default=True)
                self.assertEqual({p.name: p.read_bytes() for p in self.directory.iterdir()}, before)
            info = plugins.promote_plugin(self.src, enable_default=True)
            self.assertTrue(info['selftest'])


CONTROL = Path(__file__).resolve().parents[1] / 'private/results/control/order.kicad_pcb'


@unittest.skipUnless(routeflow._LIBRARY.is_file(), 'requires librouteflow.so')
class PipelineTests(ScratchTest):
    def test_default_pipeline_artifacts_and_incremental_replay(self):
        from cloister.kicad_io import load_poses_json, save_poses_json
        from cloister.model import Pose, verify_hard_geometry
        from cloister.overrides import BoardOverrides
        from cloister.pipeline import plan_board

        board = make_two_onion_board()
        out = self.root / 'plan'
        cold = plan_board(board, config=LOCAL, out_dir=out)
        enabled = json.loads(Path(plugins.__file__).with_name('defaults.json').read_text())['enabled']
        self.assertEqual(cold.active_hooks, enabled)
        self.assertEqual(cold.report['mode'], 'portfolio')
        self.assertTrue(cold.result.hard_ok, cold.result.hard_error)
        self.assertEqual(verify_hard_geometry(board, cold.result.poses), [])
        self.assertIsNone(cold.placed_pcb)
        self.assertEqual(cold.poses_json, out / 'poses.json')
        self.assertEqual(cold.report_json, out / 'report.json')
        self.assertEqual(cold.overrides_json, out / 'overrides.json')
        self.assertEqual(load_poses_json(cold.poses_json), cold.result.poses)
        self.assertEqual(json.loads(cold.report_json.read_text()), cold.report)
        self.assertEqual(json.loads(cold.overrides_json.read_text()), cold.report['starter_overrides'])
        BoardOverrides.load(cold.overrides_json)

        # Force an illegal warm position for exactly one movable reference.
        warm = dict(cold.result.poses, R_LOAD=Pose(-1_000_000, -1_000_000, 0.))
        save_poses_json(cold.poses_json, warm)
        edited = b'{ "dirty_parts": ["R_LOAD"], "solver": {"seeds": [13]} }\n'
        cold.overrides_json.write_bytes(edited)
        inc = plan_board(board, config=LOCAL, out_dir=out, overrides=cold.overrides_json,
                         warm_poses=cold.poses_json)
        self.assertEqual(inc.report['mode'], 'incremental')
        self.assertEqual(inc.result.seed_used, 13)
        self.assertTrue(inc.result.hard_ok, inc.result.hard_error)
        self.assertNotEqual(inc.result.poses['R_LOAD'], warm['R_LOAD'])
        for ref in board.parts.keys() - {'R_LOAD'}:
            self.assertEqual(inc.result.poses[ref], warm[ref], ref)
        self.assertEqual(inc.overrides_json.read_bytes(), edited)

    def test_overrides_pre_post_and_rank_execution_in_order(self):
        from cloister.overrides import BoardOverrides
        from cloister.pipeline import plan_board

        first = self.hook('priority.py', """
            from dataclasses import replace
            def pre_condition(spec, config, ctx):
                ctx.notes.append(f'before:{spec.nets[0].weight}')
                return spec, replace(config, seeds=(29,))
            def post_solve(spec, result, ctx):
                ctx.notes.append(f'after:{result.seed_used}')
                return replace(result, crossings=23)
            def rank_key(spec, result):
                return (result.crossings, result.seed_used)
        """)
        last = self.hook('last.py', """
            def pre_condition(spec, config, ctx):
                ctx.notes.append('last-pre')
                return spec, config
            def post_solve(spec, result, ctx):
                ctx.notes.append(f'last-post:{result.crossings}')
                return result
        """)
        board = make_two_onion_board()
        overrides = BoardOverrides(net_weights={'IN_SIG': 21.5}, hooks=[str(first)],
                                   disable_default_hooks=True)
        artifacts = plan_board(board, config=LOCAL, overrides=overrides, hooks=[str(last)])
        self.assertEqual(board.nets[0].weight, 6.)
        self.assertEqual(artifacts.active_hooks, ['priority', 'last'])
        self.assertEqual(artifacts.report['hook_notes'],
                         ['before:21.5', 'last-pre', 'after:29', 'last-post:23'])
        self.assertEqual(artifacts.report['hook_rank_keys'], {'priority': [23, 29]})
        self.assertEqual(artifacts.report['summary']['crossings'], 23)
        self.assertIsNone(artifacts.report_json)
        self.assertIsNone(artifacts.poses_json)
        self.assertIsNone(artifacts.overrides_json)

    def test_final_geometry_check_catches_post_solve_hook(self):
        from cloister.pipeline import plan_board

        path = self.hook('move_anchor.py', """
            def post_solve(spec, result, ctx):
                result.poses['J1'] = result.poses['U1']
                return result
        """)
        for verify in (True, False):
            plan = plan_board(make_two_onion_board(), hooks=[str(path)], config=LOCAL,
                              disable_default_hooks=True, verify=verify)
            self.assertEqual(plan.active_hooks, ['move_anchor'])
            self.assertEqual(plan.result.hard_ok, not verify)
            if verify:
                self.assertFalse(plan.report['ok'])
                self.assertIn('fixed_moved:J1', plan.report['summary']['hard_error'])

    def test_portfolio_without_both_warm_and_dirty(self):
        from cloister.pipeline import plan_board

        board = make_two_onion_board()
        for cfg in (replace(LOCAL, dirty_parts=('C1',)),
                    replace(LOCAL, warm_poses=routeflow.solve_routeflow_portfolio(board, LOCAL).poses)):
            out = plan_board(board, config=cfg, disable_default_hooks=True)
            self.assertEqual(out.report['mode'], 'portfolio')
            self.assertEqual(out.active_hooks, [])
            self.assertTrue(out.result.hard_ok)

    @unittest.skipUnless(CONTROL.is_file() and pcbnew,
                         'requires pcbnew and the unrouted KiCad control board')
    def test_real_kicad_board_round_trip(self):
        import wx

        from cloister.kicad_io import load_kicad_board, load_poses_json
        from cloister.pipeline import plan_board

        # Repeated LoadBoard calls re-register codecs; retain warnings/errors.
        self.addCleanup(wx.Log.SetLogLevel, wx.Log.GetLogLevel())
        wx.Log.SetLogLevel(wx.LOG_Info)
        src = Path(shutil.copyfile(CONTROL, self.root / CONTROL.name))
        out = self.root / 'out'
        plan = plan_board(src, config=LOCAL, remote_url='local', out_dir=out)
        self.assertEqual(src.read_bytes(), CONTROL.read_bytes())
        self.assertEqual(plan.placed_pcb, out / 'order.placed.kicad_pcb')
        self.assertTrue(plan.report['ok'], plan.report['summary'])
        self.assertEqual(load_poses_json(plan.poses_json), plan.result.poses)
        reloaded = load_kicad_board(plan.placed_pcb)
        self.assertEqual(reloaded.parts.keys(), plan.result.poses.keys())
        for ref, part in reloaded.parts.items():
            pose = plan.result.poses[ref]
            self.assertAlmostEqual(part.x0_nm, pose.x_nm, delta=1)
            self.assertAlmostEqual(part.y0_nm, pose.y_nm, delta=1)
            self.assertAlmostEqual(part.ang0_deg % 360, pose.ang_deg % 360)

