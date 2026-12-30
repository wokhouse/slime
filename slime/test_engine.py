"""Slime wire, transport and optional end-to-end checks (python -B -m unittest slime.test_engine)."""
import os
import socket
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import median
from time import perf_counter
from unittest.mock import patch

import shapely as sh

from slime import engine as rf
from slime.detour import BranchSpec, DetourResult
from slime.model import (
    BoardSpec,
    MovingRuleSpec,
    NetSpec,
    ObstacleSpec,
    PadSpec,
    PartSpec,
    Pose,
    verify_hard_geometry,
)
from slime.test_fixtures import make_two_onion_board


def pack(fmt, *values):
    return struct.pack('<' + fmt, *values)


def text(s):
    b = s.encode()
    return pack('I', len(b)) + b


class CodecTests(unittest.TestCase):
    def test_request_bytes(self):
        # Independent SL01 fixture. Insertion order is deliberately not alphabetic;
        # pad index in the part vector is NOT the pad's source index (71).
        xy = [(-3, -4), (100, -4), (100, 100), (-3, 100)]
        hole = [(30, 30), (30, 40), (40, 40), (40, 30)]
        poly = sh.Polygon(xy)
        geom = sh.Polygon(xy, [hole])
        ring = pack('I8q', 4, -3, -4, 100, -4, 100, 100, -3, 100)
        p = ring + pack('I', 0)
        h = ring + pack('II8q', 1, 4, 30, 30, 30, 40, 40, 40, 40, 30)
        parts = {
            'Z': PartSpec('Z', 'B', True, False, 21, 22, -90., poly,
                          [PadSpec('7', 'Vµ', 4, 5, geom, 71)], False, 'port', geom, (-90.,)),
            'A': PartSpec('A', 'B', False, True, 31, 32, 45., geom,
                          [PadSpec('1', '', 0, 0, poly), PadSpec('8', 'Vµ', 1, 2, geom)],
                          True, 'r', allowed_angles=(45., 135.)),
        }
        spec = BoardSpec('α', 'B', geom, poly, parts, [ObstacleSpec('o', 'B', poly, 9, 'cut')],
                         [NetSpec('Vµ', 2, 3., [('Z', '7'), ('A', '8')], .33)], 5, 6,
                         [7, 8], [-1], [MovingRuleSpec('r1', ('A',), geom, 10)],
                         ink_polys=[('ink', geom)], ink_pad_gap_nm=11, ink_fab_gap_nm=12)
        cfg = rf.SlimeConfig(seeds=(0xffffffff, 0), angle_mode='radial_rim', circle_center_nm=(-1, 7),
                                 sat_step_nm=21, detour_grid_mm=.1, enable_cg_alns=False,
                                 alns_budget_ms=7.5, pathfinder_iters=3, ot_max_iters=9,
                                 porosity_strength=.3, num_threads=2, explicit_nuclei=('A',),
                                 explicit_couples=(('A',),), warm_poses={'A': Pose(-3, 6, 135.),
                                 'Z': Pose(21, 22, -90.)}, dirty_parts=('A',))
        branch = BranchSpec('b', 'Vµ', ('Z', '7'), ('A', '8'), .31, .9, True)
        expected = b''.join([
            b'SL01', pack('I', 2), text('α'), b'B', pack('4qBqq', 5, 6, 11, 12, 1, -1, 7),
            pack('IqqIq', 2, 7, 8, 1, -1), pack('I', 1), h, pack('I', 1), p, pack('I', 1), h,
            pack('Ii', 2, 0), text('Z'), pack('Bqqd', 9, 21, 22, -90.), text('port'), p, h,
            pack('IdI', 1, -90., 1), text('7'), pack('i', 0), text('Vµ'), pack('qqi', 4, 5, 71), h,
            pack('i', 1), text('A'), pack('Bqqd', 6, 31, 32, 45.), text('r'), h,
            pack('IddI', 2, 45., 135., 2), text('1'), pack('i', -1), text(''), pack('qqi', 0, 0, 0), p,
            text('8'), pack('i', 0), text('Vµ'), pack('qqi', 1, 2, 0), h,
            pack('I', 1), text('o'), text('cut'), pack('q', 9), p,
            pack('I', 1), text('r1'), pack('BqIi', 1, 10, 1, 1), h,
            pack('Ii', 1, 0), text('Vµ'), pack('iddI4i', 2, 3., .33, 2, 0, 0, 1, 1),
            pack('I', 1), text('b'), pack('i', 0), text('Vµ'), pack('4iddB', 0, 0, 1, 1, .31, .9, 1),
            pack('IIIiqdBdiidi', 2, 0xffffffff, 0, 2, 21, .1, 0, 7.5, 3, 9, .3, 2),
            pack('IiIIiB', 1, 1, 1, 1, 1, 1), pack('IqqdqqdIi', 2, 21, 22, -90., -3, 6, 135., 1, 1)
        ])
        self.assertEqual(rf.encode_board_request(spec, cfg, mode=2, branches=[branch]), expected)

    def test_response_round_trip(self):
        spec = make_two_onion_board()
        res = rf.decode_solve_response(response(spec), spec, verify=True)
        self.assertEqual(res.poses, originals(spec))
        self.assertTrue(res.hard_ok, res.hard_error)
        self.assertEqual((res.seed_used, res.alns_accepted, res.runtime_ms), (7, 3, 16.))
        self.assertEqual((res.timings['route_ms'], res.total_wl_mm, res.tier1_wl_mm, res.crossings),
                         (5., 40., 7.5, 6))
        self.assertIsNone(res.owner1['J1'])
        self.assertEqual((res.owner1['C1'], res.shell['C1'], res.is_bridge['C1']), ('U1', 1, True))
        self.assertEqual(res.voronoi_centers_mm['U1'], (1.5, 3.5))
        self.assertEqual(res.voronoi_weights_mm2['U1'], -2.)
        self.assertEqual(res.route_summary.total_vias, 2)
        self.assertEqual(res.route_summary.overlap_cells, 9)
        self.assertEqual(res.route_summary.runtime_ms, .8)
        detour = res.detour_results['bµ']
        self.assertIsInstance(detour, DetourResult)
        self.assertEqual((detour.via_count, detour.congestion_cost), (2, .5))
        self.assertEqual(detour.path_mm, [(1., 2.), (3., 4.)])
        self.assertIn('weighted_hpwl_mm', res.metrics)
        warm = rf.SlimeConfig(warm_poses=res.poses, dirty_parts=('C1',))
        self.assertTrue(rf.encode_board_request(spec, warm, mode=2).endswith(
            b''.join(pack('qqd', q.x_nm, q.y_nm, q.ang_deg) for q in originals(spec).values())
            + pack('Ii', 1, 3)))

    def test_incremental_native_pose_encoding(self):
        spec = make_two_onion_board()
        for warm in (None, {}):
            cfg = rf.SlimeConfig(warm_poses=warm, dirty_parts=('C1',))
            data = rf.encode_board_request(spec, cfg, mode=2)
            self.assertTrue(data.endswith(pack('BIIi', 1, 0, 1, 3)))

    def test_verify_does_not_accept_illegal_native_success(self):
        spec = make_two_onion_board()
        bad = originals(spec)
        bad['J1'] = Pose(0, 0, 0.)
        result = rf.decode_solve_response(response(spec, bad), spec, verify=True)
        self.assertFalse(result.hard_ok)
        self.assertIn('fixed_moved:J1', result.hard_error)

    def test_reject_bad_frames_and_propagate_solver_message(self):
        spec = make_two_onion_board()
        good = response(spec)
        for i in range(len(good)):
            with self.assertRaises(ValueError, msg=f'truncated at {i}'):
                rf.decode_solve_response(good[:i], spec)
        for bad in (good + b'!', b'BAD!' + good[4:], good[:9] + b'\xff'*4 + good[13:]):
            with self.assertRaises(ValueError):
                rf.decode_solve_response(bad, spec)
        with self.assertRaisesRegex(RuntimeError, 'solve failed'):
            rf.decode_solve_response(b'SLR1' + pack('I', 1) + text('solve failed'), spec)
        partial = rf.SlimeConfig(warm_poses={'J1': originals(spec)['J1']})
        with self.assertRaisesRegex(ValueError, 'warm_poses'):
            rf.encode_board_request(spec, partial, mode=2)
        with self.assertRaisesRegex(ValueError, 'unknown part'):
            rf.encode_board_request(spec, rf.SlimeConfig(explicit_nuclei=('U999',)))


def originals(spec):
    return {r: Pose(p.x0_nm, p.y0_nm, p.ang0_deg) for r, p in spec.parts.items()}


def response(spec, poses=None):
    """Fixed SLR1 test vector independent of the Python request writer."""
    poses = poses or originals(spec)
    n = len(poses)
    return b''.join([
        b'SLR1', pack('IB', 0, 1), text(''), pack('Ii8diI', 7, 3, 16., 1., 2., 3., 4., 5., 40., 7.5, 6, n),
        *(pack('qqd', q.x_nm, q.y_nm, q.ang_deg) for q in poses.values()),
        pack('Ii', n, -1), pack('i', 1) * (n-1), pack('I', n), pack('i', 1) * n,
        pack('I', n), bytes([1]) * n, pack('Iiddd', 1, 1, 1.5, 3.5, -2.),
        pack('iiddidI', 0, 2, 1.2, 1.1, 9, .8, 1), text('bµ'),
        pack('BddBdidI4d', 1, 6., 5., 0, 1.2, 2, .5, 2, 1., 2., 3., 4.),
    ])


@contextmanager
def mock_server(*replies):
    """One TCP accept for all frames, recording the exact requests the client sent."""
    requests = []
    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        listener.settimeout(2.)

        def worker():
            conn, _ = listener.accept()
            with conn, conn.makefile('rb') as f:
                conn.settimeout(2.)
                for reply in replies:
                    magic, op, size = struct.unpack('<4sII', f.read(12))
                    requests.append((magic, op, f.read(size)))
                    if reply is None:
                        conn.sendall(pack('I', 45) + b'SLR1')  # short frame, then EOF
                        return
                    frame = pack('I', len(reply)) + reply
                    conn.sendall(frame[:2])
                    conn.sendall(frame[2:])

        task = pool.submit(worker)
        yield f'127.0.0.1:{listener.getsockname()[1]}', requests
        task.result(timeout=3.)


class TransportTests(unittest.TestCase):
    def test_persistent_health_and_all_three_modes(self):
        spec = make_two_onion_board()
        ok = response(spec)
        with (mock_server(b'OK:test:2', ok, ok, ok) as (url, frames),
              rf.RemoteSolverClient(url) as client):
            self.assertEqual(client.health(), 'OK:test:2')
            self.assertEqual(client._sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 1)
            one = rf.solve_slime(spec, seed=7, client=client, verify=True)
            many = rf.solve_slime_portfolio(spec, seeds=(7, 42), client=client)
            warm = rf.solve_slime_incremental(spec, one.poses, ['C1'], client=client)
        self.assertEqual([one.backend, many.backend, warm.backend], ['remote'] * 3)
        self.assertEqual(frames[0], (b'SLT1', 0, b''))
        configs = [rf.SlimeConfig(seeds=(7,)), rf.SlimeConfig(seeds=(7, 42)),
                   rf.SlimeConfig(warm_poses=one.poses, dirty_parts=('C1',))]
        for frame, cfg, mode in zip(frames[1:], configs, (1, 0, 2), strict=True):
            self.assertEqual(frame, (b'SLT1', 1, rf.encode_board_request(spec, cfg, mode=mode)))

    def test_env_and_reuse_after_server_error(self):
        spec = make_two_onion_board()
        error = b'SLR1' + pack('I', 1) + text('invalid config')
        with (mock_server(b'OK:test:2', error, response(spec)) as (url, frames),
              patch.dict(os.environ, {'SLIME_SOLVER_REMOTE': url}), patch.object(rf, '_solve_local') as local):
            with self.assertRaisesRegex(RuntimeError, 'invalid config'):
                rf.solve_slime(spec)
            self.assertEqual(rf.solve_slime(spec).backend, 'remote')
            local.assert_not_called()
        self.assertEqual([op for _, op, _ in frames], [0, 1, 1])

    def test_probe_before_sending_board_and_back_off(self):
        spec = make_two_onion_board()
        with mock_server(b'not Slime') as (url, frames), patch.object(rf, '_solve_local', return_value=response(spec)):
            first = rf.solve_slime(spec, remote_url=url)
            with patch('socket.create_connection', side_effect=AssertionError('missing backoff')):
                again = rf.solve_slime(spec, remote_url=url)
        self.assertEqual(frames, [(b'SLT1', 0, b'')])
        self.assertEqual(first.backend, 'local')
        self.assertEqual(first.fallback_reason, again.fallback_reason)

    def test_short_frame_falls_back_with_identical_request(self):
        spec = make_two_onion_board()
        with (mock_server(b'OK:test:2', None) as (url, frames),
              patch.object(rf, '_solve_local', return_value=response(spec)) as local):
            result = rf.solve_slime(spec, remote_url=url)
        self.assertEqual(result.backend, 'local')
        self.assertTrue(result.fallback_reason)
        local.assert_called_once_with(frames[1][2])

    def test_refused_connection_falls_back_and_local_bypasses_remote(self):
        spec = make_two_onion_board()
        with socket.socket() as unused, patch.object(rf, '_solve_local', return_value=response(spec)) as local:
            unused.bind(('127.0.0.1', 0))  # reserve without listening
            url = f'127.0.0.1:{unused.getsockname()[1]}'
            res = rf.solve_slime(spec, remote_url=url)
            self.assertEqual(res.backend, 'local')
            self.assertTrue(res.fallback_reason)
            with patch('socket.create_connection', side_effect=AssertionError('unexpected remote')):
                res = rf.solve_slime(spec, remote_url='local')
                self.assertIsNone(res.fallback_reason)
            self.assertEqual(local.call_count, 2)

# One explicit critical connection on the same board and grid for both solvers.
BRANCHES = [BranchSpec('input', 'IN_SIG', ('J1', '1'), ('U1', '1'), .18, 6.)]
LOCAL = rf.SlimeConfig(seeds=(7,), enable_cg_alns=False, remote_url='local', verify=True,
                           num_threads=2)


@unittest.skipUnless(rf._LIBRARY.is_file(), 'build libslime.so with cpp/build_and_deploy.sh')
class LocalSolverTests(unittest.TestCase):
    def test_cold_portfolio_and_incremental(self):
        spec = make_two_onion_board()
        one = rf.solve_slime(spec, LOCAL, branches=BRANCHES)
        self.assertEqual((one.backend, one.seed_used), ('local', 7))
        self.assertTrue(one.hard_ok, one.hard_error)
        self.assertIsInstance(one.detour_results['input'], DetourResult)
        best = rf.solve_slime_portfolio(spec, LOCAL, seeds=(7, 42), branches=BRANCHES)
        self.assertIn(best.seed_used, (7, 42))
        self.assertTrue(best.hard_ok, best.hard_error)
        warm = dict(one.poses)
        warm['R_LOAD'] = Pose(-1_000_000, -1_000_000, 0.)
        inc = rf.solve_slime_incremental(spec, warm, ['R_LOAD'], LOCAL, branches=BRANCHES)
        self.assertTrue(inc.hard_ok, inc.hard_error)
        self.assertEqual(verify_hard_geometry(spec, inc.poses), [])
        self.assertNotEqual(inc.poses['R_LOAD'], warm['R_LOAD'])
        for ref in spec.parts.keys() - {'R_LOAD'}:
            self.assertEqual(inc.poses[ref], warm[ref], ref)

    def test_native_poses_and_fixed_anchor_override(self):
        spec = make_two_onion_board()
        native = rf.solve_slime_incremental(spec, dirty_parts=(), config=LOCAL)
        self.assertTrue(native.hard_ok, native.hard_error)
        self.assertEqual(native.poses, originals(spec))
        warm = dict(native.poses)
        warm['J1'] = Pose(-1_000_000, 0, 90.)
        fixed = rf.solve_slime_incremental(spec, warm, ['J1'], LOCAL)
        self.assertEqual(fixed.poses, native.poses)

    def test_geometry_failure_is_a_result_not_an_abi_error(self):
        spec = make_two_onion_board()
        warm = originals(spec)
        warm['U1'] = warm['J1']  # illegal, no dirty parts to repair it
        result = rf.solve_slime_incremental(spec, warm, [], LOCAL, verify=False)
        self.assertFalse(result.hard_ok)
        self.assertTrue(result.hard_error)

    def test_ctypes_error_response(self):
        lib = rf._library()
        with patch.object(lib, 'slime_free_buffer', wraps=lib.slime_free_buffer) as free:
            with self.assertRaisesRegex(RuntimeError, 'Slime:'):
                rf.decode_solve_response(rf._solve_local(b'not SL01'), make_two_onion_board())
            free.assert_called_once()

    def test_failover_to_real_ctypes(self):
        spec = make_two_onion_board()
        with socket.socket() as unused:
            unused.bind(('127.0.0.1', 0))
            url = f'127.0.0.1:{unused.getsockname()[1]}'
            res = rf.solve_slime(spec, LOCAL, remote_url=url)
        self.assertEqual(res.backend, 'local')
        self.assertTrue(res.fallback_reason)
        self.assertTrue(res.hard_ok, res.hard_error)

    def test_benchmark_slime_portfolio(self):
        spec = make_two_onion_board()
        samples = []
        rf.solve_slime(spec, LOCAL, seed=7, branches=BRANCHES)
        for seed in (7, 13, 42):
            start = perf_counter()
            res = rf.solve_slime(spec, LOCAL, seed=seed, branches=BRANCHES)
            elapsed = (perf_counter() - start) * 1000
            self.assertTrue(res.hard_ok, res.hard_error)
            self.assertEqual(verify_hard_geometry(spec, res.poses), [])
            samples.append(elapsed)
            metrics = res.metrics
            print(f"Slime seed={seed} wall_ms={elapsed:.3f} weighted_hpwl_mm={metrics['weighted_hpwl_mm']} "
                  f"local_loop_mm={metrics['local_loop_mm']} crossings={metrics['ratsnest_crossings']} "
                  f"input_found={res.detour_results['input'].found}")
        print(f'Slime median_wall_ms={median(samples):.3f} max_wall_ms={max(samples):.3f}')

    def test_slot_aware_geodesic_avoids_straddling_cutout(self):
        import shapely as sh
        from slime.model import BoardSpec, NetSpec, PadSpec, PartSpec, NM
        # 40x40 mm board with a 28x2 mm horizontal flex slot at Y=19..21 mm.
        # Fixed IC U1 sits ABOVE the slot at (20, 15). Movable U2 connects to U1 via 4 strong nets.
        # Even though (20, 25) is only 10 mm straight-line from U1 across the slot, the geodesic
        # path around the 28 mm slot is ~32 mm; placing U2 ABOVE the slot (Y < 18) is ~8 mm!
        edge = sh.box(0, 0, 40 * NM, 40 * NM).difference(sh.box(6 * NM, 19 * NM, 34 * NM, 21 * NM))
        def mk_ic(ref, x_mm, y_mm, fixed):
            c = sh.box(-2 * NM, -2 * NM, 2 * NM, 2 * NM)
            pads = [
                PadSpec(str(i + 1), f"N{i+1}", round((x_mm - 1.5 + i) * NM), round(y_mm * NM),
                        sh.box(round((x_mm - 1.7 + i) * NM), round((y_mm - 0.3) * NM),
                               round((x_mm - 1.3 + i) * NM), round((y_mm + 0.3) * NM)))
                for i in range(4)
            ]
            court = sh.affinity.translate(c, round(x_mm * NM), round(y_mm * NM))
            return PartSpec(ref=ref, face="F", fixed=fixed, can_rotate=not fixed,
                            x0_nm=round(x_mm * NM), y0_nm=round(y_mm * NM), ang0_deg=0.0,
                            court0=court, fab0=court, pads=pads, role="ic", is_two_pin=False)
        u1 = mk_ic("U1", 20.0, 15.0, True)
        # Put a fixed blocker immediately above U1 at (20, 10) and seed U2 below the slot at (20, 25)
        u2 = mk_ic("U2", 20.0, 25.0, False)
        nets = [NetSpec(name=f"N{i+1}", pins=[("U1", str(i + 1)), ("U2", str(i + 1))], weight=6.0, tier=1) for i in range(4)]
        spec = BoardSpec(name="slot_test", face="F", edge_poly=edge, allowed_poly=edge,
                         parts={"U1": u1, "U2": u2}, obstacles=[], nets=nets,
                         gap_nm=round(0.25 * NM), copper_gap_nm=round(0.15 * NM))
        res = rf.solve_slime(spec, LOCAL, seed=7)
        self.assertTrue(res.hard_ok, res.hard_error)
        self.assertLess(res.poses["U2"].y_nm / NM, 19.0,
                        f"Expected U2 on same side (above slot Y<19), got Y={res.poses['U2'].y_nm / NM:.2f}")
        self.assertEqual(res.metrics["slot_crossings"], 0)


class RemoteWorkerTests(unittest.TestCase):
    def test_remote_health_and_solve(self):
        # A local fallback is not evidence that a remote solve succeeded.
        remote = os.environ.get('SLIME_SOLVER_REMOTE', os.environ.get('PCB_SOLVER_REMOTE', '')).strip()
        if not remote or remote.lower() in ('local', 'off', '0'):
            self.skipTest('SLIME_SOLVER_REMOTE not configured')
        spec = make_two_onion_board()
        with rf.RemoteSolverClient(remote) as client:
            try:
                health = client.health()
            except (ConnectionRefusedError, TimeoutError, OSError) as e:
                self.skipTest(f'remote slime_server unavailable: {e}')
            self.assertRegex(health, r'^OK:.+:[1-9][0-9]*(:cuda=[01])?$')
            with patch.object(rf, '_solve_local', side_effect=AssertionError('unexpected fallback')):
                res = rf.solve_slime(spec, rf.SlimeConfig(enable_cg_alns=False), seed=7,
                                     client=client, verify=True, branches=BRANCHES)
            self.assertEqual(res.backend, 'remote')
            self.assertEqual(res.seed_used, 7)
            self.assertTrue(res.hard_ok, res.hard_error)
            self.assertEqual(verify_hard_geometry(spec, res.poses), [])
            self.assertIn('input', res.detour_results)
            self.assertEqual(client.health(), health)

            # Also exercise live CUDA Physarum op=2 when cuda=1 is advertised!
            if ':cuda=1' in health:
                import numpy as np
                from slime.route.physarum import decode_physarum_response, encode_physarum_request

                nx, ny, nl, K = 24, 18, 2, 3
                valid = np.ones((nl, ny, nx), dtype=np.uint8)
                resist = np.ones((nl, ny, nx), dtype=np.float32)
                sources = np.zeros((K, nl, ny, nx), dtype=np.float32)
                for k_i in range(K):
                    sources[k_i, 0, 2 + k_i * 4, 2] = +0.5
                    sources[k_i, 0, 2 + k_i * 4, nx - 3] = -0.5
                req = encode_physarum_request(nx, ny, nl, 1.0, 10, 1.24, 0.45, 2.8, valid, resist, sources)
                tot, flw, gpu_ms = decode_physarum_response(client.physarum_binary(req), nx, ny, nl, K)
                self.assertEqual(tot.shape, (nl, ny, nx))
                self.assertEqual(flw.shape, (K, nl, ny, nx))
                self.assertGreater(float(tot.max()), 0.5)
                self.assertGreater(gpu_ms, 0.0)


if __name__ == '__main__':
    unittest.main()