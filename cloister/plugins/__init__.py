"""Trusted RouteFlow hooks, loaded fresh from a built-in name or a Python file.

Export any subset of pre_condition, post_solve and rank_key as functions, or
supply a RouteFlowPlugin subclass (or an explicit PLUGIN instance). Executing
a hook gives it the same privileges as the caller; this is not a sandbox.
"""
from __future__ import annotations

import fcntl
import importlib.util
import inspect
import json
import keyword
import os
import subprocess
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

# unittest discovery rooted at cloister/ also imports this package as `plugins`.
from cloister.model import BoardSpec
from cloister.overrides import BoardOverrides
from cloister.routeflow import RouteFlowConfig, RouteFlowResult

_PLUGIN_DIR = Path(__file__).resolve().parent
_HOOKS = {'pre_condition': 3, 'post_solve': 3, 'rank_key': 2}


@dataclass
class HookContext:
    board_path: Path | None = None
    out_dir: Path | None = None
    overrides: BoardOverrides | None = None
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Transient solver state for repairs, not part of the context payload.
        self.config: RouteFlowConfig | None = None


class RouteFlowPlugin:
    name: str = ''
    description: str = ''

    def pre_condition(self, spec: BoardSpec, config: RouteFlowConfig,
                      ctx: HookContext) -> tuple[BoardSpec, RouteFlowConfig]:
        return spec, config

    def post_solve(self, spec: BoardSpec, result: RouteFlowResult,
                   ctx: HookContext) -> RouteFlowResult:
        return result

    def rank_key(self, spec: BoardSpec, result: RouteFlowResult) -> tuple | None:
        return None


def _check_name(name: str) -> str:
    if (not isinstance(name, str) or not name.isidentifier() or name.startswith('_')
            or keyword.iskeyword(name)):
        raise ValueError(f'invalid built-in plugin name: {name!r}')
    return name


def _adapt(module) -> RouteFlowPlugin:
    plugin = getattr(module, 'PLUGIN', None)
    if plugin is None:
        classes = [obj for obj in vars(module).values()
                   if inspect.isclass(obj) and obj.__module__ == module.__name__
                   and issubclass(obj, RouteFlowPlugin)]
        if len(classes) > 1:
            raise ValueError('multiple plugin classes; export a PLUGIN instance')
        if classes:
            plugin = classes[0]
        else:
            plugin = RouteFlowPlugin()
            for method in _HOOKS:
                if hasattr(module, method):
                    setattr(plugin, method, getattr(module, method))
    if inspect.isclass(plugin) and issubclass(plugin, RouteFlowPlugin):
        plugin = plugin()
    if not isinstance(plugin, RouteFlowPlugin):
        raise TypeError('PLUGIN must be a RouteFlowPlugin')
    plugin.name = plugin.name or getattr(module, 'NAME', Path(module.__file__).stem)
    plugin.description = plugin.description or getattr(module, 'DESCRIPTION', module.__doc__ or '')
    if not isinstance(plugin.name, str) or not plugin.name.strip() or not isinstance(plugin.description, str):
        raise ValueError('invalid plugin name or description')
    implemented = False
    for method, arity in _HOOKS.items():
        hook = getattr(plugin, method)
        if getattr(hook, '__func__', None) is getattr(RouteFlowPlugin, method):
            continue
        if not callable(hook) or inspect.iscoroutinefunction(hook):
            raise ValueError(f'{method} must be a synchronous function')
        try:
            inspect.signature(hook).bind(*([None] * arity))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'invalid {method} signature: {exc}') from exc
        implemented = True
    if not implemented:
        raise ValueError(f'{module.__file__}: no RouteFlow hooks defined')
    return plugin


def _load(path: Path, source: bytes) -> RouteFlowPlugin:
    # Reading source directly avoids stale .pyc files on same-second edits. Give
    # dataclasses and relative imports a real package during module execution.
    key = f'{__name__}._hook_{uuid4().hex}'
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        exec(compile(source, str(path), 'exec', dont_inherit=True), vars(module))  # noqa: S102 - trusted plugin
        return _adapt(module)
    finally:
        sys.modules.pop(key, None)


def _plugin_path(item: str | Path) -> Path:
    path = Path(item).expanduser()
    if path.suffix == '.py':
        return path.resolve()
    return _PLUGIN_DIR / f'{_check_name(str(item))}.py'


def load_plugin(name_or_path: str | Path) -> RouteFlowPlugin:
    """Resolve a public built-in name or execute a trusted source file."""
    path = _plugin_path(name_or_path)
    plugin = _load(path, path.read_bytes())
    if path.parent == _PLUGIN_DIR:
        # A promoted alias must be re-loadable by the name listed in defaults.
        plugin.name = path.stem
    return plugin


def _defaults() -> list[str]:
    path = _PLUGIN_DIR / 'defaults.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('enabled'), list):
        raise TypeError(f'{path}: expected an enabled list')
    return list(dict.fromkeys(_check_name(name) for name in data['enabled']))


def list_plugins() -> list[dict[str, Any]]:
    enabled = set(_defaults())
    return [{'name': path.stem, 'description': load_plugin(path.stem).description,
             'path': str(path), 'enabled': path.stem in enabled}
            for path in sorted(_PLUGIN_DIR.glob('*.py')) if not path.stem.startswith('_')]


def load_active_plugins(hook_specs: Sequence[str] = (), *,
                        include_defaults: bool = True) -> list[RouteFlowPlugin]:
    """Run each hook once, in defaults-first declaration order."""
    names = _defaults() if include_defaults else []
    active = {}
    for path in dict.fromkeys(map(_plugin_path, [*names, *hook_specs])):
        hook = load_plugin(path)
        active.setdefault(hook.name, hook)
    return list(active.values())


@contextmanager
def _registry_lock():
    # Serialize writers through selftest and rollback without a leftover lockfile.
    fd = os.open(_PLUGIN_DIR, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fchmod(tmp.fileno(), mode)
        os.fsync(tmp.fileno())
        os.replace(tmp.name, path)


def _write_defaults(names: list[str]) -> None:
    data = json.dumps({'enabled': names}, ensure_ascii=False) + '\n'
    _atomic_write(_PLUGIN_DIR / 'defaults.json', data.encode('utf-8'))


def set_default_plugins(names: Sequence[str]) -> list[str]:
    enabled = list(dict.fromkeys(_check_name(name) for name in names))
    with _registry_lock():
        for name in enabled:
            load_plugin(name)
        _write_defaults(enabled)
    return enabled


def _run_selftest() -> None:
    test = subprocess.run([sys.executable, '-B', '-m', 'cloister', 'selftest'],
                          cwd=Path(__file__).resolve().parents[2],
                          capture_output=True, text=True, check=False)
    if test.returncode:
        raise RuntimeError(f'cloister selftest failed ({test.returncode}):\n{test.stdout}{test.stderr}')


def promote_plugin(src_path: str | Path, *, name: str | None = None,
                   enable_default: bool = False, run_selftest: bool = True) -> dict[str, Any]:
    """Install exactly the validated bytes and restore the prior registry on failure."""
    src = Path(src_path).expanduser()
    if src.suffix != '.py':
        raise ValueError('plugin source must be a .py file')
    if name is not None:
        _check_name(name)
    source = src.read_bytes()
    candidate = _load(src, source)
    name = name or _check_name(candidate.name)
    target = _PLUGIN_DIR / f'{name}.py'
    defaults = _PLUGIN_DIR / 'defaults.json'
    with _registry_lock():
        if target.is_symlink() or defaults.is_symlink():
            raise ValueError('refusing to replace a symlink in the plugin registry')
        enabled = _defaults()
        backups = {p: p.read_bytes() if p.exists() else None for p in (target, defaults)}
        try:
            _atomic_write(target, source)
            if enable_default and name not in enabled:
                enabled.append(name)
                _write_defaults(enabled)
            if run_selftest:
                _run_selftest()
        except BaseException:
            # Withdraw the default before removing a newly installed plugin.
            for path, data in reversed(backups.items()):
                if data is None:
                    path.unlink(missing_ok=True)
                elif not path.exists() or path.read_bytes() != data:
                    _atomic_write(path, data)
            raise
    return {'name': name, 'path': str(target), 'enabled': name in enabled, 'selftest': run_selftest}
