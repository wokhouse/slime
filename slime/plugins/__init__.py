"""Trusted Slime hooks, loaded fresh from a built-in name or a Python file.

Export any subset of pre_condition, post_solve and rank_key as functions, or
supply a SlimePlugin subclass (or an explicit PLUGIN instance). Executing
a hook gives it the same privileges as the caller; this is not a sandbox.
"""
from __future__ import annotations

import ast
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
from typing import Any
from uuid import uuid4

# unittest discovery rooted at slime/ also imports this package as `plugins`.
from slime.config import user_config_dir
from slime.engine import SlimeConfig, SlimeResult
from slime.io_utils import atomic_write_bytes
from slime.model import BoardSpec
from slime.overrides import BoardOverrides

_PACKAGE_PLUGIN_DIR = Path(__file__).resolve().parent
_PLUGIN_DIR = _PACKAGE_PLUGIN_DIR
_BUILTIN_PLUGINS = frozenset({'rf_keepout_guard', 'bus_corridor_polish', 'bypass_loop_guard'})
_HOOKS = {'pre_condition': 3, 'post_solve': 3, 'rank_key': 2}
_SELFTEST_TIMEOUT_S = 120.0


@dataclass
class HookContext:
    board_path: Path | None = None
    out_dir: Path | None = None
    overrides: BoardOverrides | None = None
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        # Transient solver state for repairs, not part of the context payload.
        self.config: SlimeConfig | None = None
        self.decoupling_owners: dict[str, str] | None = None


class SlimePlugin:
    name: str = ''
    description: str = ''

    def pre_condition(self, spec: BoardSpec, config: SlimeConfig,
                      ctx: HookContext) -> tuple[BoardSpec, SlimeConfig]:
        return spec, config

    def post_solve(self, spec: BoardSpec, result: SlimeResult,
                   ctx: HookContext) -> SlimeResult:
        return result

    def rank_key(self, spec: BoardSpec, result: SlimeResult) -> tuple | None:
        return None


def _check_name(name: str) -> str:
    if (not isinstance(name, str) or not name.isidentifier() or name.startswith('_')
            or keyword.iskeyword(name)):
        raise ValueError(f'invalid built-in plugin name: {name!r}')
    return name


def _adapt(module) -> SlimePlugin:
    plugin = getattr(module, 'PLUGIN', None)
    if plugin is None:
        classes = [obj for obj in vars(module).values()
                   if inspect.isclass(obj) and obj.__module__ == module.__name__
                   and issubclass(obj, SlimePlugin)]
        if len(classes) > 1:
            raise ValueError('multiple plugin classes; export a PLUGIN instance')
        if classes:
            plugin = classes[0]
        else:
            plugin = SlimePlugin()
            for method in _HOOKS:
                if hasattr(module, method):
                    setattr(plugin, method, getattr(module, method))
    if inspect.isclass(plugin) and issubclass(plugin, SlimePlugin):
        plugin = plugin()
    if not isinstance(plugin, SlimePlugin):
        raise TypeError('PLUGIN must be a SlimePlugin')
    plugin.name = plugin.name or getattr(module, 'NAME', Path(module.__file__).stem)
    plugin.description = plugin.description or getattr(module, 'DESCRIPTION', module.__doc__ or '')
    if not isinstance(plugin.name, str) or not plugin.name.strip() or not isinstance(plugin.description, str):
        raise ValueError('invalid plugin name or description')
    implemented = False
    for method, arity in _HOOKS.items():
        hook = getattr(plugin, method)
        if getattr(hook, '__func__', None) is getattr(SlimePlugin, method):
            continue
        if not callable(hook) or inspect.iscoroutinefunction(hook):
            raise ValueError(f'{method} must be a synchronous function')
        try:
            inspect.signature(hook).bind(*([None] * arity))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'invalid {method} signature: {exc}') from exc
        implemented = True
    if not implemented:
        raise ValueError(f'{module.__file__}: no Slime hooks defined')
    return plugin


def _load(path: Path, source: bytes) -> SlimePlugin:
    # Reading source directly avoids stale .pyc files on same-second edits. Give
    # dataclasses and relative imports a real package during module execution.
    key = f'{__name__}._hook_{uuid4().hex}'
    spec = importlib.util.spec_from_file_location(key, path)
    if spec is None:
        raise ValueError(f'cannot load plugin module from {path}')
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


def load_plugin(name_or_path: str | Path) -> SlimePlugin:
    """Resolve a public built-in name or execute a trusted source file."""
    path = _plugin_path(name_or_path)
    plugin = _load(path, path.read_bytes())
    if path.parent == _PLUGIN_DIR:
        # A promoted alias must be re-loadable by the name listed in defaults.
        plugin.name = path.stem
    return plugin


def _defaults_read_path() -> Path:
    if _PLUGIN_DIR == _PACKAGE_PLUGIN_DIR:
        user_path = user_config_dir() / 'plugins.json'
        if user_path.exists() or user_path.is_symlink():
            return user_path
    return _PLUGIN_DIR / 'defaults.json'


def _defaults_write_path() -> Path:
    if _PLUGIN_DIR == _PACKAGE_PLUGIN_DIR:
        return user_config_dir() / 'plugins.json'
    return _PLUGIN_DIR / 'defaults.json'


def _defaults() -> list[str]:
    path = _defaults_read_path()
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('enabled'), list):
        raise TypeError(f'{path}: expected an enabled list')
    return list(dict.fromkeys(_check_name(name) for name in data['enabled']))


def _extract_plugin_metadata_ast(path: Path) -> tuple[str, str]:
    """Read plugin name and description via AST without executing module code."""
    name = path.stem
    description = ''
    try:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return name, description
    doc = ast.get_docstring(tree) or ''
    const_desc = ''
    class_desc = ''
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == 'DESCRIPTION':
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        const_desc = node.value.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == 'DESCRIPTION' and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str):
                    const_desc = node.value.value
        elif isinstance(node, ast.ClassDef) and not class_desc:
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name) and tgt.id == 'description':
                            if isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                                class_desc = item.value.value
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    if item.target.id == 'description' and isinstance(item.value, ast.Constant):
                        if isinstance(item.value.value, str):
                            class_desc = item.value.value
    description = const_desc or class_desc or doc
    return name, description


def list_plugins() -> list[dict[str, Any]]:
    enabled = set(_defaults())
    out = []
    for path in sorted(_PLUGIN_DIR.glob('*.py')):
        if path.stem.startswith('_'):
            continue
        name, description = _extract_plugin_metadata_ast(path)
        out.append({'name': name, 'description': description,
                    'path': str(path), 'enabled': path.stem in enabled})
    return out


def load_active_plugins(hook_specs: Sequence[str] = (), *,
                        include_defaults: bool = True) -> list[SlimePlugin]:
    """Run each hook once, in defaults-first declaration order."""
    names = _defaults() if include_defaults else []
    active: dict[str, tuple[Path, SlimePlugin]] = {}
    for path in dict.fromkeys(map(_plugin_path, [*names, *hook_specs])):
        hook = load_plugin(path)
        if hook.name in active:
            prev_path, _ = active[hook.name]
            raise ValueError(f'duplicate plugin name {hook.name!r}: {prev_path} and {path}')
        active[hook.name] = (path, hook)
    return [hook for _, hook in active.values()]


@contextmanager
def _registry_lock():
    # Serialize writers through selftest and rollback without a leftover lockfile.
    lock_dir = _PLUGIN_DIR if os.access(_PLUGIN_DIR, os.R_OK) else _defaults_write_path().parent
    lock_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    atomic_write_bytes(path, data)
    os.chmod(path, mode)


def _write_defaults(names: list[str]) -> None:
    defaults = _defaults_write_path()
    if defaults.is_symlink():
        raise ValueError(f'refusing to replace a symlink in the plugin registry: {defaults}')
    data = json.dumps({'enabled': names}, ensure_ascii=False) + '\n'
    _atomic_write(defaults, data.encode('utf-8'))


def set_default_plugins(names: Sequence[str]) -> list[str]:
    enabled = list(dict.fromkeys(_check_name(name) for name in names))
    with _registry_lock():
        defaults = _defaults_write_path()
        if defaults.is_symlink():
            raise ValueError(f'refusing to replace a symlink in the plugin registry: {defaults}')
        for name in enabled:
            target = _PLUGIN_DIR / f'{name}.py'
            if target.is_symlink():
                raise ValueError(f'refusing to enable a symlink plugin: {target}')
            load_plugin(name)
        _write_defaults(enabled)
    return enabled


def _run_selftest(timeout_s: float = _SELFTEST_TIMEOUT_S) -> None:
    try:
        test = subprocess.run(
            [sys.executable, '-B', '-m', 'slime', 'selftest'],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, check=False, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'slime selftest timed out after {timeout_s}s') from exc
    if test.returncode:
        raise RuntimeError(f'slime selftest failed ({test.returncode}):\n{test.stdout}{test.stderr}')


def promote_plugin(src_path: str | Path, *, name: str | None = None,
                   enable_default: bool = False, run_selftest: bool = True,
                   allow_builtin_overwrite: bool = False) -> dict[str, Any]:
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
    if name in _BUILTIN_PLUGINS and target.exists() and not allow_builtin_overwrite:
        raise ValueError(f'refusing to overwrite built-in plugin {name!r} without allow_builtin_overwrite=True')
    defaults = _defaults_write_path()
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
