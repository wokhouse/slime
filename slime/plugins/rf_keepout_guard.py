"""Raise the priority of short RF and oscillator connections before placement, and audit rule keepouts."""
import re
from dataclasses import replace

NAME = 'rf_keepout_guard'
DESCRIPTION = 'Promote antenna, RF, crystal and 32 kHz clock nets to tier 1 and note spatial rule keepouts.'
_SIGNAL = re.compile(r'(?<![A-Z])(?:ANT|RF|XTAL|X?OSC|CLK_32K)(?![A-Z0-9_]*(?:SEL|EN|RST|IRQ|DET|PWR)\b)')
_CTRL_FALSE_POS = re.compile(r'(?:^|_)(?:ANT_SEL|RF_EN|RF_SW|RF_CTRL|RF_RST|OSC_EN)(?:_|$)')


def _signal_basename(net_name: str) -> str:
    s = net_name.strip().upper()
    if s.startswith('NET-(') and s.endswith(')'):
        s = s[5:-1]
    if '/' in s:
        s = s.rsplit('/', 1)[-1]
    return s.replace('~{', '').replace('}', '')


def pre_condition(spec, config, ctx):
    nets = []
    promoted = 0
    for net in spec.nets:
        base = _signal_basename(net.name)
        if _SIGNAL.search(base) and not _CTRL_FALSE_POS.search(base):
            net = replace(net, tier=1, weight=max(20., net.weight))
            promoted += 1
        nets.append(net)
    rule_count = sum(1 for o in spec.obstacles if o.kind == 'rule')
    if ctx is not None and promoted:
        ctx.notes.append(f'{NAME}: promoted {promoted} RF/OSC nets (rule_keepouts={rule_count})')
    return replace(spec, nets=nets), config
