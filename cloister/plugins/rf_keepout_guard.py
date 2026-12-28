"""Raise the priority of short RF and oscillator connections before placement."""
import re
from dataclasses import replace

NAME = 'rf_keepout_guard'
DESCRIPTION = 'Promote antenna, RF, crystal and 32 kHz clock nets to tier 1.'
# Recognize KiCad path and pin prefixes without matching GRANT or INTERFACE.
_SIGNAL = re.compile(r'(?<![A-Z])(?:ANT|RF|XTAL|X?OSC|CLK_32K)')


def pre_condition(spec, config, ctx):
    nets = []
    for net in spec.nets:
        if _SIGNAL.search(net.name.upper()):
            net = replace(net, tier=1, weight=max(20., net.weight))
        nets.append(net)
    return replace(spec, nets=nets), config
