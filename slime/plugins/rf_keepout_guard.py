"""Raise the priority of short RF and oscillator connections before placement."""
from dataclasses import replace

from slime.nets import is_rf_or_clock_net

NAME = 'rf_keepout_guard'
DESCRIPTION = 'Promote antenna, RF, crystal and 32 kHz clock nets to tier 1.'


def pre_condition(spec, config, ctx):
    nets = []
    for net in spec.nets:
        if is_rf_or_clock_net(net.name):
            net = replace(net, tier=1, weight=max(20., net.weight))
        nets.append(net)
    return replace(spec, nets=nets), config
