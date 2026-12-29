"""Raise the priority of short RF/oscillator nets and clip antenna keepouts to board edge."""
from dataclasses import replace

from slime.nets import is_rf_or_clock_net
from slime.spatial import clip_keepout_to_board

NAME = 'rf_keepout_guard'
DESCRIPTION = 'Promote antenna, RF, crystal and 32 kHz clock nets to tier 1 and clip antenna keepouts.'


def pre_condition(spec, config, ctx):
    nets = []
    for net in spec.nets:
        if is_rf_or_clock_net(net.name):
            net = replace(net, tier=1, weight=max(20., net.weight))
        nets.append(net)

    obstacles = spec.obstacles
    edge = spec.edge_poly
    if edge is not None and not edge.is_empty and any(ob.kind == 'antenna' for ob in spec.obstacles):
        clipped_obs = []
        clipped_count = 0
        for ob in spec.obstacles:
            if ob.kind == 'antenna' and not ob.poly.is_empty and not edge.covers(ob.poly):
                cpoly = clip_keepout_to_board(ob.poly, edge)
                clipped_count += 1
                if not cpoly.is_empty:
                    clipped_obs.append(replace(ob, poly=cpoly))
            else:
                clipped_obs.append(ob)
        obstacles = clipped_obs
        if clipped_count and ctx is not None and hasattr(ctx, 'notes'):
            ctx.notes.append(f'{NAME}: clipped {clipped_count} antenna keepout(s) to board outline')

    return replace(spec, nets=nets, obstacles=obstacles), config
