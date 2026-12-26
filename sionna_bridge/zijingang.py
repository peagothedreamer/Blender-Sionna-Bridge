# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in static radio proxies for the Zijingang Atlas Cycles palette.

Use only for AUTO slots. Keep overrides, unknown-name handling and thickness
in the exporter. These are modelling assumptions, not measured materials.
"""
import re

# Bump whenever an assignment changes, including object-level exclusions.
PROFILE_VERSION = 1
EXCLUDE = 'EXCLUDE'

# The atlas cuts water out of the land mesh. Preserve the reflecting surface
# with an explicit proxy. Neither ground model is valid above 10 GHz.
_GROUPS = {
    'wet_ground': 'water river pool',
    'medium_dry_ground': 'lawn mown grass1 grass2 surround',
    'glass': ('glass lakeGlass skyGlass navyGlass glassWarm greenGlass '
              'atrium balcony cityglass lamplight warmLight'),
    'metal': ('frame silver copper gold sign lamp inscription blind '
              'charcoal dark black'),
    'wood': 'wood elm oak cedar lacquer door treebark cedarBark',
    'brick': 'gateBrick brick brickDark sienna clay peach tile terracotta',
    'marble': 'stone limestone slate',
    'asphalt_concrete': 'road track track2 sport blue court tan',
    # "sand" is an exterior wall color. "plaster" is an exterior finish.
    'concrete': ('concrete curb grout joint shore bank pavement path walk '
                 'city citylight chalk cream sand white plaster roof'),
    EXCLUDE: ('redleaf hedge boxwood stripe line flag ripple feather feather2 '
              'feather3 bill eye skin denim coat dress rubber carBlue carRed yellow'),
}
_MAP = {name.casefold(): kind for kind, names in _GROUPS.items() for name in names.split()}
_COPY = re.compile(r'\.\d{3,}$')
_LEAF = re.compile(r'leaf_[0-9a-f]{6}')
# A pedestrian may be clothed in "navyGlass" and a car painted "chalk".
# Match the atlas prototype/instance names, never a free-form substring.
_SCENERY = re.compile(
    r'(?:校园行人|轿车|单车)\d+(?: × \d+)?|启真湖 · 黑天鹅 \d+|地平线 · 远山示意'
)


def resolve(name: str, object_name: str = '') -> str | None:
    """Return an ITU type, EXCLUDE, or None for the regular exporter rules."""
    if _SCENERY.fullmatch(_COPY.sub('', object_name)):
        return EXCLUDE
    key = _COPY.sub('', name).casefold()
    if _LEAF.fullmatch(key):
        return EXCLUDE
    return _MAP.get(key)
