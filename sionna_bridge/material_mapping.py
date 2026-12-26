# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a local, declarative material mapping once per export."""
from fnmatch import fnmatchcase
from functools import lru_cache
import hashlib
import json
import re


VERSION = 1
EXCLUDE = 'EXCLUDE'
MATERIALS = ("concrete", "brick", "glass", "metal", "wood", "plasterboard",
             "ceiling_board", "chipboard", "plywood", "marble", "asphalt_concrete",
             "very_dry_ground", "medium_dry_ground", "wet_ground")

_MAX_BYTES = 1024 * 1024
_SUFFIX = re.compile(r'\.[0-9]{3,}\Z')


def _unique(pairs):
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError('材质映射 JSON 含重复键')
        fields[name] = value
    return fields


def _rules(group, rules, strip):
    if not isinstance(rules, dict):
        raise ValueError(f'材质映射的 {group} 必须为 JSON 对象')

    def normalize(name):
        name = name.casefold()
        return _SUFFIX.sub('', name) if strip else name

    exact, patterns, seen = {}, [], set()
    for key, value in rules.items():
        if not key.strip() or '\0' in key or not key.isprintable():
            raise ValueError(f'材质映射的 {group} 含空名称或不可打印字符')
        if not isinstance(value, str) or value not in (*MATERIALS, EXCLUDE):
            raise ValueError(f'{group} 中 {key!r} 的值必须是支持的 ITU 材质名或 EXCLUDE')
        name = normalize(key)
        if not name or name in seen:
            raise ValueError(f'{group} 中 {key!r} 的名称为空或与其他规则冲突')
        seen.add(name)
        if any(c in name for c in '*?['):
            patterns.append((name, value))
        else:
            exact[name] = value

    @lru_cache(maxsize=4096)
    def lookup(name):
        if not name:
            return None
        name = normalize(name)
        if not name or name in exact:
            return exact.get(name)
        return next((value for pattern, value in patterns if fnmatchcase(name, pattern)), None)

    return lookup


class _Profile:
    def __init__(self, data, raw):
        if not isinstance(data, dict):
            raise ValueError('材质映射顶层必须为 JSON 对象')
        if data.keys() - {'version', 'strip_numeric_suffix', 'objects', 'materials'}:
            raise ValueError('材质映射含未知字段，仅支持 version、strip_numeric_suffix、objects 和 materials')
        if type(data.get('version')) is not int or data['version'] != VERSION:
            raise ValueError(f'材质映射必须指定整数 version = {VERSION}')
        strip = data.get('strip_numeric_suffix', False)
        if type(strip) is not bool:
            raise ValueError('材质映射的 strip_numeric_suffix 必须为 true 或 false')
        self._objects = _rules('objects', data.get('objects', {}), strip)
        self._materials = _rules('materials', data.get('materials', {}), strip)
        if not data.get('objects') and not data.get('materials'):
            raise ValueError('材质映射至少需要一条物体或材质规则')
        self.sha256 = hashlib.sha256(raw).hexdigest()

    def resolve(self, material_name, object_name=''):
        return self._objects(object_name) or self._materials(material_name)


def load(path):
    """Parse a pathlib.Path. Keep only rules and the raw content fingerprint."""
    try:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise ValueError('无法读取材质映射文件，请检查文件位置和读取权限') from exc
    if len(raw) > _MAX_BYTES:
        raise ValueError('材质映射文件超过 1 MiB')
    try:
        data = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique)
    except UnicodeDecodeError as exc:
        raise ValueError('材质映射文件必须使用 UTF-8 编码') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'材质映射 JSON 格式错误，第 {exc.lineno} 行第 {exc.colno} 列') from exc
    except (RecursionError, ValueError) as exc:
        raise ValueError('材质映射 JSON 含重复键、过深嵌套或无效数值') from exc
    return _Profile(data, raw)
