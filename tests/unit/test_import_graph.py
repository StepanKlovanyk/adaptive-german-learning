"""Internal dependencies, including deferred imports, have one frozen exception."""

import ast
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import delearn


def test_package_import_graph_is_acyclic_except_frozen_dispatch():
    root = Path(delearn.__file__).resolve().parent
    modules = {}
    for path in root.rglob('*.py'):
        parts = path.relative_to(root.parent).with_suffix('').parts
        name = '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)
        modules[name] = path
    graph = {name: set() for name in modules}
    for name, path in modules.items():
        package = name.split('.') if path.name == '__init__.py' else name.split('.')[:-1]
        # ast.walk deliberately covers imports in functions and TYPE_CHECKING blocks.
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package) - node.level + 1] if node.level else []
                base = '.'.join([*prefix, *([node.module] if node.module else [])])
                targets = [base, *(base + '.' + alias.name for alias in node.names)]
            graph[name].update(target for target in targets if target in modules)
    # The frozen evaluation dispatcher calls batch.run, which calls cli.execute
    # for each cohort. Colocating them changes execute's local `run` binding and
    # the CLI globals used by unchanged research controls. Retain this one edge
    # rather than alter published experiment logic; no other cycle is allowed.
    graph['delearn.evaluation.batch'].discard('delearn.evaluation.cli')
    try:
        tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        raise AssertionError('Internal import cycle: ' + ' -> '.join(error.args[1])) from None
