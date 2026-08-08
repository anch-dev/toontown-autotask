"""Every keyword the drivers pass, against the signature it will meet.

This exists because the same bug has now landed five times, always the same
shape: a CALL is edited in ``navigate_mission.main`` and the thing it calls is
edited in another module -- and then one half is committed and the other is
not, or one half is carried onto a branch and the other is left behind.  The
result is a start-up that dies on its first tick with ``TypeError: got an
unexpected keyword argument``.

The suite could not see any of it.  ``main()`` is the one thing in this repo
with no unit tests -- it is 3 000 lines of wiring, it needs a game to run, and
CLAUDE.md says outright that anything moved out of it *gains coverage it
cannot otherwise have*.  So 3 021 tests ran green over a build that could not
reach the world, four times over, and it was found each time by a human
starting the bot.

The five, for the record: ``tasks_from_document(warn=)``,
``bot_init.location_graph_key``, ``LocalizationRecovery(relocated_fn=)``,
``AutoPilot.stand_down`` and ``TickSnapshot(area_graph=)``.

What this does NOT do is call anything.  It resolves each call site's callee
through the driver module's own namespace and compares names against
``inspect.signature``, so it is static in the only sense that matters here: no
game, no capture, no torch beyond the import the suite already pays for.  A
callee it cannot resolve -- a method on an instance, a local, anything
dynamic -- is skipped rather than guessed at, which is why this is a floor
under the problem and not a proof.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import unittest

# The modules whose call sites are only exercised by a live run.  The other
# two drivers are here because they cost nothing and are checked by nobody:
# navigate_street and navigate_ttc are run by hand, rarely, and would go stale
# the same way without anything noticing.
DRIVERS = (
    "ttbot.mission.navigate_mission",
    "ttbot.mission.navigate_street",
    "ttbot.mission.navigate_ttc",
)


def _import_map(tree) -> dict:
    """Local name -> (module, attribute) for EVERY import in the file.

    Not only the module-level ones.  ``navigate_mission`` has 87 imports and
    **50 of them are inside functions** -- the wave-2 registration seam pulls
    every recovery handler in inside ``main()``, deliberately, so that
    importing the module does not drag in the world.  A resolver that reads
    only the module namespace is therefore blind to exactly the call sites
    this file exists to check: `DoorRecoveryHandler(identify_fn=...)` slipped
    through the first version of it for precisely that reason.
    """
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue                        # relative import; not ours
            for alias in node.names:
                if alias.name != "*":
                    names[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                names[alias.asname or root] = (alias.name if alias.asname else root, None)
    return names


def _from_import_map(imports, name):
    """Resolve a name through the file's imports, ttbot only.

    Restricted to our own package on purpose: the point is caller/callee drift
    inside this repo, and importing third-party modules to check a signature
    would run their import side effects -- `import dxcam` calls
    SetProcessDpiAwareness, and the torch-before-paddle order is load-bearing.
    """
    entry = imports.get(name)
    if entry is None:
        return None
    modname, attr = entry
    if not modname.startswith("ttbot"):
        return None
    try:
        module = importlib.import_module(modname)
    except Exception:                            # noqa: BLE001 - unimportable is "skip"
        return None
    if attr is None:
        return module
    return getattr(module, attr, None)


def _resolve(module, func_node, imports=None):
    """The callable a call site names, or None if it is not resolvable here."""
    imports = imports or {}
    try:
        if isinstance(func_node, ast.Name):
            obj = getattr(module, func_node.id, None)
            if obj is None:
                obj = _from_import_map(imports, func_node.id)
            return (obj, func_node.id) if obj is not None else None
        if isinstance(func_node, ast.Attribute) and isinstance(func_node.value, ast.Name):
            base = getattr(module, func_node.value.id, None)
            if base is None:
                base = _from_import_map(imports, func_node.value.id)
            # Only a module or a class is a namespace we can trust statically;
            # an instance attribute may be rebound to anything at run time.
            if base is not None and (inspect.ismodule(base) or inspect.isclass(base)):
                obj = getattr(base, func_node.attr, None)
                if obj is not None:
                    return obj, f"{func_node.value.id}.{func_node.attr}"
    except AttributeError:
        return None
    return None


def unexpected_keywords(modname: str) -> list[str]:
    module = importlib.import_module(modname)
    tree = ast.parse(inspect.getsource(module))
    imports = _import_map(tree)
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.keywords:
            continue
        resolved = _resolve(module, node.func, imports)
        if resolved is None:
            continue
        obj, label = resolved
        if inspect.isclass(obj):
            target = obj.__init__
        elif inspect.isfunction(obj) or inspect.ismethod(obj):
            target = obj
        else:
            continue
        try:
            params = inspect.signature(target).parameters
        except (ValueError, TypeError):        # builtins, C callables
            continue
        if any(p.kind is p.VAR_KEYWORD for p in params.values()):
            continue                            # **kwargs takes anything
        for keyword in node.keywords:
            if keyword.arg is not None and keyword.arg not in params:
                problems.append(
                    f"{modname}:{node.lineno}: {label}(..., {keyword.arg}=...) "
                    f"-- not a parameter of {label}"
                )
    return sorted(set(problems))


class CallSiteTests(unittest.TestCase):

    def test_no_driver_passes_an_unknown_keyword(self):
        problems = []
        for modname in DRIVERS:
            problems.extend(unexpected_keywords(modname))
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_the_check_can_actually_see_a_bad_call(self):
        """A green test that cannot fail is worse than no test.

        The resolver skips anything it cannot look up, so it is worth proving
        it resolves and rejects rather than silently skipping everything.
        """
        module = importlib.import_module(DRIVERS[0])
        tree = ast.parse("TickSnapshot(no_such_parameter=1)")
        call = tree.body[0].value
        resolved = _resolve(module, call.func)
        self.assertIsNotNone(resolved, "TickSnapshot should resolve in the driver")
        obj, _ = resolved
        self.assertNotIn("no_such_parameter",
                         inspect.signature(obj.__init__).parameters)


if __name__ == "__main__":
    unittest.main()
