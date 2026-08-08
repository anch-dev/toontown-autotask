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


def _resolve(module, func_node):
    """The callable a call site names, or None if it is not resolvable here."""
    try:
        if isinstance(func_node, ast.Name):
            return getattr(module, func_node.id), func_node.id
        if isinstance(func_node, ast.Attribute) and isinstance(func_node.value, ast.Name):
            base = getattr(module, func_node.value.id)
            # Only a module or a class is a namespace we can trust statically;
            # an instance attribute may be rebound to anything at run time.
            if inspect.ismodule(base) or inspect.isclass(base):
                return (getattr(base, func_node.attr),
                        f"{func_node.value.id}.{func_node.attr}")
    except AttributeError:
        return None
    return None


def unexpected_keywords(modname: str) -> list[str]:
    module = importlib.import_module(modname)
    tree = ast.parse(inspect.getsource(module))
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.keywords:
            continue
        resolved = _resolve(module, node.func)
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
