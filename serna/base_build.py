"""One-time import of the trained regional lineage into a standalone Serena base."""
import json
from pathlib import Path

from .concept_trial import open_consolidated
from .custom_io import save_verified_checkpoint
from .verified_regional import checkpoint_tokenizer


def import_lineage(store, out, *, device=None):
    store, out = Path(store), Path(out)
    if out.exists():
        raise FileExistsError(out)
    verified = store / "serena-verifier/regional-verified"
    archive = store / "serena-advisory"
    continuation = store / "serena-skill-cycles-742921/selective"
    world = store / "serena-core-584203/world/guided"
    language = store / "serena-core-361921/language-core"
    metadata = json.loads((verified / "config.json").read_text())
    tokenizer = checkpoint_tokenizer(verified)
    parent = json.loads((continuation / "results.json").read_text())["space"]
    if json.loads((world / "results.json").read_text())["parent"] != parent:
        raise ValueError("The native predictor and sleep session do not share a parent")
    metadata["base_sources"] = [str(p.relative_to(store)) for p in
                                (verified, archive, continuation, world, language)]
    metadata["base_parent"] = parent
    metadata["event_updates"] = json.loads(
        (store / "serena-events-30m/trained/report.json").read_text())["learning"]["updates"]
    print("Checking regional parent and reconstructing trained edits", flush=True)
    with open_consolidated(archive, world, device=device, continuation=continuation,
                           resume=True, language=language) as (net, table):
        system = net.encoder.system
        core = system.model
        # The archive evaluator deliberately isolated these two modules. In
        # the active base, speech and world practice use the same parameters.
        core.native_writer = system.optimizer = net.writer
        core.verifier = net.verifier.edit
        core.eval().requires_grad_(False)
        print("Saving regional core and shared writer and verifier", flush=True)
        save_verified_checkpoint(core, out, metadata)
        from .base import SerenaBase
        base = SerenaBase(net, table, tokenizer, metadata, continuation, parent)
        return base.finish_snapshot(out)
