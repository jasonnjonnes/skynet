"""Probe the published 2.7B checkpoint without a network-loading path."""

from pathlib import Path
from time import perf_counter

from .mmfree import LocalCheckpoint, MatMulFreeCore


def probe_checkpoint(checkpoint: Path) -> dict:
    start = perf_counter()
    core = MatMulFreeCore(LocalCheckpoint(checkpoint))
    torch = core.torch
    device = core.device
    model = core.model
    tokenizer = core.tokenizer
    torch.cuda.synchronize(device)
    load_seconds = perf_counter() - start
    torch.cuda.reset_peak_memory_stats(device)

    prefix = tokenizer.encode("The station password is cedar.", return_tensors="pt").to(device)
    suffix = tokenizer.encode(
        " The station password is", add_special_tokens=False, return_tensors="pt",
    ).to(device)

    start = perf_counter()
    with torch.inference_mode():
        observed = model(input_ids=prefix, use_cache=True, output_hidden_states=True, return_dict=True)
        cache = observed.past_key_values
        if cache is None or not observed.hidden_states:
            raise RuntimeError("The model did not return its recurrent cache and hidden states")
        hidden_shape = list(observed.hidden_states[-1].shape)
        snapshot = core.snapshot(cache)
        del observed

        def last_logits(**inputs):
            output = model(**inputs, return_dict=True)
            return output.logits[:, -1].float()

        continuous_logits = last_logits(input_ids=torch.cat((prefix, suffix), dim=1), use_cache=False)
        carried_logits = last_logits(input_ids=suffix, past_key_values=cache, use_cache=True)
        restored_logits = last_logits(input_ids=suffix, past_key_values=core.restore(snapshot), use_cache=True)
        reset_logits = last_logits(input_ids=suffix, use_cache=True)
        vector_logits = last_logits(
            inputs_embeds=model.get_input_embeddings()(suffix),
            past_key_values=core.restore(snapshot), use_cache=True,
        )
        for logits in (continuous_logits, carried_logits, restored_logits, reset_logits, vector_logits):
            if not torch.isfinite(logits).all().item():
                raise RuntimeError("The model probe produced non-finite logits")

        restore_match = torch.allclose(carried_logits, restored_logits, rtol=1e-5, atol=1e-5)
        embedding_match = torch.allclose(restored_logits, vector_logits, rtol=1e-5, atol=1e-5)

    torch.cuda.synchronize(device)
    return {
        "checkpoint": str(checkpoint.resolve()),
        "gpu": torch.cuda.get_device_name(device),
        **core.versions,
        "load_seconds": round(load_seconds, 3),
        "probe_seconds": round(perf_counter() - start, 3),
        "probe_peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1),
        "probe_peak_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 1),
        "layers": len(cache),
        "hidden_shape": hidden_shape,
        "snapshot_bytes": len(snapshot),
        "restore_matches_carry": restore_match,
        "embedding_matches_token": embedding_match,
        "carry_vs_full_max_logit_difference": (carried_logits - continuous_logits).abs().max().item(),
        "carry_vs_reset_max_logit_difference": (carried_logits - reset_logits).abs().max().item(),
        "passed": restore_match and embedding_match,
    }
