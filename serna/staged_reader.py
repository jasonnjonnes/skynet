"""Stream a frozen prefix once for a fixed, label-free set of speech prompts."""
import torch

from .custom import Event, REGIONS, RegionalBlock
from .grouped import pack
from .language import _precision
from .subconscious_regional import Reading


class StagedReader:
    """Dedicated evaluation instance, last-block adapters, empty recurrent state.

    The first layers remain memory-mapped on the CPU. Their outputs are valid
    across all attempts because no earlier block is editable in this assay.
    """
    @torch.no_grad()
    def __init__(self, model, tok, texts, device, batch=4):
        if (model.training or any(p.requires_grad for p in model.parameters())
                or any(b.batched for b in model.blocks)):
            raise ValueError("Expected an unpacked, frozen evaluation model")
        self.model, self.tok, self.device = model, tok, device
        for name, module in model.named_children():
            if name != "blocks":
                module.to(device)
        texts = list(dict.fromkeys(texts))
        codes = tok.encode_batch(texts, add_special_tokens=False)
        self.inputs = {}
        sequence = sorted(zip(texts, codes), key=lambda pair: len(pair[1].ids))
        chunks = []
        for i in range(0, len(sequence), batch):
            part = sequence[i:i+batch]
            seq = [torch.tensor([tok.token_to_id("<bos>"), *c.ids]) for _, c in part]
            ids = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True,
                                                 padding_value=tok.token_to_id("<pad>")).to(device)
            event = torch.full(ids.shape[:1], Event.SPEECH, device=device)
            with _precision(device):
                x = model.sensory_input(ids, event)
                hidden, *_ = model.regional_inputs(
                    x, model.initial_state(len(ids)), words=x-model.event_type(event)[:, None],
                    valid=ids.ne(tok.token_to_id("<pad>")), speech=(event == Event.SPEECH)[:, None],
                    handoff="direct")
            chunks.append(hidden.cpu())
        for i, original in enumerate(model.blocks[:-1]):
            # Load and pack just one block. Leave the CPU checkpoint views alone.
            with torch.device("meta"):
                block = RegionalBlock(model.config)
            block.load_state_dict({k:v.to(device) for k,v in original.state_dict().items()}, assign=True)
            block.eval().requires_grad_(False)
            pack(block)
            with _precision(device):
                for j, hidden in enumerate(chunks):
                    n = len(hidden)
                    prior = hidden.new_zeros(n, hidden.size(-1), device=device, dtype=torch.float32)
                    links = prior.new_zeros(n, len(REGIONS), len(REGIONS))
                    chunks[j] = block(hidden.to(device), prior, links, None, None, True, None)[0].cpu()
            del block
            print("Frozen layer", i+1, "encoded", len(texts), "distinct prompts", flush=True)
        for (text, code), hidden in zip(sequence, (x for rows in chunks for x in rows), strict=True):
            self.inputs[text] = hidden[:len(code.ids)+1]
        last = model.blocks[-1].to(device)
        pack(last)

    def __call__(self, system, tok, prompts, *, capture_draft=False):
        if (system.model is not self.model or tok is not self.tok
                or system.layer != len(self.model.blocks)-1):
            raise ValueError("This frozen cache belongs to a different model, tokenizer or layer")
        rows = [self.inputs[p] for p in prompts]
        x = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True).to(self.device)
        lengths = torch.tensor([len(row) for row in rows], device=self.device)
        index = torch.arange(len(rows), device=self.device), lengths-1
        valid = torch.arange(x.size(1), device=self.device)[None] < lengths[:, None]
        model = self.model
        block = model.blocks[-1]

        @torch.no_grad()
        def read(memory):
            with _precision(self.device):
                state = model.initial_state(len(rows))
                edit = None if memory is None else system.edits(memory)[system.layer]
                captured = []
                handle = block.output.register_forward_pre_hook(
                    lambda mod, args: captured.append(args[0][index]))
                try:
                    hidden = block(x, state.recurrence[-1], state.plasticity, edit, None, True, None)[0]
                finally:
                    handle.remove()
                initial = model.final_norm(hidden)
                draft = model.speech_logits(initial[index], system.vocabulary).float() if capture_draft else None
                output = model.reasoner(initial, valid)[0][index]
                activity = system.bridge.features(captured[0][:, None]).squeeze(1).float()
                return Reading(activity, output.float(), model.speech_logits(output, system.vocabulary).float(),
                               draft)
        return read
