"""Makes the reference values the handwriting tests compare with.

  uv run --with torch==2.16.0 --with numpy python tools/reference.py tiny DIR
      writes tiny.fchw and tiny.json: a tiny model with random weights (it
      holds nothing of Ductus) and what PyTorch computes with it. Also the same
      two networks as PyTorch saves them, writer.pth and reader.pth.
  uv run --with torch==2.16.0 --with numpy python tools/reference.py real WRITER.pth OUT.bin
      writes the raw output of the real writer for 300 fixed steps.

Written from the equations in Graves 2013, "Generating Sequences With
Recurrent Neural Networks", not from the Ductus source.
"""

import collections
import importlib.util
import json
import math
import pathlib
import sys

import torch

torch.backends.mkldnn.enabled = False  # its LSTM fails on some Macs

_spec = importlib.util.spec_from_file_location("model", pathlib.Path(__file__).with_name("model.py"))
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)


def tensor(v):
    return torch.tensor(v[1], dtype=torch.float32).reshape(v[0])


def lstm_cell(t, prefix):
    ih = tensor(t[f"{prefix}.weight_ih"])
    cell = torch.nn.LSTMCell(ih.shape[1], ih.shape[0] // 4)
    cell.load_state_dict({k: tensor(t[f"{prefix}.{k}"]) for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
    return cell


def run_writer(t, text, xs, vocab):
    """The raw outputs and the attention (one more slot than letters) of every step."""
    l1, l2 = lstm_cell(t, "lstm1"), lstm_cell(t, "lstm2")
    ww, wb = tensor(t["window_layer.weight"]), tensor(t["window_layer.bias"])
    ow, ob = tensor(t["output_layer.weight"]), tensor(t["output_layer.bias"])
    one = torch.zeros(len(text), vocab)
    one[range(len(text)), text] = 1
    u = torch.arange(1, len(text) + 2).float()
    s1 = s2 = None
    w, kappa = torch.zeros(1, vocab), torch.zeros(ww.shape[0] // 3)
    outs, phis = [], []
    with torch.no_grad():
        for x in xs:
            x = torch.tensor([x], dtype=torch.float32)
            s1 = l1(torch.cat([x, w], 1), s1)
            a, b, k = (ww @ s1[0][0] + wb).chunk(3)
            kappa = kappa + k.exp()
            phi = (a.exp()[:, None] * torch.exp(-b.exp()[:, None] * (kappa[:, None] - u) ** 2)).sum(0)
            w = (phi[:-1] @ one)[None]
            s2 = l2(torch.cat([x, w, s1[0]], 1), s2)
            outs.append(ow @ torch.cat([s1[0], s2[0]], 1)[0] + ob)
            phis.append(phi)
    return torch.stack(outs), torch.stack(phis)


def fixed_steps(n):
    return [[math.sin(i * 0.37), math.cos(i * 0.61), float(i % 17 == 0)] for i in range(n)]


def tiny(folder):
    folder = pathlib.Path(folder)
    torch.manual_seed(1)
    v, h, m, a, rh, layers = 5, 8, 2, 2, 6, 3

    def flat(module, prefix):
        return {f"{prefix}{k}": (tuple(p.shape), p.detach().flatten().tolist()) for k, p in module.state_dict().items()}

    writer, state = {}, collections.OrderedDict()
    for name, module in (
        ("lstm1", torch.nn.LSTMCell(3 + v, h)),
        ("window_layer", torch.nn.Linear(h, 3 * a)),
        ("lstm2", torch.nn.LSTMCell(3 + v + h, h)),
        ("output_layer", torch.nn.Linear(2 * h, 1 + 6 * m)),
    ):
        writer.update(flat(module, name + "."))
        state.update({f"{name}.{k}": p for k, p in module.state_dict().items()})
    lstm = torch.nn.LSTM(3, rh, num_layers=layers, bidirectional=True, batch_first=True)
    fc = torch.nn.Linear(2 * rh, v + 1)
    header = {
        "name": "tiny", "alphabet": " abc.", "mean": [0.5, 0.1], "std": [2.0, 3.0],
        "cap_height": 6.0, "x_height": 4.0, "hidden": h, "mixtures": m, "attention": a,
        "reader_hidden": rh, "reader_layers": layers,
    }
    tensors = {f"writer.{k}": t for k, t in writer.items()}
    tensors.update({f"reader.{k}": t for k, t in {**flat(lstm, "lstm."), **flat(fc, "fc.")}.items()})
    model.write(folder / "tiny.fchw", header, tensors)
    shared = {"char_to_idx": {c: i for i, c in enumerate(header["alphabet"])}, "mean": header["mean"], "std": header["std"]}
    torch.save({"model_state": state, **shared, "mode": "pretrain"}, folder / "writer.pth")
    state = torch.nn.ModuleDict({"lstm": lstm, "fc": fc}).state_dict()
    torch.save({"model_state": state, "hidden": rh, "layers": layers, **shared}, folder / "reader.pth")

    text, xs = [1, 2, 0, 3, 4], fixed_steps(50)
    out, phi = run_writer(writer, text, xs, v)
    ink = torch.tensor(xs)
    scaled = ink.clone()
    scaled[:, :2] /= ink[:, :2].std(0, unbiased=False)
    with torch.no_grad():
        logp = fc(lstm(scaled[None])[0])[0].log_softmax(-1)
        loss = torch.nn.functional.ctc_loss(
            logp[:, None], torch.tensor([[i + 1 for i in text]]), torch.tensor([len(xs)]),
            torch.tensor([len(text)]), blank=0, reduction="none")
    json.dump({
        "text": text, "steps": xs, "out": out.tolist(), "phi": phi.tolist(),
        "log_probs": logp.tolist(), "score": loss.item() / len(text),
    }, open(folder / "tiny.json", "w"))


def real(writer, out):
    t, rest = model.load(writer, model.sha256_of(writer))
    text = [rest["char_to_idx"][c] for c in "Hello from Rust"]
    values, _ = run_writer(t, text, fixed_steps(300), len(rest["char_to_idx"]))
    values.numpy().astype("<f4").tofile(out)
    print("values", values.numel(), "largest", values.abs().max().item())


if __name__ == "__main__":
    {"tiny": tiny, "real": real}[sys.argv[1]](*sys.argv[2:])
