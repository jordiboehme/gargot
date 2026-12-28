"""Makes the reference values the handwriting tests compare with.

  uv run --with torch==2.16.0 --with numpy python tools/reference.py tiny DIR
      writes tiny.fchw and tiny.json: a tiny model with random weights (it
      holds nothing of Ductus) and what PyTorch computes with it. Also the same
      two networks as PyTorch saves them, writer.pth and reader.pth.
  uv run --with torch==2.16.0 --with numpy python tools/reference.py real WRITER.pth OUT.bin
      writes the raw output of the real writer for 300 fixed steps.
  uv run --with torch==2.16.0 --with numpy python tools/reference.py train DIR
      reads tiny.fchw and writes tiny_train.json: 3 made-up lines, the loss and
      every gradient of both networks for them, the same for the writer with
      the reward for readable writing, and 3 steps of Adam.

Written from the equations in Graves 2013, "Generating Sequences With
Recurrent Neural Networks", not from the Ductus source.
"""

import collections
import importlib.util
import json
import math
import pathlib
import struct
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


def read_fchw(path):
    """The header and the tensors (in float64) of an f32 model file."""
    raw = pathlib.Path(path).read_bytes()
    end = 12 + struct.unpack_from("<I", raw, 8)[0]
    header = json.loads(raw[12:end])
    tensors = {}
    for e in header["tensors"]:
        numbers = struct.unpack_from(f"<{math.prod(e['shape'])}f", raw, end + e["offset"])
        tensors[e["name"]] = torch.tensor(numbers, dtype=torch.float64).reshape(e["shape"])
    return header, tensors


def made_up_line(points, generator):
    """Smooth random pen steps with a lift now and then, and one at the end."""
    a, f, p = (torch.rand(3, 2, 4, generator=generator, dtype=torch.float64)).unbind(0)
    t = torch.arange(points, dtype=torch.float64)[:, None, None]
    xy = (a * torch.sin(t * (0.1 + 0.8 * f) + 2 * math.pi * p)).sum(-1)
    lift = (torch.rand(points, generator=generator) < 0.1).double()
    lift[-1] = 1
    # The tests read f32, so the loss is for f32 too.
    return torch.cat([xy, lift[:, None]], 1).float().double()


def writer_loss(net, text, steps, vocab):
    """The sums over the points for the pen (equation 26, first part) and the lift, and all outputs."""
    one = torch.nn.functional.one_hot(torch.tensor(text), vocab).double()
    u = torch.arange(1, len(text) + 1).double()
    s1 = s2 = None
    w, kappa = torch.zeros(1, vocab).double(), 0
    pen = lift = 0
    outs = []
    for x, (x1, x2, x3) in zip(torch.cat([torch.zeros(1, 3).double(), steps[:-1]]), steps):
        s1 = net["lstm1"](torch.cat([x[None], w], 1), s1)
        a, b, k = net["window_layer"](s1[0])[0].chunk(3)  # 48 to 51
        kappa = kappa + k.exp()
        phi = (a.exp()[:, None] * torch.exp(-b.exp()[:, None] * (kappa[:, None] - u) ** 2)).sum(0)  # 46
        w = (phi @ one)[None]  # 47
        s2 = net["lstm2"](torch.cat([x[None], w, s1[0]], 1), s2)
        out = net["output_layer"](torch.cat([s1[0], s2[0]], 1))[0]
        outs.append(out)
        weight, m1, m2, d1, d2, rho = out[1:].chunk(6)
        weight, d1, d2, rho = weight.softmax(0), d1.exp(), d2.exp(), rho.tanh()
        y1, y2 = (x1 - m1) / d1, (x2 - m2) / d2
        z = y1**2 + y2**2 - 2 * rho * y1 * y2  # 25
        n = torch.exp(-z / (2 * (1 - rho**2))) / (2 * math.pi * d1 * d2 * torch.sqrt(1 - rho**2))  # 24
        pen = pen - (weight * n).sum().log()
        lift = lift + torch.nn.functional.binary_cross_entropy_with_logits(out[0], x3)
    return pen, lift, torch.stack(outs)


def expected_steps(out):
    """The mean of the mixtures by their weights, and the probability of the lift."""
    weight, m1, m2, _, _, _ = out[:, 1:].chunk(6, 1)
    weight = weight.softmax(1)
    return torch.stack([(weight * m1).sum(1), (weight * m2).sum(1), out[:, 0].sigmoid()], 1)


def reader_loss(net, lines, texts, real):
    """The CTC loss for each letter, as a mean over the lines. Their size is that of the real lines."""
    logs = []
    for steps, own in zip(lines, real):
        scaled = torch.cat([steps[:, :2] / own[:, :2].std(0, unbiased=False), steps[:, 2:]], 1)
        logs.append(net["fc"](net["lstm"](scaled[None])[0])[0].log_softmax(-1))
    return torch.nn.functional.ctc_loss(
        torch.nn.utils.rnn.pad_sequence(logs), torch.tensor([i + 1 for text in texts for i in text]),
        torch.tensor([len(v) for v in logs]), torch.tensor([len(text) for text in texts]), blank=0, reduction="mean")


def short(v):
    """8 digits: more than f32 holds."""
    return [float(f"{x:.8g}") for x in v.detach().flatten().tolist()]


def adam_steps():
    """3 steps for two small tensors: the gradient of the second step is within the limit."""
    generator = torch.Generator().manual_seed(3)
    rate, limit = 0.01, 2.0
    make = lambda size: [torch.randn(4, 3, generator=generator) * size, torch.randn(4, 1, generator=generator) * size]
    start = make(1.0)
    parameters = [torch.nn.Parameter(v.clone()) for v in start]
    adam = torch.optim.Adam(parameters, lr=rate)
    steps = []
    for size in (3.0, 0.1, 1.0):
        gradients = make(size)
        for p, g in zip(parameters, gradients):
            p.grad = g.clone()
        torch.nn.utils.clip_grad_norm_(parameters, limit)
        adam.step()
        steps.append({"gradient": [short(g) for g in gradients], "after": [short(p) for p in parameters]})
    return {"rate": rate, "limit": limit, "start": [short(v) for v in start], "steps": steps}


def rewarded(writer, reader, lines, texts, vocab, lift_weight, weight):
    """What the writer learns when it is also rewarded for what the reader can read."""
    writer.zero_grad()
    pens, lifts, outs = zip(*(writer_loss(writer, text, line, vocab) for text, line in zip(texts, lines)))
    ctc = reader_loss(reader, [expected_steps(out) for out in outs], texts, lines)
    at_outputs = torch.autograd.grad(weight * ctc, outs, retain_graph=True)
    ((sum(pens) + lift_weight * sum(lifts)) / sum(map(len, lines)) + weight * ctc).backward()
    return {"weight": weight, "ctc": ctc.item(), "outputs": [short(d) for d in at_outputs],
            "gradients": {f"writer.{k}": short(p.grad) for k, p in writer.named_parameters()}}


def train(folder):
    folder = pathlib.Path(folder)
    header, tensors = read_fchw(folder / "tiny.fchw")
    v, h, rh = len(header["alphabet"]), header["hidden"], header["reader_hidden"]
    writer = torch.nn.ModuleDict({
        "lstm1": torch.nn.LSTMCell(3 + v, h),
        "window_layer": torch.nn.Linear(h, 3 * header["attention"]),
        "lstm2": torch.nn.LSTMCell(3 + v + h, h),
        "output_layer": torch.nn.Linear(2 * h, 1 + 6 * header["mixtures"]),
    })
    reader = torch.nn.ModuleDict({
        "lstm": torch.nn.LSTM(3, rh, num_layers=header["reader_layers"], bidirectional=True, batch_first=True),
        "fc": torch.nn.Linear(2 * rh, v + 1),
    })
    for name, net in (("writer.", writer), ("reader.", reader)):
        net.double().load_state_dict({k[len(name):]: t for k, t in tensors.items() if k.startswith(name)})

    generator = torch.Generator().manual_seed(2)
    texts = [[1, 2, 0, 3, 4], [3, 3, 1], [2, 1]]  # the second one has twins
    lines = [made_up_line(n, generator) for n in (50, 30, 12)]
    lift_weight, points = 0.5, sum(map(len, lines))
    pens, lifts, _ = zip(*(writer_loss(writer, text, line, v) for text, line in zip(texts, lines)))
    pen, lift = sum(pens), sum(lifts)
    ((pen + lift_weight * lift) / points).backward()
    ctc = reader_loss(reader, lines, texts, lines)
    ctc.backward()

    def gradients(net, prefix):
        return {f"{prefix}{k}": short(p.grad) for k, p in net.named_parameters()}

    plain = {**gradients(writer, "writer."), **gradients(reader, "reader.")}
    json.dump({
        "texts": texts, "lines": [[short(p) for p in line] for line in lines], "lift_weight": lift_weight,
        "pen": pen.item(), "lift": lift.item(), "ctc": ctc.item(),
        "gradients": plain,
        "adam": adam_steps(),
        "reward": rewarded(writer, reader, lines, texts, v, lift_weight, 3.0),
    }, open(folder / "tiny_train.json", "w"))


if __name__ == "__main__":
    {"tiny": tiny, "real": real, "train": train}[sys.argv[1]](*sys.argv[2:])
