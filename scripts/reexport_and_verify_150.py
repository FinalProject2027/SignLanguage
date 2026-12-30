import inspect
import sys
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

from train_model import SignTranslationModel
from train_dataset import How2SignDataset

VAL_DIR = ROOT / "data" / "processed" / "validation"
TOKENIZER_PATH = ROOT / "models" / "how2sign_bpe.json"
OUT_DIR = ROOT / "models_150"
OUT_DIR.mkdir(exist_ok=True)

INPUT_NAME = "input"
OUTPUT_NAME = "output"
SEQ_LEN = 150
VOCAB_SIZE = 5000
HIDDEN_DIM = 256

CONFIGS = {
    "hands":      {"input_dim": 126, "ckpt": ROOT / "models" / "hands_model.pth",      "onnx": OUT_DIR / "hands_model.onnx"},
    "hands_pose": {"input_dim": 201, "ckpt": ROOT / "models" / "hands_pose_model.pth", "onnx": OUT_DIR / "hands_pose_model.onnx"},
    "full":       {"input_dim": 321, "ckpt": ROOT / "models" / "full_model.pth",       "onnx": OUT_DIR / "full_model.onnx"},
}


def build_model(input_dim: int) -> torch.nn.Module:
    sig = inspect.signature(SignTranslationModel.__init__)
    kwargs = {}
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        n = name.lower()
        if n in ("input_dim", "input_size", "in_dim", "feature_dim", "num_features"):
            kwargs[name] = input_dim
        elif n in ("vocab_size", "num_classes", "output_dim", "out_dim"):
            kwargs[name] = VOCAB_SIZE
        elif n in ("hidden_dim", "hidden_size"):
            kwargs[name] = HIDDEN_DIM
        elif p.default is inspect.Parameter.empty:
            raise TypeError(
                f"Unhandled required param '{name}' in SignTranslationModel.__init__{sig}. "
                "Add it in build_model()."
            )
    return SignTranslationModel(**kwargs)


def load_state_dict_safe(ckpt_path: Path):
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    state = torch.load(ckpt_path, **load_kwargs)
    if isinstance(state, dict) and "model_state_dict" in state:
        return state["model_state_dict"]
    if isinstance(state, dict) and "state_dict" in state:
        return state["state_dict"]
    return state


def load_one_val_clip(mode: str, input_dim: int) -> np.ndarray:
    """Loads clip 0 via How2SignDataset (falling back to raw .npz if init differs)."""
    x_np = None
    try:
        sig = inspect.signature(How2SignDataset.__init__)
        kwargs = {}
        for name, p in sig.parameters.items():
            if name == "self":
                continue
            n = name.lower()
            if n in ("data_dir", "root_dir", "dir_path", "split_dir", "folder", "path"):
                kwargs[name] = str(VAL_DIR)
            elif n in ("tokenizer_path", "bpe_path"):
                kwargs[name] = str(TOKENIZER_PATH)
            elif n == "tokenizer":
                from tokenizers import Tokenizer
                kwargs[name] = Tokenizer.from_file(str(TOKENIZER_PATH))
            elif n in ("mode", "ablation", "channel_mode", "config", "feature_mode"):
                kwargs[name] = mode
        ds = How2SignDataset(**kwargs)
        sample = ds[0]
        x = sample[0] if isinstance(sample, (tuple, list)) else sample["features"]
        x_np = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32)
        print(f"  Loaded clip 0 via How2SignDataset (raw shape={x_np.shape})")
    except Exception as e:
        print(f"  [warn] How2SignDataset loader fallback ({e}); reading first validation .npz directly.")
        npz_files = sorted(VAL_DIR.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No .npz files found in {VAL_DIR}")
        d = np.load(npz_files[0])
        lh = d["left_hand"].reshape(len(d["left_hand"]), -1)
        rh = d["right_hand"].reshape(len(d["right_hand"]), -1)
        parts = [lh, rh]
        if mode in ("hands_pose", "full"):
            parts.append(d["pose"].reshape(len(d["pose"]), -1))
        if mode == "full":
            parts.append(d["face"].reshape(len(d["face"]), -1))
        x_np = np.concatenate(parts, axis=-1).astype(np.float32)
        print(f"  Loaded fallback clip: {npz_files[0].name} (raw shape={x_np.shape})")

    # Pad or truncate to SEQ_LEN (150) and add batch dim
    if x_np.ndim == 2:
        t, f = x_np.shape
        if t < SEQ_LEN:
            pad = np.zeros((SEQ_LEN - t, f), dtype=np.float32)
            x_np = np.concatenate([x_np, pad], axis=0)
        else:
            x_np = x_np[:SEQ_LEN]
        x_np = x_np[None, :, :]

    assert x_np.shape == (1, SEQ_LEN, input_dim), f"Got shape {x_np.shape}, expected (1, {SEQ_LEN}, {input_dim})"
    return x_np.astype(np.float32)


def export_and_verify(name: str, cfg: dict):
    print(f"\n=== Processing: {name} ===")
    model = build_model(cfg["input_dim"])
    model.load_state_dict(load_state_dict_safe(cfg["ckpt"]))
    model.eval()

    dummy_input = torch.randn(1, SEQ_LEN, cfg["input_dim"], dtype=torch.float32)

    export_kwargs = dict(
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch_size"}, OUTPUT_NAME: {0: "batch_size"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy_input, str(cfg["onnx"]), **export_kwargs)

    # Verify PyTorch vs ONNX parity on one real validation clip
    val_clip = load_one_val_clip(name, cfg["input_dim"])
    with torch.no_grad():
        pt_out = model(torch.from_numpy(val_clip)).numpy()

    sess = ort.InferenceSession(str(cfg["onnx"]), providers=["CPUExecutionProvider"])
    onnx_out = sess.run([OUTPUT_NAME], {INPUT_NAME: val_clip})[0]

    max_diff = float(np.max(np.abs(pt_out - onnx_out)))
    exact_match = bool(np.array_equal(pt_out.argmax(axis=-1), onnx_out.argmax(axis=-1)))

    print(f"  Exported:      {cfg['onnx'].name}")
    print(f"  ONNX I/O:      {sess.get_inputs()[0].name} {sess.get_inputs()[0].shape} -> {sess.get_outputs()[0].name} {sess.get_outputs()[0].shape}")
    print(f"  max_abs_diff:  {max_diff:.6e}")
    print(f"  argmax_match:  {exact_match}")


if __name__ == "__main__":
    for name, cfg in CONFIGS.items():
        export_and_verify(name, cfg)