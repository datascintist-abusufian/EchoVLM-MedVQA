"""Interactive dashboard (Section 4.8, Appendix A.11).

Three views: live inference on an uploaded study, benchmark results, and a
prediction explorer over the exported per-item test predictions.

    streamlit run app/dashboard.py -- --ckpt runs/echovlm/best.pt --results results/

Research artefact only - not for clinical use.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from echovlm.decoding import greedy_generate  # noqa: E402

PAPER = json.loads((ROOT / "results" / "paper_results.json").read_text())


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "runs/echovlm/best.pt"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    return ap.parse_args(sys.argv[1:])


@st.cache_resource
def load_engine(ckpt: str):
    from transformers import AutoTokenizer

    from echovlm.embeddings import FrozenCLIPEncoder
    from echovlm.train import load_decoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return FrozenCLIPEncoder(device), load_decoder(ckpt, device), AutoTokenizer.from_pretrained("gpt2")


def main():
    args = parse_args()
    st.set_page_config(page_title="EchoVLM Med-VQA", layout="wide")
    st.title("EchoVLM - compact medical visual question answering")
    st.caption("Frozen CLIP ViT-B/32 + 4-layer decoder, 193.0M parameters end-to-end. "
               "Research artefact evaluated on SLAKE; not validated for clinical use.")
    live, bench, explore = st.tabs(["Live inference", "Benchmark results", "Prediction explorer"])

    with live:
        up = st.file_uploader("Upload a radiological image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        q = st.text_input("Question", "What modality is used to take this image?")
        if up and q:
            from PIL import Image

            img = Image.open(up)
            c1, c2 = st.columns([1, 1])
            c1.image(img, use_container_width=True)
            if Path(args.ckpt).exists():
                enc, dec, tok = load_engine(args.ckpt)
                z = enc(img)[0]
                c2.metric("EchoVLM answer", greedy_generate(dec, tok, q, z) or "(empty)")
            else:
                c2.warning(f"Checkpoint not found at {args.ckpt}. Train with scripts/train_echovlm.py.")

    with bench:
        st.subheader("Reported test-set accuracy (SLAKE, n = 1,061 from 96 images)")
        st.dataframe(pd.DataFrame(PAPER["accuracy_table"]), use_container_width=True)
        st.subheader("Paired significance test")
        st.json(PAPER["mcnemar"])
        st.subheader("Visual grounding ablations")
        st.dataframe(pd.DataFrame(PAPER["grounding_ablations"]), use_container_width=True)
        summ = Path(args.results) / "summary.json"
        if summ.exists():
            st.subheader("Your reproduced run")
            st.json(json.loads(summ.read_text()))

    with explore:
        files = sorted(Path(args.results).glob("predictions_*.csv"))
        if not files:
            st.info("No exported predictions yet. Run scripts/evaluate_echovlm.py.")
        else:
            f = st.selectbox("System / condition", files, format_func=lambda p: p.stem.replace("predictions_", ""))
            df = pd.read_csv(f, keep_default_na=False)
            c1, c2, c3 = st.columns(3)
            t = c1.selectbox("Answer type", ["all", "closed", "open"])
            only_err = c2.checkbox("Errors only")
            text = c3.text_input("Question contains")
            if t != "all":
                df = df[df["answer_type"] == t]
            if only_err:
                df = df[df["correct"] == 0]
            if text:
                df = df[df["question"].str.contains(text, case=False)]
            st.write(f"{len(df)} items, accuracy {100 * df['correct'].mean():.2f}%" if len(df) else "0 items")
            st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
