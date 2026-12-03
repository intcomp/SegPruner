# 🧊 SeGPruner: Semantic–Geometric Visual Token Pruner for 3D Question Answering
*A semantic-aware and geometry-guided token reduction framework for efficient multi-view 3D question answering.*
[![Paper](https://img.shields.io/badge/IEEE-TMM-00629B)](https://doi.org/10.1109/TMM.2026.3746714)
[![Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github&logoColor=white)](https://github.com/intcomp/SegPruner)

> **News:** SeGPruner has been accepted by *IEEE Transactions on Multimedia (TMM)*.

---

## 🏠 Abstract
Vision–language models (VLMs) have been widely adopted for 3D question answering (3D QA). In typical pipelines, visual tokens extracted from multiple viewpoints are concatenated with language tokens and jointly processed by a large language model (LLM) for inference. However, aggregating multi-view observations inevitably introduces severe token redundancy, leading to an overly large visual token set that significantly hinders inference efficiency under constrained token budgets. Visual token pruning has emerged as a prevalent strategy to address this issue. Nevertheless, most existing pruners are primarily tailored to 2D inputs or rely on indirect geometric cues, which limits their ability to explicitly retain semantically critical objects and maintain sufficient spatial coverage for robust 3D reasoning. In this paper, we propose **SeGPruner**, a semantic-aware and geometry-guided token reduction framework for efficient 3D QA with multi-view images. Specifically, **SeGPruner** first preserves semantically salient tokens through an attention-based importance module (Saliency-aware Token Selector), ensuring that object-critical evidence is retained. It then complements these tokens with spatially diverse ones via a geometry-guided selector (Geometry-aware Token Diversifier), which jointly considers semantic relevance and 3D geometric distance. This cooperation between saliency preservation and geometry-guided diversification balances object-level evidence and global scene coverage under aggressive token reduction. Extensive experiments on ScanQA, SQA3D, and OpenEQA demonstrate that **SeGPruner** substantially improves inference efficiency, reducing the visual token budget by 91% and inference latency by 86%, while maintaining competitive performance in 3D reasoning tasks.

## 👁️ Overall architecture
![overview](assets/overview.png)
**Overall framework of SeGPruner.** Inserted between the frozen visual encoder and the frozen LLM, SeGPruner reduces multi-view visual tokens through three cooperative components. *3D-Aware Feature Construction* back-projects the encoder's 2D tokens into a unified 3D space as candidate tokens using depth maps and camera parameters. The *Saliency-aware Token Selector* then ranks these candidates by attention and retains the top-*k* as important tokens, while the *Geometry-aware Token Diversifier* selects spatially diverse ones from the remainder under a joint semantic–geometric criterion. The unselected tokens are pruned, and the retained tokens are reordered and concatenated with the question text for cross-modal reasoning in the LLM. SeGPruner is fully training-free and plug-and-play.

## 🔧 Installation
### 1. Clone the repository
```bash
git clone --recursive https://github.com/intcomp/SegPruner.git
cd SegPruner
cd LLaVA-NeXT
git am ../patches/*.patch
```

### 2. Install the inference package
```bash
# following the project llava
conda create -n segpruner python=3.10 -y
conda activate segpruner
pip install --upgrade pip
pip install -e ".[train]"
```
### 3. (Optional) Install FlashAttention for further inference acceleration.
```bash
pip install flash-attn --no-build-isolation
```

## 🗂 Dataset
### ScanQA
We follow the project of [ScanQA](https://github.com/ATR-DBI/ScanQA/blob/main/docs/dataset.md) for data preparation.

1. Download the [ScanQA dataset](https://drive.google.com/drive/folders/1-21A3TBE0QuofEwDg5oDz2z0HEdbVgL2) under data/ScanQA/qa/
2. Download and unzip [the extracted ScanNet frames](http://kaldir.vc.in.tum.de/3dsis/scannet_train_images.zip) under `data/ScanQA/scannetv2`
### OpenEQA
We follow the project of [OpenEQA](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md) for data preparation.
1. Prepare the dataset and place it under `data/openeqa/`

### LLAVA-OV model
Download the **LLAVA-OV** pretrained model to `data/model/`
```bash
sudo apt-get install git-lfs
git lfs install
git clone https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov.git
```

After preparing, your `data/` folder should look like:
```
|-ScanQA
	|-qa
		|-ScanQA_v1.0_train.json
		|-ScanQA_v1.0_val.json
		|-ScanQA_v1.0_test_w_obj.json
		|-ScanQA_v1.0_test_wo_obj.json
	|-scannetv2
		|-frames_square
			|-scene0000_00
				|-color
				|-depth
				|-...
			|-scene0000_01
			|-......
|-model
	|-llava-onevision-qwen2-7b-ov
|-openeqa
    |- frames
    	|-hm3d-v0
    		|-000-hm3d-BFRyYbPCCPE
    		|-...
		|- scannet-v0
			|- 002-scannet-scene0709_00
			|- ...
		|- raw
    |-open-eqa-v0.json
```
## 📋️ Evaluation
The main implementation of SeGPruner is highlighted with `[SeGPruner]` annotations. Patches modify the following upstream files (see `patches/` for details): [`llava_qwen.py`](LLaVA-NeXT/llava/model/language_model/llava_qwen.py), [`llava_arch.py`](LLaVA-NeXT/llava/model/llava_arch.py) and [`siglip_encoder.py`](LLaVA-NeXT/llava/model/multimodal_encoder/siglip_encoder.py).
### Dataset Preparation
Use `scripts/image_simpling.py` to uniformly sample 12 images per scene for ScanQA and OpenEQA.
### Running Evaluation
We provide scripts to run evaluations for each dataset.
#### ScanQA
```bash
python scripts/eval_fps.py \
  --visual_token_num <NUM_TOKENS> \
  --r <IMPORTANT_RATIO>
```
#### OpenEQA
```bash
python scripts/eval_openeqa.py \
  --visual_token_num <NUM_TOKENS> \
  --r <IMPORTANT_RATIO>
```

## 🖼️ Qualitative Results
We project the tokens retained by SeGPruner and VisPruner into 3D space under progressively aggressive pruning (100% → 54% → 23% → 9% of visual tokens). Masked blocks denote discarded token regions, and the red boxes mark a representative key object (the sink and the trash bin). As the budget shrinks, SeGPruner keeps the highlighted object and its surroundings continuous and complete, whereas VisPruner progressively fragments these regions and loses the key object.
![case](assets/Qualitative.png)

## 📊 Main Results
On ScanQA and SQA3D, SeGPruner retains the highest share of full-token performance at every budget, from 101.4% at 54% retention down to 94.7% at 9% retention, and keeps 95.3% of the base ScanQA EM@1 with only 9% of the visual tokens. On OpenEQA it outperforms VisPruner by 2.6 points and DTC by 0.6 points at 8% retention. Overall, it reduces the visual token budget by 91% and inference latency by 86%.

### Generalization across VLM backbones
Applied without modification to LLaVA-OneVision-7B (default), LLaVA-Video-7B, and Qwen2.5-VL-7B-Instruct, SeGPruner retains 94.2%, 96.8%, and 89.1% of the full-token SQA3D accuracy when only 9% of the visual tokens are kept.
![backbone](assets/backbone_generalization.png)

## 📝 Citation
If you find this work useful, please cite:
```bibtex
@article{li2026segpruner,
  author  = {Li, Wenli and Zhao, Kai and Jiang, Haoran and Yang, Enquan and Su, Yi and Zeng, Dan},
  title   = {SeGPruner: Semantic-Geometric Visual Token Pruner for 3D Question Answering},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  pages   = {1-14},
  doi     = {10.1109/TMM.2026.3746714}
}
```

## Related Projects

- This code is based on [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [ScanQA](https://github.com/ATR-DBI/ScanQA/tree/main)
- [SQA3D](https://github.com/SilongYong/SQA3D)
- [OpenEQA](https://github.com/facebookresearch/open-eqa)