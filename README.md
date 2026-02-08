# AI mining of host–fungal interaction transcriptomics reveals broad-spectrum antimicrobial agents



## Abstract
The rising prevalence of antifungal resistance and the limited arsenal of available drugs urgently call for novel anti-infective agents. Drawing inspiration from natural host defense mechanisms, we developed an artificial intelligence (AI)-based pipeline to identify antimicrobial peptides (AMPs) by mining host–fungal pathogen interaction data. We analyzed 19 transcriptomic datasets from the Gene Expression Omnibus (GEO) database and applied an ensemble prediction pipeline to identify potential compounds, yielding 2,281 sequences. The top 20 predicted peptides were synthesized and experimentally validated for antifungal, antibacterial, and immunomodulatory activities. Through further optimization of the lead peptide, AMP-2, we obtained a serum-stable, long-circulating peptide with potent dual antifungal and antibacterial efficacy. This optimized peptide exhibited significant therapeutic activity in both fungal and bacterial infection models, with a low propensity for resistance development. Our AI-driven strategy, rooted in host–pathogen interaction mining, presents a powerful platform for discovering next-generation, broad-spectrum antimicrobial therapeutics.


## Environment Setup

```bash
conda create -n pepfinder python=3.10 -y
conda activate pepfinder
conda install -c pytorch -c conda-forge pytorch torchvision torchaudio -y
conda install -c conda-forge numpy pandas "xgboost<3.1" joblib tqdm scikit-learn=1.2.2 -y
```

## Run

```bash
conda activate pepfinder
python predict.py
```
## Further ranking

For subsequent molecular dynamics screening, please refer to the following libraries.
https://github.com/Wangyj2023/PepDiffusion