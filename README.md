# White matter structure–function coupling in humans and macaques

Analysis code and processed data for *Zhang et al. Evolutionary reorganization of white matter structure-function coupling across homologous primate pathways*.

The scripts compare white matter structure–function coupling (WM-SFC) along **18 homologous tracts** in humans and rhesus macaques. They generate the plots and analysis tables for Figures 2–6, including comparisons with myelin water fraction (MWF) and human gene expression.

The workflow starts with tract profiles. Raw MRI scans, image preprocessing, and tract reconstruction are outside its scope. [Figure 6d](#figure-6d) requires two external enrichment tables. All other panels use the four CSV files in [Data/](Data/).

## Quick start

Run the commands from the repository root, the directory containing [Code/](Code/) and [Data/](Data/). The examples pass paths explicitly because the scripts contain placeholder paths.

### Set up Python

The following environment was tested with Python 3.12.5 on Windows. Create a virtual environment with `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```sh
python -m pip install numpy==1.26.4 pandas==2.2.2 scipy==1.16.3 scikit-learn==1.4.2 matplotlib==3.8.4 seaborn==0.13.2 openpyxl==3.1.2
```

## Citation

If you use these data or scripts, please cite the accompanying manuscript and identify the repository version or commit used for your analysis.

> Zhang, J., Ma, Y., Xu, G., et al. *Evolutionary reorganization of white matter structure-function coupling across homologous primate pathways.*
